// Panel products for periodic C*G on the resident GPU path.
#pragma once
#include "periodic_gw_stars.hpp"
#include "periodic_gpu.hpp"
#include <climits>

namespace gdla::contractions::periodic_detail {

// Check globally (from replicated directories, zero collectives) whether
// every non-empty rank qualifies for packed_cg on the given output keys.
template<class T>
bool can_pack_cg_all_ranks(const Directory& outputs,const Directory& gs,
                           const Basis& ao,const Basis& aux,Cell period,
                           std::size_t limit,int ranks) {
    if (outputs.empty()) return true;
    if (limit<256) return false;
    std::size_t full=1;
    for (std::size_t dim:{ao.size(),ao.size(),std::size_t(period[0]),
                          std::size_t(period[1]),std::size_t(period[2])}) {
        if (!dim || full>std::numeric_limits<std::size_t>::max()/dim) return false;
        full*=dim;
    }
    if (gs.size()<full-full/2) return false;
    constexpr std::size_t words=(64u<<20)/sizeof(T);
    std::size_t rows=0,max_ao=0;
    for (const auto& [atom,n]:ao) {
        max_ao=std::max(max_ao,n);
        rows=std::max(rows,aux.at(atom)*n);
    }
    const std::size_t width=std::min<std::size_t>(512,words/rows);
    if (width/max_ao<4) return false;
    std::vector<std::size_t> counts(std::size_t(ranks),0);
    for (const auto& [k,r]:outputs) ++counts[std::size_t(r)];
    for (std::size_t c:counts) if (c && c<16) return false;
    return true;
}

// Concatenate C neighbours along K and independent output cells along N.
// Each output slice stays in the accumulator until every neighbour has
// contributed. This avoids a full-size partial product for every (C,G) pair.
// Real C multiplies the interleaved lanes of G in one real GEMM. With
// swap_ao the output is stored as [aux,partner AO,local AO]. With layout_pju
// the output is scattered directly into [local AO,partner AO,aux] ([p,j,u]).
template<class T,class Blocks,class Input,class Output>
bool packed_cg(gpu::Queue queue,Stage stage,const Directory& cs,const Directory& gs,
               const Blocks& blocks,T* base,const Basis& ao,const Basis& aux,Cell period,
               std::size_t limit,Input input,Output output,
               const ChiXStars& stars,std::size_t& restored,bool real_c=false,
               bool swap_ao=false,bool layout_pju=false) {
    if (stage!=Stage::LeftCG && stage!=Stage::RightCG) return false;
    if (blocks.empty()) return true;
    if (limit<256 || blocks.size()<16) return false;
    if ((swap_ao || layout_pju) && !stars.empty()) throw std::logic_error("X stars need the original AO order");
    if (swap_ao && layout_pju) throw std::logic_error("Conflicting packed_cg output layouts");

    // Use the same panel product for a moderately screened G. Fill holes
    // with a device zero tile, never with the original unscreened data.
    // Below half coverage the sparse term traversal avoids too much work.
    std::size_t full=1;
    for (std::size_t dim:{ao.size(),ao.size(),std::size_t(period[0]),
                          std::size_t(period[1]),std::size_t(period[2])}) {
        if (!dim || full>std::numeric_limits<std::size_t>::max()/dim) return false;
        full*=dim;
    }
    if (gs.size()<full-full/2) return false;
    const bool sparse=gs.size()!=full;

    // Bound the two tall panels separately. The small G panel is at most
    // 512 by 512. At most 16 neighbours times 16 outputs per product.
    constexpr std::size_t words=(64u<<20)/sizeof(T);
    std::size_t rows=0,max_ao=0;
    for (const auto& [atom,n]:ao) {
        max_ao=std::max(max_ao,n);
        rows=std::max(rows,aux.at(atom)*n);
    }
    const std::size_t width=std::min<std::size_t>(512,words/rows);
    if (width/max_ao<4) return false;
    const bool right=stage==Stage::RightCG;
    ddla::vector<T> a(queue),b(queue),x(queue);
    ddla::vector<double> real_a(queue);
    ddla::vector<ChiCopy> device(queue);
    PinnedHostBuffer<ChiCopy> host_copies(queue),host_coeffs(queue);
    std::size_t n_copies=0,n_coeffs=0;
    const auto batch=std::min<std::size_t>(16,width/max_ao);
    if (real_c) real_a.resize(rows*width);
    else a.resize(rows*width);
    b.resize(width*width); x.resize(rows*width);
    ddla::vector<T> zero(queue);
    if (sparse) {
        zero.resize(std::max(rows,max_ao)*max_ao);
        ddla::DDLA_CHECK(ddla::ddlaMemset(queue,zero.data(),0,gpu::bytes<T>(zero.size())));
    }
    const std::size_t max_copies=batch*(batch+1);
    device.resize(max_copies);
    host_copies.resize(max_copies);
    if (real_c) host_coeffs.resize(batch);
    auto pack=[&](const T* from,T* to,int m,int n,std::size_t ld,std::size_t stride,bool trans=false) {
        host_copies[n_copies++]={from,to,{trans?1:ld,ld,trans?ld:1},{stride,std::size_t(n),1},{m,1,n}};
    };
    auto launch=[&] {
        gpu::upload(n_copies,host_copies.data(),device.data(),queue);
        copy_chi_tiles(ddla::ddlaGetStream(queue),device.data(),n_copies,
                       std::max(rows,max_ao)*max_ao,sizeof(T));
    };
    // Only omit a tile whose representative is resident in this slice.
    // A direct tile is never itself an image. Keep the original owners
    // and restore before any of the existing halo exchanges.
    std::vector<Key> direct;
    std::vector<ChiXJob> rotations;
    direct.reserve(blocks.size());
    for (const auto& [k,dst]:blocks) {
        if (const auto* source=sparse ? nullptr : stars.source(k)) {
            const auto src=blocks.find(*source);
            if (src!=blocks.end() && src->second.offset<=std::size_t(INT_MAX-src->second.size)
                                  && dst.offset<=std::size_t(INT_MAX-dst.size)) {
                rotations.push_back(gw_x_job(stars,k,src->second.offset,dst.offset));
                continue;
            }
        }
        direct.push_back(k);
    }
    for (auto first=direct.begin();first!=direct.end();) {
        const int i=(*first)[0],j=(*first)[1];
        const int m=int(aux.at(i)*ao.at(i)),nj=int(ao.at(j));
        auto last=first;
        int n=0;
        while (last!=direct.end() && (*last)[0]==i && (*last)[1]==j &&
               n<int(batch)*nj) {
            ++last; n+=nj;
        }
        bool add=false;
        for (auto begin=cs.lower_bound(Key{i,INT_MIN,INT_MIN,INT_MIN,INT_MIN});
             begin!=cs.end() && begin->first[0]==i;) {
            auto end=begin;
            int k=0;
            for (std::size_t t=0;t<batch && end!=cs.end() && end->first[0]==i;++t,++end)
                k+=int(ao.at(end->first[1]));
            n_copies=0;
            n_coeffs=0;
            int row=0;
            for (auto c=begin;c!=end;++c) {
                const auto& ck=c->first;
                const int l=ck[1],nl=int(ao.at(l));
                bool needed=false;
                int col=0;
                for (auto out=first;out!=last;++out,col+=nj) {
                    const auto r=cell(*out);
                    const auto g=right ? key(j,l,displacement(cell(ck),{},r,period))
                                       : key(l,j,displacement(r,{},cell(ck),period));
                    const bool have=!sparse || gs.count(g);
                    needed=needed || have;
                    pack(have ? input(G,g).ptr : zero.data(),b.data()+row*n+col,nl,nj,right?nl:nj,n,right);
                }
                // The halo plan need not have routed C if every G is absent.
                if (real_c) {
                    host_coeffs[n_coeffs++]={needed ? input(C,ck).real : nullptr,real_a.data()+row,
                        {std::size_t(nl),0,1},{std::size_t(k),0,1},{m,1,nl}};
                } else pack(needed ? input(C,ck).ptr : zero.data(),a.data()+row,m,nl,nl,k);
                row+=nl;
            }
            launch();
            if (real_c) {
                gpu::upload(n_coeffs,host_coeffs.data(),device.data(),queue);
                copy_chi_tiles(ddla::ddlaGetStream(queue),device.data(),n_coeffs,
                               rows*max_ao,sizeof(double));
            }
            if (real_c)
                ddla::gemm(queue,'N','N',2*n,m,k,1.,reinterpret_cast<double*>(b.data()),2*n,
                           real_a.data(),k,double(add),reinterpret_cast<double*>(x.data()),2*n);
            else ddla::gemm(queue,'N','N',n,m,k,T(1),b.data(),n,a.data(),k,T(add),x.data(),n);
            gpu::sync(queue);
            add=true;
            begin=end;
        }
        if (!add) throw std::logic_error("Periodic CG output without a coefficient");
        n_copies=0;
        int col=0;
        for (auto out=first;out!=last;++out,col+=nj) {
            if (layout_pju) {
                const std::size_t u=aux.at(i),p=ao.at(i);
                host_copies[n_copies++]={x.data()+col,output(*out).ptr,
                                         {p*std::size_t(n),std::size_t(n),1},
                                         {1,std::size_t(nj)*u,u},
                                         {int(u),int(p),nj}};
                continue;
            }
            if (!swap_ao) {
                pack(x.data()+col,output(*out).ptr,m,nj,n,nj);
                continue;
            }
            const std::size_t p=ao.at(i);
            host_copies[n_copies++]={x.data()+col,output(*out).ptr,{p*n,std::size_t(n),1},
                                     {p*nj,1,p},{int(aux.at(i)),int(p),nj}};
        }
        launch();
        gpu::sync(queue);
        first=last;
    }
    if (!rotations.empty()) {
        ddla::vector<ChiXJob> jobs(queue);
        ddla::vector<ChiXRow> sr(queue);
        ddla::vector<ChiXEntry> se(queue);
        jobs.resize(rotations.size()); sr.resize(stars.rows().size()); se.resize(stars.entries().size());
        gpu::upload(jobs.size(),rotations.data(),jobs.data(),queue);
        gpu::upload(sr.size(),stars.rows().data(),sr.data(),queue);
        gpu::upload(se.size(),stars.entries().data(),se.data(),queue);
        restore_chi_x(ddla::ddlaGetStream(queue),base,
                      jobs.data(),jobs.size(),sr.data(),se.data(),!std::is_same_v<T,double>);
        gpu::sync(queue);
        restored+=rotations.size();
    }
    return true;
}
} // namespace gdla::contractions::periodic_detail
