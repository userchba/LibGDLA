// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include "Loop3_Product2D.h"
#include "AtomPair_Device.h"
#include "Pair2D_Chi0.h"
#include <RI/ri/Label_Tools.h>
#include <climits>
#include <memory>

namespace gdla::contractions::detail { namespace Loop3 {
using Pattern=RI::Label::ab_ab;
using Link=RI::Label::ab;

// Label.h enumerates pairs by the two free indices, then by the two
// remaining matchings (increasing or decreasing right-hand index).
inline std::array<Link,2> links(Pattern label) {
    int a=RI::Label_Tools::get_unused_a(label), b=RI::Label_Tools::get_unused_b(label);
    std::array<int,2> l{},r{};
    for (int k=0,i=0,j=0;k<3;++k) {
        if (k!=a) l[i++]=k;
        if (k!=b) r[j++]=k;
    }
    if (int(label)%2) std::swap(r[0],r[1]);
    return {RI::Label::array_ab[2+3*l[0]+r[0]],RI::Label::array_ab[2+3*l[1]+r[1]]};
}

namespace detail {
inline Map transpose_coefficients(const Map& c) {
    Map out;
    for (const auto& item:c) {
        const auto& t=item.second;
        Tile v({t.shape[1],t.shape[0],t.shape[2]});
        Pair2D::detail::swap01(t.ptr(),v.ptr(),t.shape[0],t.shape[1],t.shape[2]);
        out.emplace(item.first,std::move(v));
    }
    return out;
}

// Stream one atom strip. Only a single three-index tile per worker is live.
inline Map direct22(const Grid& grid,const Dims& l,const Dims& r,const Map& x,const Map& c,const Map& w) {
    auto out=Pair2D::detail::slots(grid);
    auto weights=local_weights(grid,w);
    Grid::PackedPanel xp,cp;
    for (int j:grid.atoms()) {
        grid.atom_panel(x,j,Scope::Row,xp);
        grid.atom_panel(c,j,Scope::ColumnShared,cp,true);
        Pair2D::detail::for_cells(grid,[&](std::size_t n,std::size_t i,std::size_t y,int a,int b,Pair2D::detail::Scratch& tmp){
            if (!weights[n] || xp.offsets[i]==xp.offsets[i+1] || cp.offsets[y]==cp.offsets[y+1]) return;
            auto u=l[0].at(a),p=l[1].at(a),v=r[0].at(b),s=r[1].at(b),q=r[2].at(j);
            tmp.first.resize(v*p*q); tmp.second.resize(v*p*q);
            gemm(true,false,v,p*q,u,weights[n]->ptr(),xp.values.data()+xp.offsets[i],tmp.first.data());
            Pair2D::detail::swap01(tmp.first.data(),tmp.second.data(),v,p,q);
            Pair2D::detail::allocate(out[n],{p,s});
            gemm(false,true,p,s,v*q,tmp.second.data(),cp.values.data()+cp.offsets[y],out[n].ptr(),1.);
        });
    }
    return Pair2D::detail::release(grid,out);
}

inline Map both_centers(const Grid& grid,const Dims& l,const Dims& r,const Map& c,const Map& w,const Map& g) {
    auto h=Pair2D::detail::slots(grid);
    Grid::PackedPanel cp,wp,gp;
    for (int a:grid.atoms()) {
        grid.atom_panel(c,a,Scope::RowShared,cp);
        grid.atom_panel(w,a,Scope::Column,wp);
        grid.atom_panel(g,a,Scope::Column,gp);
        Pair2D::detail::for_cells(grid,[&](std::size_t n,std::size_t x,std::size_t y,int i,int b,Pair2D::detail::Scratch& tmp){
            if (cp.offsets[x]==cp.offsets[x+1] || wp.offsets[y]==wp.offsets[y+1] || gp.offsets[y]==gp.offsets[y+1]) return;
            auto p=l[1].at(a),q=l[2].at(i),v=r[0].at(b),s=r[1].at(b);
            tmp.first.resize(p*q*v);
            gemm(true,false,p*q,v,l[0].at(a),cp.values.data()+cp.offsets[x],wp.values.data()+wp.offsets[y],tmp.first.data());
            Pair2D::detail::allocate(h[n],{q,v*s});
            gemm(true,false,q*v,s,p,tmp.first.data(),gp.values.data()+gp.offsets[y],h[n].ptr(),1.);
        });
    }
    return Pair2D::detail::release(grid,h);
}

// X is [(u,p),s]. Apply W[u,v] in the center pair and regroup as [p,(v,s)].
inline Map weight_left(const Grid& grid,const Dims& l,const Dims& r,const Map& x,const Map& w) {
    auto h=Pair2D::detail::slots(grid);
    Pair2D::detail::for_cells(grid,[&](std::size_t n,std::size_t,std::size_t,int a,int b,Pair2D::detail::Scratch& tmp){
        auto t=tensor(x,a,b),wt=tensor(w,a,b);
        if (!t || !wt) return;
        auto p=l[1].at(a),v=r[0].at(b),s=r[1].at(b);
        tmp.first.resize(v*p*s);
        gemm(true,false,v,p*s,l[0].at(a),wt->ptr(),t->ptr(),tmp.first.data());
        h[n]=Tile({p,v*s});
        Pair2D::detail::swap01(tmp.first.data(),h[n].ptr(),v,p,s);
    });
    return Pair2D::detail::release(grid,h);
}

// Y is [p,(v,s)]. Regroup to [v,(p,s)], then either apply W or close X,Y.
inline void close_right_into(const Grid& grid,const Dims& l,const Dims& r,const Map& y,const Map& other,
                             bool crossed,std::vector<Tile>& h) {
    Pair2D::detail::for_cells(grid,[&](std::size_t n,std::size_t,std::size_t,int a,int b,Pair2D::detail::Scratch& tmp){
        auto t=tensor(y,a,b),ot=tensor(other,a,b);
        if (!t || !ot) return;
        auto u=l[0].at(a),p=l[1].at(a),v=r[0].at(b),s=r[1].at(b);
        tmp.first.resize(p*v*s);
        Pair2D::detail::swap01(t->ptr(),tmp.first.data(),p,v,s);
        if (crossed) {
            const bool add=!h[n].empty();
            Pair2D::detail::allocate(h[n],{u,v});
            gemm(false,true,u,v,p*s,ot->ptr(),tmp.first.data(),h[n].ptr(),add?1.:0.);
        } else {
            h[n]=Tile({u*p,s});
            gemm(false,false,u,p*s,v,ot->ptr(),tmp.first.data(),h[n].ptr());
        }
    });
}
inline Map close_right(const Grid& grid,const Dims& l,const Dims& r,const Map& y,const Map& other,bool crossed) {
    auto h=Pair2D::detail::slots(grid);
    close_right_into(grid,l,r,y,other,crossed,h);
    return Pair2D::detail::release(grid,h);
}

inline void validate(const Grid& grid,const Map& input,const Sizes& d0,const Sizes& d1,const Sizes* d2) {
    int bad=0;
    for (const auto& item:input) {
        int a=item.first.first,b=item.first.second;
        const auto& t=item.second;
        if (!d0.count(a) || !d1.count(d2?a:b) || (d2 && !d2->count(b)) || grid.owner(a,b)!=grid.rank()
            || !t.data || t.shape.size()!=(d2?3u:2u) || t.shape[0]!=d0.at(a)
            || t.shape[1]!=d1.at(d2?a:b) || (d2 && t.shape[2]!=d2->at(b))
            || t.shape.get_shape_all()!=t.data->size()) { bad=1; break; }
    }
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,grid.comm());
    if (bad) throw std::invalid_argument("Invalid Loop3 input extent or atom-pair owner");
}
inline void validate_options(MPI_Comm comm, int block_width, bool gpu) {
    int options[2] = {block_width, int(gpu)}, low[2], high[2];
    MPI_Allreduce(options, low, 2, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(options, high, 2, MPI_INT, MPI_MAX, comm);
    if (low[0] != high[0] || low[1] != high[1] || low[0] < 0)
        throw std::invalid_argument("Invalid or inconsistent Loop3 layout or GPU selection");
#if !DDLA_HAS_GPU
    if (gpu) throw std::invalid_argument("Loop3 GPU products require the LibDDLA GPU build");
#endif
}
} // namespace detail

// Collective, unrestricted real Gamma contraction. Inputs are owner shards
// (use Grid::distribute for native additive maps). Link order is links(label).
// Returns the owner shard of one label in its natural free-index orientation.
class Contractions {
    const Grid& grid;
    Dims left,right;
    std::unique_ptr<BlockCyclic::Layout> layout;
    detail::Products products;
public:
    // block_edge=0 selects atom-pair panels; a positive edge selects scalar block-cyclic SUMMA.
    // gpu enables LibDDLA products in either layout.
    Contractions(const Grid& g, const Dims& l, const Dims& r, int block_edge = 0, bool gpu = false)
        : grid(g), left(l), right(r), products(g) {
        detail::validate_options(g.comm(), block_edge, gpu);
        std::size_t max_axis=0;
        for (const auto* dims : {&left,&right}) for (const auto& d:*dims) {
            Pair2D::detail::check_basis(g,d,d);
            for (auto kv:d) max_axis=std::max(max_axis,kv.second);
        }
        if (max_axis && max_axis>INT_MAX/max_axis) throw std::length_error("Loop3 local BLAS dimensions overflow");
        if (block_edge) layout=std::make_unique<BlockCyclic::Layout>(g,block_edge);
        products.set_layout(layout.get());
        if (gpu) products.enable_gpu();
    }
    void release_gpu_workspace() {
#if GDLA_HAS_ATOM_PAIR_KERNELS
        if (!layout && products.gpu()) Pair2D::release_chi0_coefficients(grid);
#endif
        products.release_gpu_workspace();
    }

    // Reuse C * G for the direct and crossed terms of each signed pass.
    Map chi0(const Map& c, const Map& positive, const Map& negative, Chi0Dispatch* dispatch = nullptr) {
        if (left != right || left[1] != left[2])
            throw std::invalid_argument("chi0 requires a common orbital basis");
        const auto& ao = left[1];
        const auto& aux = left[0];
        detail::validate(grid, c, aux, ao, &ao);
        detail::validate(grid, positive, ao, ao, nullptr);
        detail::validate(grid, negative, ao, ao, nullptr);

#if DDLA_HAS_GPU
        if (products.gpu()) {
#if GDLA_HAS_ATOM_PAIR_KERNELS
            if (dispatch) return Pair2D::chi0_atom_device(grid, ao, aux, c, positive, negative, *dispatch);
            return Pair2D::chi0_atom_device(grid, ao, aux, c, positive, negative);
#else
            throw std::invalid_argument("Gamma GPU chi0 requires LibGDLA native atom-pair kernels");
#endif
        }
#endif
        const auto compound = detail::compound(aux, ao);
        auto sums = Pair2D::detail::slots(grid);
        auto accumulate = [&](const Map& gp, const Map& gn) {
            auto x = products(c, false, gn, false, compound, ao, ao);
            {
                auto y = products(gp, false, c, true, ao, ao, compound);
                detail::close_right_into(grid, left, right, y, x, true, sums);
            }
            Pair2D::chi0_detail::add_direct(grid, ao, aux, x, c, gp, sums);
        };
        accumulate(positive, negative);
        accumulate(negative, positive);
        if (dispatch)
            *dispatch = {layout ? "block-cyclic" : "atom-pair", grid.size() > 1 ? "host-mpi" : "none"};
        return Pair2D::detail::release(grid, sums);
    }

    Map cal_loop3(Pattern label,const Map& a,const Map& b,const Map& first,const Map& second) {
        int tag=int(label),lo=0,hi=0;
        MPI_Allreduce(&tag,&lo,1,MPI_INT,MPI_MIN,grid.comm()); MPI_Allreduce(&tag,&hi,1,MPI_INT,MPI_MAX,grid.comm());
        if (lo!=hi || tag<0 || tag>=static_cast<int>(RI::Label::array_ab_ab.size())) throw std::invalid_argument("Ranks disagree on Loop3 pattern");
        const auto e=links(label);
        int x=RI::Label_Tools::get_a(e[0]),y=RI::Label_Tools::get_b(e[0]),z=RI::Label_Tools::get_a(e[1]),t=RI::Label_Tools::get_b(e[1]);
        detail::validate(grid,a,left[0],left[1],&left[2]);
        detail::validate(grid,b,right[0],right[1],&right[2]);
        detail::validate(grid,first,left[x],right[y],nullptr);
        detail::validate(grid,second,left[z],right[t],nullptr);
        // Increasing left legs guarantee that the first edge touches a left center.
        // Select a center-center link as W whenever one exists.
        bool exchange=y==2 && z!=2;
        const Map& w=exchange?second:first;
        const Map& g=exchange?first:second;
        if (exchange) { std::swap(x,z); std::swap(y,t); }
        bool crossed=y==2;
        int axis_a=crossed?1-x:x,axis_b=crossed?1-t:y;
        Dims l{left[axis_a],left[1-axis_a],left[2]},r{right[axis_b],right[1-axis_b],right[2]};
        const auto at = axis_a == 1 ? detail::transpose_coefficients(a) : Map{};
        const auto bt = axis_b == 1 ? detail::transpose_coefficients(b) : Map{};
        const Map& ca = axis_a == 1 ? at : a;
        const Map& cb = axis_b == 1 ? bt : b;
        auto f=detail::compound(l[0],l[1]), h=detail::compound(r[0],r[1]);
        if (crossed) {
            auto xp=products(ca,false,g,false,f,l[2],r[1]);
            auto yp=products(w,false,cb,true,l[1],r[2],h);
            return detail::close_right(grid,l,r,yp,xp,true);
        }
        if (z==2) {
            auto xp=products(ca,false,g,false,f,l[2],right[t]);
            if (t==2) return detail::direct22(grid,l,r,xp,cb,w);
            auto weighted=detail::weight_left(grid,l,r,xp,w);
            return products(weighted,false,cb,false,l[1],h,r[2]);
        }
        if (t==2) {
            auto yp=products(g,false,cb,true,l[1],r[2],h);
            auto weighted=detail::close_right(grid,l,r,yp,w,false);
            return products(ca,true,weighted,false,l[2],f,r[1]);
        }
        auto weighted=detail::both_centers(grid,l,r,ca,w,g);
        return products(weighted,false,cb,false,l[2],h,r[2]);
    }
};
} }
