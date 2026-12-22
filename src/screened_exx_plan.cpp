#include <gdla/contractions/screened_exx_plan.hpp>
#include "detail/indexed_exx.hpp"
#include "detail/exx_columns.hpp"
#include <set>

namespace gdla::contractions {
using namespace periodic_detail;
using namespace exx_detail;
namespace {
using indexed::check;
using indexed::frobenius;
using indexed::transfer;
using Ids = std::vector<int>;

struct Coefficient {
    Key key;
    std::size_t off, rows, neighbor;
    Ids aux, p, k;
    std::vector<double> norm, max_by_k;
    double peak = 0;
};
struct Metric {
    std::size_t off, rows, cols, qv;
    Ids v, u;
    double norm;
};

void expand(Grid grid, double* dst, const double* f, EXXPanel a) {
#if GDLA_HAS_ATOM_PAIR_KERNELS
    if (grid.on_device()) {
        device_exx_panel(ddla::ddlaGetStream(grid.handle()),dst,f,a);
        return;
    }
#else
    (void)grid;
#endif
    for (int p=0; p<a.np; ++p) for (int v=0; v<a.nv; ++v) for (int k=0; k<a.nk; ++k) {
        const int col=a.map[p*a.nk+k];
        dst[(p*a.nv+v)*a.nk+k]=!a.dense && col<0 ? 0. : f[v*a.stride+col];
    }
}

std::size_t append(Ids& dst, const Ids& src) {
    const auto off = dst.size();
    dst.insert(dst.end(),src.begin(),src.end());
    return off;
}

// Given the raw pair decisions, keep each active axis and its entire
// Cartesian product. The two consumers have independent row/column sets.
void close_axes(Ids& mask, int width) {
    Ids active(width);
    for (std::size_t i=0; i<mask.size(); ++i) if (mask[i]>=0) active[i%width]=1;
    for (auto it=mask.begin(); it!=mask.end(); it+=width)
        if (std::any_of(it,it+width,[](int x){return x>=0;}))
            for (int j=0; j<width; ++j) if (active[j]) it[j]=0;
}

// The two consumers may retain different columns. Drop empty rows and
// columns independently in each. Remaining holes are zero in the GEMM.
struct Panel {
    int np=0,nk=0;
    std::size_t p=0,k=0,map=0;
    Panel(Ids& maps, const Coefficient& z, const Ids& columns) {
        Ids rows,cols,lookup;
        const int width=int(z.k.size());
        for (int i=0; i<int(z.p.size()); ++i) {
            const auto start=columns.begin()+i*width;
            if (std::any_of(start,start+width,[](int v){return v>=0;})) rows.push_back(i);
        }
        if (rows.empty()) return;
        for (int j=0; j<width; ++j) {
            for (int i : rows) if (columns[i*width+j]>=0) {
                cols.push_back(j);
                break;
            }
        }
        np=int(rows.size());
        nk=int(cols.size());
        for (int i : rows) for (int j : cols) lookup.push_back(columns[i*width+j]);
        for (int& i : rows) i=z.p[i];
        for (int& j : cols) j=z.k[j];
        p=append(maps,rows);
        k=append(maps,cols);
        map=append(maps,lookup);
    }
};

void zero(ddla::DdlaHandle_t q, Buffer& b, std::size_t n) {
    ddla::DDLA_CHECK(ddla::ddlaMemset(q,b.data(),0,n*sizeof(double)));
}
} // namespace

struct ScreenedEXXPlan::Impl {
    Grid grid;
    ddla::DdlaHandle_t stream;
    Basis ao, aux;
    Cell period;
    double tol;
    Stats profile;
    std::map<Key,Coefficient> cs;
    std::map<Key,Metric> vs;
    std::map<int,std::vector<const Coefficient*>> anchor, neighbor;
    std::map<int,double> peak;
    std::set<Key> tasks;
    struct Result { std::size_t offset; bool active=false; };
    std::map<Key,Result> results;
    Buffer values;
    Buffer c,v,d,e0,e1,h,x,y,f,small;
    ddla::vector<int> axes,indices;
    Ids maps;
    std::map<Key,double> dmax;

    // Independent CV results stay in f until both updates have consumed
    // them. x and y can be reused as soon as all CV GEMMs are queued.
    static constexpr std::size_t batch_limit=32, window_words=1u<<22;
    struct Product {
        const Coefficient* z;
        const Metric* w;
        Key dk;
        std::size_t den,ci,vi,col,xf,yf,ff;
        int common,len,nv;
        Panel fe,fd;
        bool dense;
    };
    std::vector<Product> pending;
    ddla::vector<double*> pointers;
    std::size_t used_x=0,used_y=0,used_f=0;

    Impl(Grid g, Basis a, Basis b, Cell p, const Blocks& coeff, const Blocks& metric, double tolerance, EXXPartition partition)
      : grid(g),stream(g.handle()),ao(std::move(a)),aux(std::move(b)),period(p),tol(tolerance),
        values(stream),c(stream),v(stream),d(stream),e0(stream),e1(stream),h(stream),x(stream),y(stream),f(stream),small(stream),
        axes(stream),indices(stream),pointers(stream) {
        check(partition.size>0 && partition.rank>=0 && partition.rank<partition.size,
              "Invalid screened exchange partition");
        check(grid.size()==1,"Screened exchange needs a one-rank grid");
#if !GDLA_HAS_ATOM_PAIR_KERNELS
        check(!grid.on_device(),"Screened exchange device kernels unavailable");
#endif
        for (int n : period) check(n>0,"Invalid screened exchange period");
        check(std::isfinite(tol) && tol>=0,"Invalid screened exchange symmetry tolerance");
        auto cc=indexed::validate(coeff,C,ao,aux,p), vv=indexed::validate(metric,W,ao,aux,p);
        Ids ids;
        std::size_t nc=0,nv=0,na=0,mu=0;
        auto reserve = [](std::size_t& end, const indexed::Input& t) {
            const auto n=t.values.data->size(), off=end;
            if (n>std::numeric_limits<std::size_t>::max()/sizeof(double)-end)
                throw std::length_error("Screened exchange input too large");
            end+=n;
            return off;
        };
        for (auto [k,t] : cc) {
            const auto& a=t->axes;
            na=std::max({na,ao.at(k[0]),ao.at(k[1])});
            mu=std::max(mu,aux.at(k[0]));
            count(shape(C,k,ao,aux));
            Ids rows;
            for (int u : a[0]) for (int q : a[1]) rows.push_back(int(u*ao.at(k[0])+q));
            Coefficient z{k,reserve(nc,*t),append(ids,rows),append(ids,a[2]),a[0],a[1],a[2],{},{}};
            const auto n=z.p.size()*z.k.size();
            z.norm.resize(n);
            const double* base=t->values.ptr();
            for (std::size_t u=0; u<z.aux.size(); ++u) for (std::size_t i=0; i<n; ++i) {
                const double val=base[u*n+i];
                z.norm[i]+=val*val;
            }
            for (double& s : z.norm) {
                check(std::isfinite(s),"Invalid screened exchange coefficient norm");
                s=std::sqrt(s);
                z.peak=std::max(z.peak,s);
            }
            z.max_by_k.resize(z.k.size());
            for (std::size_t i=0; i<n; ++i) {
                auto& mx=z.max_by_k[i%z.k.size()];
                mx=std::max(mx,z.norm[i]);
            }
            peak[k[0]]=std::max(peak[k[0]],z.peak);
            auto entry=&cs.emplace(k,std::move(z)).first->second;
            anchor[k[0]].push_back(entry);
            neighbor[k[1]].push_back(entry);
        }
        for (auto [k,t] : vv) {
            auto it=vv.find(mirror(k,p));
            check(it!=vv.end(),"Missing inverse screened exchange interaction");
            const auto& a=t->axes;
            const auto& other=*it->second;
            check(a[0]==other.axes[1] && a[1]==other.axes[0],"Asymmetric screened exchange support");
            const int m=int(a[0].size()), n=int(a[1].size());
            for (int i=0; i<m; ++i) for (int j=0; j<n; ++j)
                check(std::abs(t->values.ptr()[i*n+j]-other.values.ptr()[j*m+i])<=tol,
                      "Asymmetric screened exchange interaction");
            if (!anchor.count(k[0]) || !anchor.count(k[1])) continue;
            auto norm=frobenius(t->values.ptr(),m*n);
            check(std::isfinite(norm),"Invalid screened interaction norm");
            Ids qv;
            for (int q=0; q<int(ao.at(k[0])); ++q)
                for (int v : a[0]) qv.push_back(int(v*ao.at(k[0])+q));
            vs.emplace(k,Metric{reserve(nv,*t),append(ids,a[0]),append(ids,a[1]),append(ids,qv),a[0],a[1],norm});
            // (j,b,-U), where C_i(p,k,R) has k on b and -U=R-T.
            for (auto z : anchor.at(k[1])) {
                auto tkey=key(k[0],z->key[1],displacement(cell(k),cell(z->key),{},p));
                tasks.insert(tkey);
            }
            tasks.insert(k);
        }
        if (vs.empty()) return;
        if (partition.size>1) {
            std::set<Key> owned;
            int next=0;
            for (const auto& t : tasks) {
                const auto u=mirror(t,period);
                const bool paired=tasks.count(u);
                if (paired && u<t) continue;
                if (next==partition.rank) {
                    owned.insert(t);
                    if (paired) owned.insert(u);
                }
                if (++next==partition.size) next=0;
            }
            tasks.swap(owned);
        }
        const int panel=count({mu,na,na}), square=count({mu,mu});
        if (na*na>std::size_t(INT_MAX/4)) throw std::length_error("Screened exchange map too large");
        for (auto* buf : {&e0,&e1,&h}) buf->resize(panel);
        // Cap extra storage at one window. Small plans never reserve a full
        // window when their maximum possible batch is smaller.
        const auto bound=std::min(batch_limit,cs.size());
        auto capacity=[&](std::size_t n) { return std::max(n,std::min(window_words,bound*n)); };
        x.resize(capacity(panel));
        f.resize(capacity(panel));
        y.resize(capacity(std::max(panel,square)));
        pointers.resize(3*batch_limit);
        small.resize(na*na);
        axes.resize(ids.size());
        c.resize(nc);
        v.resize(nv);
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(stream,axes.data(),ids.data(),ids.size()*sizeof(int)));
        auto snapshot = [&](auto& entries, const auto& input, Buffer& buffer) {
            for (const auto& [k,z] : entries) {
                const auto& val=input.at(k)->values;
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(stream,buffer.data()+z.off,val.ptr(),val.data->size()*sizeof(double)));
            }
        };
        snapshot(cs,cc,c);
        snapshot(vs,vv,v);
        sync();
    }

    void sync() { ddla::DDLA_CHECK(ddla::ddlaSynchronize(stream)); }
    int n(int i) const { return int(ao.at(i)); }
    int m(int i) const { return int(aux.at(i)); }
    const int* id(std::size_t off) { return axes.data()+off; }
    Key closing_key(const Coefficient& z, const Key& t) const {
        return key(z.key[1],t[1],displacement(cell(t),{},cell(z.key),period));
    }
    Key metric_key(const Coefficient& z, const Key& t) const {
        return key(t[0],z.key[0],displacement(cell(t),{},cell(z.key),period));
    }

    // Size one contiguous K arena from the density support. Do not create
    // a device allocation or a synchronization for each output atom pair.
    void plan_outputs(const Packed& den) {
        std::size_t words=0;
        auto reserve=[&](const Key& k) {
            if (!results.emplace(k,Result{words}).second) return;
            const auto size=std::size_t(count(shape(G,k,ao,aux)));
            if (size>values.max_size()-words) throw std::length_error("Exchange output too large");
            words+=size;
        };
        auto has_e=[&](const Key& t) {
            for (auto z : anchor.at(t[0])) if (den.offset.count(closing_key(*z,t))) return true;
            return false;
        };
        for (const auto& t : tasks) {
            const bool live=has_e(t);
            bool project=vs.count(t) && has_e(mirror(t,period));
            for (auto z : neighbor[t[1]]) {
                const auto vk=metric_key(*z,t);
                if (!vs.count(vk)) continue;
                auto dk=mirror(vk,period);
                if (live) reserve(dk);
                if (den.offset.count(dk)) project=true;
            }
            if (project) for (auto z : anchor.at(t[0])) reserve(closing_key(*z,t));
        }
        values.clear();
        values.resize(words);
        if (words) zero(stream,values,words);
    }
    double* output(const Key& k) {
        auto& r=results.at(k);
        r.active=true;
        return values.data()+r.offset;
    }

    // E_j(v,q,k,-U) = sum_{l,S} C_j(v,q,l,S) D(l,k,-U-S).
    // H with identical indexing is closed with C_j in the reverse direction.
    bool endpoint(const Key& t, const Packed& den, Buffer& panel, bool project) {
        const int j=t[0], k=t[1], nk=n(k), rows=m(j)*n(j);
        if (!project) zero(stream,panel,rows*nk);
        bool live=false;
        for (auto z : anchor[j]) {
            const auto dst=closing_key(*z,t);
            const auto pos=den.offset.find(dst);
            if (!project && pos==den.offset.end()) continue;
            const int l=int(z->k.size()), nr=int(z->aux.size()*z->p.size());
            const Slice ds{1,l,nk,n(dst[0]),nk,id(z->neighbor),nullptr};
            const Slice es{1,nr,nk,rows,nk,id(z->rows),nullptr};
            const auto src=c.data()+z->off;
            if (project) {
                transfer(grid,x.data(),panel.data(),es,false);
                ddla::gemm(stream,'N','T',nk,l,nr,1.,x.data(),nk,src,l,0.,y.data(),nk);
                transfer(grid,output(dst),y.data(),ds,true);
                profile.projection_flops+=2.*nr*nk*l;
            } else {
                transfer(grid,x.data(),d.data()+pos->second,ds,false);
                ddla::gemm(stream,'N','N',nk,nr,l,1.,x.data(),nk,src,l,0.,y.data(),nk);
                transfer(grid,panel.data(),y.data(),es,true);
                profile.cd_flops+=2.*nr*nk*l;
            }
            live=true;
        }
        return live;
    }

    std::vector<double> enorm(const Key& t, const Buffer& e) {
        const int rows=m(t[0]), nq=n(t[0]), nk=n(t[1]), size=nq*nk;
        std::vector<double> ss(size), result(nk);
#if GDLA_HAS_ATOM_PAIR_KERNELS
        if (grid.on_device()) {
            device_exx_norms(ddla::ddlaGetStream(stream),x.data(),e.data(),rows,size);
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(stream,ss.data(),x.data(),size*sizeof(double)));
            sync();
        } else
#endif
        for (int v=0; v<rows; ++v) for (int i=0; i<size; ++i) {
            const double a=e.data()[v*size+i];
            ss[i]+=a*a;
        }
        for (int i=0; i<size; ++i) {
            check(std::isfinite(ss[i]),"Invalid screened exchange E norm");
            result[i%nk]=std::max(result[i%nk],std::sqrt(ss[i]));
        }
        return result;
    }

    void send_indices() {
        indices.resize(maps.size());
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(stream,indices.data(),maps.data(),maps.size()*sizeof(int)));
    }

    // Add 2 G_j(v,q,k) using the opposite E_b(u,k,q). Final inverse
    // transpose averaging restores the second mixed attachment.
    void mixed(const Key& t, const Metric& w, Buffer& opposite) {
        const int nq=n(t[0]), nk=n(t[1]), size=nq*nk;
        const int nv=int(w.v.size()), nu=int(w.u.size());
        transfer(grid,x.data(),opposite.data(),{1,nu,size,m(t[1]),size,id(w.cols),nullptr},false);
        ddla::gemm(stream,'N','N',size,nv,nu,2.,x.data(),size,v.data()+w.off,nu,0.,y.data(),size);
        maps.clear();
        for (int k=0; k<nk; ++k) for (int q=0; q<nq; ++q) maps.push_back(q*nk+k);
        send_indices();
        transfer(grid,h.data(),y.data(),{1,nv,size,m(t[0]),size,id(w.rows),indices.data()},true);
        sync();
        maps.clear();
        profile.mixed_flops+=2.*size*nv*nu;
    }

    void flush(Buffer& e) {
        if (pending.empty()) return;
        const auto count=pending.size();
        using Shape=std::array<int,3>;
        std::map<Shape,std::vector<const Product*>> groups;
        for (const auto& p : pending) groups[{p.len,p.nv,p.common}].push_back(&p);
        std::array<double*,3*batch_limit> host;
        std::size_t num=0;
        for (const auto& [shape,list] : groups) for (const auto* p : list) {
            host[num]=x.data()+p->xf;
            host[count+num]=y.data()+p->yf;
            host[2*count+num]=f.data()+p->ff;
            ++num;
        }
        try {
            send_indices();
            auto base=indices.data();
            if (groups.size()!=count)
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(stream,pointers.data(),host.data(),3*count*sizeof(double*)));
            for (const auto& p : pending) {
                const auto& z=*p.z;
                const auto& w=*p.w;
                transfer(grid,x.data()+p.xf,c.data()+z.off,
                         {1,p.common,p.len,int(z.aux.size()),int(z.norm.size()),base+p.ci,base+p.col},false);
                transfer(grid,y.data()+p.yf,v.data()+w.off,
                         {1,p.nv,p.common,p.nv,int(w.u.size()),nullptr,base+p.vi},false);
            }
            num=0;
            for (const auto& [shape,list] : groups) {
                const auto [l,r,k]=shape;
                if (list.size()>1) {
                    auto ptr=pointers.data()+num;
                    ddla::gemmBatched<double>(stream,'N','N',l,r,k,1.,ptr,l,ptr+count,k,
                                              0.,ptr+2*count,l,int(list.size()));
                    profile.batched_tiles+=list.size();
                } else {
                    ddla::gemm(stream,'N','N',l,r,k,1.,host[num],l,host[count+num],k,0.,host[2*count+num],l);
                }
                num+=list.size();
            }
            // Accumulate in the original order. Only CV has disjoint outputs.
            for (const auto& p : pending) {
                const int np=n(p.dk[0]), nq=n(p.dk[1]), nk=n(p.z->key[1]);
                auto update = [&](const Panel& a, bool direct) {
                    if (!a.np) return;
                    const int width=p.nv*a.nk;
                    expand(grid,x.data(),f.data()+p.ff,{a.np,p.nv,a.nk,p.len,base+a.map,p.dense});
                    const Slice large{1,nq*p.nv,a.nk,m(p.dk[1])*nq,nk,id(p.w->qv),base+a.k};
                    const Slice ao_slice{1,a.np,nq,np,nq,base+a.p,nullptr};
                    if (direct) {
                        transfer(grid,y.data(),e.data(),large,false);
                        ddla::gemm(stream,'T','N',nq,a.np,width,1.,y.data(),width,x.data(),width,0.,small.data(),nq);
                        transfer(grid,output(p.dk),small.data(),ao_slice,true);
                    } else {
                        transfer(grid,small.data(),d.data()+p.den,ao_slice,false);
                        ddla::gemm(stream,'N','T',width,nq,a.np,1.,x.data(),width,small.data(),nq,0.,y.data(),width);
                        transfer(grid,h.data(),y.data(),large,true);
                    }
                    profile.update_flops+=2.*width*nq*a.np;
                };
                update(p.fe,true);
                update(p.fd,false);
            }
            sync();
        } catch (...) {
            ddla::ddlaSynchronize(stream);
            throw;
        }
        ++profile.cv_windows;
        pending.clear();
        maps.clear();
        used_x=used_y=used_f=0;
    }

    // Screen the two uses of F independently. Compact their union once,
    // with rows indexed by p for FE and by k for FD.
    bool product(const Coefficient& z, const Key& vk, const Metric& w, const Packed& den,
                 const std::vector<double>& en, Buffer& e, EXXScreening screen) {
        const auto dk=mirror(vk,period);
        auto pos=den.offset.find(dk);
        if (en.empty() && pos==den.offset.end()) return false;
        const int nv=int(w.v.size());
        const double hc=pos==den.offset.end() ? 0 : dmax.at(dk)*peak.at(dk[1]);
        Ids ca,va;
        for (std::size_t i=0,j=0; i<z.aux.size() && j<w.u.size();) {
            if (z.aux[i]<w.u[j]) ++i;
            else if (w.u[j]<z.aux[i]) ++j;
            else { ca.push_back(int(i++)); va.push_back(int(j++)); }
        }
        if (ca.empty()) return false;
        ++profile.blocks;
        profile.pairs+=z.norm.size();
        if (screen.block_threshold>0) {
            double upper=z.peak*w.norm*hc;
            if (!en.empty()) for (std::size_t a=0; a<z.k.size(); ++a)
                upper=std::max(upper,z.max_by_k[a]*w.norm*en[z.k[a]]);
            // The same multiplication order makes this a conservative
            // envelope for both per-column scores at equal thresholds.
            if (upper<=screen.block_threshold) {
                ++profile.blocks_skipped;
                return false;
            }
        }
        Ids selected;
        Ids fe(z.norm.size(),-1), fd(z.norm.size(),-1);
        int nfe=0,nh=0;
        const auto eps=screen.orbital_threshold;
        if (eps>0) profile.pairs_tested+=z.norm.size();
        int index=0;
        for (std::size_t i=0; i<z.p.size(); ++i) for (int k : z.k) {
            const int col=index++;
            const double factor=z.norm[col]*w.norm;
            const bool first=!en.empty() && (eps==0 || factor*en[k]>eps);
            const bool second=pos!=den.offset.end() && (eps==0 || factor*hc>eps);
            if (first) fe[col]=0;
            if (second) fd[col]=0;
        }
        const bool axes_only=screen.selection==EXXSelection::RowsAndColumns;
        if (axes_only && eps>0) {
            close_axes(fe,int(z.k.size()));
            close_axes(fd,int(z.k.size()));
        }
        for (int col=0; col<index; ++col) {
            if (fe[col]<0 && fd[col]<0) continue;
            const int r=int(selected.size());
            selected.push_back(col);
            if (fe[col]>=0) { fe[col]=r; ++nfe; }
            if (fd[col]>=0) { fd[col]=r; ++nh; }
        }
        if (selected.empty()) return false;
        const int common=int(ca.size()), len=int(selected.size());
        const std::size_t sx=std::size_t(common)*len, sy=std::size_t(nv)*common, sf=std::size_t(nv)*len;
        if (pending.size()==batch_limit || used_x+sx>x.size() || used_y+sy>y.size() || used_f+sf>f.size())
            flush(e);
        const auto ci=append(maps,ca), vi=append(maps,va), col=append(maps,selected);
        const Panel first(maps,z,fe), second(maps,z,fd);
        pending.push_back({&z,&w,dk,pos==den.offset.end()?0:pos->second,ci,vi,col,used_x,used_y,used_f,
                           common,len,nv,first,second,axes_only || eps==0});
        used_x+=sx;
        used_y+=sy;
        used_f+=sf;
        ++profile.tiles_built;
        profile.pairs_kept+=len;
        profile.fe_pairs+=nfe;
        profile.hc_pairs+=nh;
        profile.cv_flops+=2.*nv*common*len;
        return nh!=0;
    }

    void finish(const Key& t, const Packed& density, Buffer& current, bool live,
                Buffer& other, bool reverse_live, EXXScreening screen) {
        const auto j=t[0];
        zero(stream,h,m(j)*n(j)*n(t[1]));
        const auto g=vs.find(t);
        bool project=reverse_live && g!=vs.end();
        if (project) mixed(t,g->second,other);
        const bool test=screen.block_threshold>0 || screen.orbital_threshold>0;
        std::vector<double> en;
        if (live) en=test ? enorm(t,current) : std::vector<double>(n(t[1]));
        for (auto z : neighbor[t[1]]) {
            // Stored metric is V_ji(-T). Its row dimension is the output auxiliary.
            auto vk=metric_key(*z,t);
            auto it=vs.find(vk);
            if (it!=vs.end())
                project|=product(*z,vk,it->second,density,en,current,screen);
        }
        flush(current);
        if (project) endpoint(t,density,h,true);
    }

    Native apply(const Native& input, EXXScreening screen) {
        profile={};
        pending.clear();
        maps.clear();
        used_x=used_y=used_f=0;
        check(screen.selection==EXXSelection::RowsAndColumns || screen.selection==EXXSelection::OrbitalPairs,
              "Invalid orbital selection");
        for (auto eps : {screen.block_threshold,screen.orbital_threshold})
            check(std::isfinite(eps) && eps>=0,"Invalid screened exchange threshold");
        Packed density(input,G,ao,aux,period);
        density.check_symmetry(ao,period,tol);
        results.clear();
        dmax.clear();
        if (vs.empty() || density.words.empty()) return {};
        for (auto [k,start] : density.offset) {
            double peak=0;
            for (int i=0; i<n(k[0])*n(k[1]); ++i)
                peak=std::max(peak,std::abs(density.words[start+i]));
            dmax[k]=peak;
        }
        plan_outputs(density);
        if (values.empty()) return {};
        upload(stream,d,density);
        for (const auto& t : tasks) {
            const auto u=mirror(t,period);
            const bool paired=tasks.count(u);
            if (paired && u<t) continue;
            const bool first=endpoint(t,density,e0,false);
            const bool second=u==t ? first : paired && endpoint(u,density,e1,false);
            finish(t,density,e0,first,u==t ? e0 : e1,second,screen);
            if (paired && t!=u) finish(u,density,e1,second,e0,first,screen);
        }
        Native out;
        std::vector<double> host(values.size());
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(stream,host.data(),values.data(),host.size()*sizeof(double)));
        sync();
        for (const auto& [k,block] : results) {
            if (!block.active) continue;
            const auto rev=mirror(k,period);
            auto& x=out[k[0]][{k[1],cell(k)}];
            auto& y=out[rev[0]][{rev[1],cell(rev)}];
            const auto ni=ao.at(k[0]), nj=ao.at(k[1]);
            auto allocate=[](auto& t,std::size_t rows,std::size_t cols) {
                if (t.empty()) {
                    t=RI::Tensor<double>({rows,cols});
                    std::fill_n(t.ptr(),rows*cols,0.);
                }
            };
            allocate(x,ni,nj);
            allocate(y,nj,ni);
            const auto buf=host.data()+block.offset;
            for (std::size_t i=0; i<ni; ++i) for (std::size_t j=0; j<nj; ++j) {
                const auto a=.5*buf[i*nj+j];
                x.ptr()[i*nj+j]+=a;
                y.ptr()[j*ni+i]+=a;
            }
        }
        return out;
    }
};

ScreenedEXXPlan::ScreenedEXXPlan(Grid grid,Basis ao,Basis aux,Cell period,
                                 const Blocks& c,const Blocks& v,double tol,EXXPartition partition)
  : impl_(std::make_unique<Impl>(grid,std::move(ao),std::move(aux),period,c,v,tol,partition)) {}
ScreenedEXXPlan::~ScreenedEXXPlan()=default;
ScreenedEXXPlan::Native ScreenedEXXPlan::apply(const Native& d,EXXScreening screen) {
    return impl_->apply(d,screen);
}
ScreenedEXXPlan::Stats ScreenedEXXPlan::stats() const { return impl_->profile; }
} // namespace gdla::contractions
