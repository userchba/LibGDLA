#include <gdla/contractions/indexed_exx_plan.hpp>
#include "detail/periodic_exx.hpp"
#include "detail/exx_slice.hpp"
#include <functional>

namespace gdla::contractions {
namespace {
using namespace periodic_detail;
using namespace exx_detail;
using Input = IndexedEXXPlan::Block;
using Axis = std::vector<int>;
constexpr auto identity = std::numeric_limits<std::size_t>::max();

void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

// Each column of an intersection maps the same physical auxiliary index
// to its compact location in C and V. Reuse the maps for all four closures.
struct Join {
    int n;
    std::size_t coeff, metric;
};
struct Indices {
    std::vector<int> words;

    std::size_t add(const Axis& axis, std::size_t full) {
        if (axis.size() == full) return identity;
        const auto off = words.size();
        words.insert(words.end(),axis.begin(),axis.end());
        return off;
    }

    Join intersect(const Axis& a, const Axis& b) {
        if (a == b) return {int(a.size()),identity,identity};
        Axis left, right;
        std::size_t i = 0, j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] < b[j]) ++i;
            else if (b[j] < a[i]) ++j;
            else {
                left.push_back(int(i++));
                right.push_back(int(j++));
            }
        }
        return {int(left.size()),add(left,a.size()),add(right,b.size())};
    }
};

struct Coeff {
    Key key;
    std::size_t off, words;
    int m, n[2];
    std::size_t ao_map[2];
    double bound[2];
};

struct Link {
    const Coeff* c;
    Join join;
};

struct Group {
    Key key;
    std::size_t off;
    int m, n;
    bool self;
    double bound;
    std::vector<Link> left, right;
};

struct Target {
    std::size_t offset, count = 0;
    long double discarded = 0;
};

using Blocks = std::map<Key, const Input*>;
Blocks validate(const IndexedEXXPlan::Blocks& src, Field field, const Basis& ao,
                const Basis& aux, Cell period) {
    Blocks result;
    for (const auto& [k,b] : src) {
        auto full = shape(field,k,ao,aux);
        check(b.axes.size() == full.size(),"Incorrect indexed exchange block rank");
        auto dims = full;
        for (std::size_t a = 0; a < full.size(); ++a) {
            const auto& ids = b.axes[a];
            check(!ids.empty() && ids.front() >= 0 && std::size_t(ids.back()) < full[a] &&
                  std::adjacent_find(ids.begin(),ids.end(),std::greater_equal<int>()) == ids.end(),
                  "Invalid indexed exchange support");
            dims[a] = ids.size();
        }
        check(has_valid_shape_and_storage(b.values,dims),"Incorrect indexed exchange tensor");
        const auto folded = key(k[0],k[1],displacement(cell(k),{},{},period));
        check(result.emplace(folded,&b).second,"Duplicate folded indexed exchange key");
    }
    return result;
}

double frobenius(const double* base, int n) {
    long double sum = 0;
    for (int k = 0; k < n; ++k) {
        const long double a = base[k];
        sum += a*a;
    }
    return double(std::sqrt(sum));
}

// Keep all allocations and exception handling outside the OpenMP region.
struct BoundsJob {
    Coeff* entry;
    const double* values;
    std::vector<long double> sums;
};

bool get_bounds(BoundsJob& job) {
    auto& c = *job.entry;
    auto values = job.values;
    auto rows = job.sums.data();
    auto cols = rows+c.n[0];
    for (int m = 0; m < c.m; ++m) for (int i = 0; i < c.n[0]; ++i)
        for (int j = 0; j < c.n[1]; ++j) {
            const long double a = *values++;
            if (!std::isfinite(a)) return false;
            rows[i] += a*a;
            cols[j] += a*a;
        }
    c.bound[0] = double(std::sqrt(*std::max_element(rows,cols)));
    c.bound[1] = double(std::sqrt(*std::max_element(cols,cols+c.n[1])));
    return true;
}

template<class T>
void copy_to(ddla::DdlaHandle_t q, ddla::vector<T>& dst, const std::vector<T>& words) {
    dst.resize(words.size());
    if (!words.empty()) ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,dst.data(),words.data(),words.size()*sizeof(T)));
}

void transfer(Grid grid, double* dst, const double* src, Slice s, bool scatter) {
#if GDLA_HAS_ATOM_PAIR_KERNELS
    if (grid.on_device()) {
        device_slice(ddla::ddlaGetStream(grid.handle()),dst,src,s,scatter);
        return;
    }
#else
    (void)grid;
#endif
    int t = 0;
    for (int b = 0; b < s.batches; ++b) for (int i = 0; i < s.rows; ++i)
        for (int j = 0; j < s.cols; ++j, ++t) {
            const int k = (b*s.source_rows+(s.r ? s.r[i] : i))*s.source_cols+(s.c ? s.c[j] : j);
            if (scatter) dst[k] += src[t];
            else dst[t] = src[k];
        }
}
} // namespace

using namespace periodic_detail;
using namespace exx_detail;

struct IndexedEXXPlan::Impl {
    Grid grid;
    ddla::DdlaHandle_t q;
    Basis ao, aux;
    Cell period;
    Options options;
    Stats profile;
    std::map<Key,Coeff> entries;
    std::vector<Group> groups;
    ddla::vector<int> ids;
    Buffer c, v, left, cv, work, compact, matrix, d, h;

    Impl(Grid g, Basis a, Basis m, Cell p, const IndexedEXXPlan::Blocks& cs,
         const IndexedEXXPlan::Blocks& vs, Options opts)
        : grid(g), q(g.handle()), ao(std::move(a)), aux(std::move(m)), period(p), options(opts),
          ids(q), c(q), v(q), left(q), cv(q), work(q), compact(q), matrix(q), d(q), h(q) {
        check(g.size() == 1,"Indexed exchange needs a single rank");
#if !GDLA_HAS_ATOM_PAIR_KERNELS
        check(!g.on_device(),"Indexed exchange device kernels unavailable");
#endif
        for (auto n : p) check(n > 0,"Invalid indexed exchange period");
        check(std::isfinite(opts.symmetry_tolerance) && opts.symmetry_tolerance >= 0,
              "Invalid indexed exchange symmetry tolerance");
        const auto coeff = validate(cs,C,ao,aux,p), metric = validate(vs,W,ao,aux,p);
        std::size_t words_c = 0, words_v = 0;
        std::vector<BoundsJob> jobs;
        Indices table;
        std::map<int,std::vector<const Coeff*>> rows;
        for (const auto& [k,ptr] : coeff) {
            const auto& ax = ptr->axes;
            const auto n = ptr->values.data->size();
            Coeff e{k,words_c,n,int(ax[0].size()),{int(ax[1].size()),int(ax[2].size())},
                    {table.add(ax[1],ao.at(k[0])),table.add(ax[2],ao.at(k[1]))},{}};
            if (n > std::numeric_limits<std::size_t>::max()/(2*sizeof(double))-words_c)
                throw std::length_error("Indexed exchange coefficients too large");
            words_c += n;
            auto entry = &entries.emplace(k,e).first->second;
            rows[k[0]].push_back(entry);
            jobs.push_back({entry,ptr->values.ptr(),std::vector<long double>(ax[1].size()+ax[2].size())});
        }
        int invalid = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) reduction(|:invalid) if(words_c > 262144 && jobs.size() > 1)
#endif
        for (std::size_t i = 0; i < jobs.size(); ++i)
            invalid |= !get_bounds(jobs[i]);
        check(!invalid,"Nonfinite indexed coefficient");

        std::size_t tile = 0, tmp = 0, selected = 0, mat = 0;
        for (const auto& [k,ptr] : metric) {
            const auto rev = mirror(k,p);
            const auto it = metric.find(rev);
            check(it != metric.end(),"Missing inverse indexed interaction");
            if (rev < k) continue;
            const auto& other = *it->second;
            const auto& ax = ptr->axes;
            check(ax[0] == other.axes[1] && ax[1] == other.axes[0],"Asymmetric indexed interaction axes");
            const auto u = ptr->values.ptr(), w = other.values.ptr();
            const int ni = int(ax[0].size()), nj = int(ax[1].size());
            for (int i = 0; i < ni; ++i) for (int j = 0; j < nj; ++j)
                check(std::abs(u[i*nj+j]-w[j*ni+i]) <= opts.symmetry_tolerance,
                      "Asymmetric indexed interaction");
            Group group{k,words_v,ni,nj,k==rev,
                        std::max(frobenius(u,ni*nj),frobenius(w,ni*nj)),{},{}};
            auto link = [&](int side, std::vector<Link>& links) {
                for (auto e : rows[group.key[side]]) {
                    const auto join = table.intersect(coeff.at(e->key)->axes[0],ax[side]);
                    if (join.n) links.push_back({e,join});
                }
            };
            link(0,group.left);
            link(1,group.right);
            if (group.left.empty() || group.right.empty()) continue;
            int widest = 0;
            for (auto a : group.left) {
                widest = std::max({widest,a.c->n[0],a.c->n[1]});
                selected = std::max(selected,a.c->words);
            }
            for (auto b : group.right) {
                const auto j = std::size_t(b.c->n[0]), l = std::size_t(b.c->n[1]);
                const auto words = std::size_t(count({std::size_t(ni),j,l}));
                tile = std::max(tile,words);
                tmp = std::max(tmp,std::size_t(count({std::size_t(widest),std::size_t(ni),std::max(j,l)})));
                selected = std::max({selected,b.c->words,words});
                mat = std::max({mat,std::size_t(ni)*nj,std::size_t(widest)*std::max(j,l)});
            }
            groups.push_back(std::move(group));
            if (std::size_t(ni)*nj > std::numeric_limits<std::size_t>::max()/sizeof(double)-words_v)
                throw std::length_error("Indexed exchange interaction too large");
            words_v += std::size_t(ni)*nj;
        }
        if (!tile) return;
        if (tile > opts.cv_bytes/(2*sizeof(double)))
            throw std::length_error("Insufficient indexed exchange CV capacity");
        profile.cv_bytes = tile*2*sizeof(double);
        copy_to(q,ids,table.words);
        c.resize(words_c);
        v.resize(words_v);
        left.resize(2*words_c);
        cv.resize(2*tile);
        work.resize(std::max(tile,tmp));
        compact.resize(selected);
        matrix.resize(mat);
        // The caller's blocks stay alive until synchronization. Copy directly
        // into the final layout rather than building a second host snapshot.
        for (const auto& a : jobs) {
            const auto& e = *a.entry;
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,c.data()+e.off,a.values,e.words*sizeof(double)));
            pack(grid,left.data()+2*e.off,c.data()+e.off,e.m,e.n[0],e.n[1]);
        }
        for (const auto& group : groups) {
            const auto& t = metric.at(group.key)->values;
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,v.data()+group.off,t.ptr(),t.data->size()*sizeof(double)));
        }
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(q));
    }

    const int* index(std::size_t off) { return off == identity ? nullptr : ids.data()+off; }

    const double* gather(const double* src, Buffer& dst, Slice s) {
        if (s.identity()) return src;
        transfer(grid,dst.data(),src,s,false);
        return dst.data();
    }

    void build(const Group& g, Link b) {
        const auto& r = *b.c;
        const int jl = r.n[0]*r.n[1], common = b.join.n;
        const auto rhs = gather(c.data()+r.off,compact,
                                {1,common,jl,r.m,jl,index(b.join.coeff),nullptr});
        const auto metric = gather(v.data()+g.off,matrix,
                                   {1,g.m,common,g.m,g.n,nullptr,index(b.join.metric)});
        ddla::gemm(q,'N','N',jl,g.m,common,1.,rhs,jl,metric,common,0.,work.data(),jl);
        pack(grid,cv.data(),work.data(),g.m,r.n[0],r.n[1]);
        ++profile.tiles_built;
        profile.update_flops += 2.*jl*g.m*common;
    }

    void close(const Group& g, Link a, Link b, int x, int y, std::size_t doff,
               std::size_t hoff, double weight) {
        const auto& l = *a.c;
        const auto& r = *b.c;
        const int ni = l.n[x], nk = l.n[1-x], nj = r.n[y], nl = r.n[1-y], common = a.join.n;
        const Slice ds{1,nk,nl,int(ao.at(l.key[1-x])),int(ao.at(r.key[1-y])),
                       index(l.ao_map[1-x]),index(r.ao_map[1-y])};
        const Slice hs{1,ni,nj,int(ao.at(l.key[x])),int(ao.at(r.key[y])),
                       index(l.ao_map[x]),index(r.ao_map[y])};
        const auto den = gather(d.data()+doff,matrix,ds);
        const auto lhs = gather(left.data()+2*l.off+x*l.words,compact,
                                {ni,common,nk,l.m,nk,index(a.join.coeff),nullptr});
        ddla::gemm(q,'N','N',nl,ni*common,nk,1.,den,nl,lhs,nk,0.,work.data(),nl);
        const auto rhs = gather(cv.data()+std::size_t(y)*g.m*nj*nl,compact,
                                {nj,common,nl,g.m,nl,index(a.join.metric),nullptr});
        auto dst = h.data()+hoff;
        ddla::gemm(q,'T','N',nj,ni,common*nl,weight,rhs,common*nl,work.data(),common*nl,
                   hs.identity() ? 1. : 0.,hs.identity() ? dst : matrix.data(),nj);
        if (!hs.identity()) transfer(grid,dst,matrix.data(),hs,true);
        ++profile.products;
        profile.update_flops += 2.*ni*common*nl*(nk+double(nj));
    }

    // Enumerate endpoint products twice without holding a four-centre work list.
    // Fixed terms contribute half before inverse-cell restoration.
    template<class Visit>
    void walk(const Offsets& density, Visit visit) {
        for (const auto& g : groups) for (auto b : g.right) {
            bool ready = false;
            for (auto a : g.left) {
                const auto& lk = a.c->key;
                const auto& rk = b.c->key;
                if (g.self && rk < lk) break;
                const bool equal = g.self && lk == rk;
                auto endpoint = [&](int x, int y) {
                    return key(lk[x],rk[y],displacement(cell(g.key),y ? cell(rk) : Cell{},
                                                         x ? cell(lk) : Cell{},period));
                };
                for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y) {
                    if (equal && y < x) continue;
                    const auto it = density.find(endpoint(1-x,1-y));
                    if (it != density.end())
                        visit(g,a,b,x,y,*it,endpoint(x,y),equal && x == y,ready);
                }
            }
        }
    }

    Native apply(const Native& input, double budget) {
        check(std::isfinite(budget) && budget >= 0,"Invalid omission budget");
        const Packed density(input,G,ao,aux,period);
        density.check_symmetry(ao,period,options.symmetry_tolerance);
        profile = Stats{profile.cv_bytes};
        if (density.words.empty() || groups.empty()) return {};

        std::map<Key,Target> outputs;
        std::size_t size = 0;
        auto add = [&](const Key& k) {
            auto [it,fresh] = outputs.emplace(k,Target{size});
            if (fresh) {
                const auto n = std::size_t(count(shape(G,k,ao,aux)));
                if (n > std::numeric_limits<std::size_t>::max()/sizeof(double)-size)
                    throw std::length_error("Indexed exchange output too large");
                size += n;
            }
            ++it->second.count;
        };
        walk(density.offset,[&](const Group&,Link,Link,int,int,const auto&,const Key& out,bool fixed,bool&) {
            ++profile.candidates;
            add(out);
            if (!fixed) add(mirror(out,period));
        });
        if (!size) return {};

        std::map<Key,double> norm;
        if (budget > 0) for (const auto& [k,start] : density.offset) {
            const auto rev = mirror(k,period);
            const int n = count(shape(G,k,ao,aux));
            const auto val = frobenius(density.words.data()+start,n);
            norm[k] = norm[rev] = std::max(val,norm[k]);
        }

        std::vector<double> host(size);
        upload(q,d,density);
        h.resize(size);
        ddla::DDLA_CHECK(ddla::ddlaMemset(q,h.data(),0,size*sizeof(double)));
        walk(density.offset,[&](const Group& g,Link a,Link b,int x,int y,const auto& den,
                                const Key& out,bool fixed,bool& ready) {
            auto& target = outputs.at(out);
            if (budget > 0) {
                // The two inverse outputs have the same directed count.
                // At a self-inverse output a non-fixed pair occupies two shares.
                const auto bound = static_cast<long double>(a.c->bound[x])*b.c->bound[y]*
                                   g.bound*norm.at(den.first);
                if (bound*target.count <= budget) {
                    target.discarded += bound;
                    if (!fixed) outputs.at(mirror(out,period)).discarded += bound;
                    return;
                }
            }
            if (!ready) {
                build(g,b);
                ready = true;
            }
            close(g,a,b,x,y,den.second,target.offset,fixed ? .5 : 1.);
        });
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,host.data(),h.data(),size*sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(q));
        Native result;
        for (const auto& [k,t] : outputs) {
            const auto n = ao.at(k[0]), m = ao.at(k[1]);
            RI::Tensor<double> block({n,m});
            const auto other = host.data()+outputs.at(mirror(k,period)).offset;
            for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < m; ++j)
                block.ptr()[i*m+j] = host[t.offset+i*m+j]+other[j*n+i];
            result[k[0]][{k[1],cell(k)}] = std::move(block);
            profile.max_omitted_bound = std::max(profile.max_omitted_bound,double(t.discarded));
        }
        return result;
    }
};

IndexedEXXPlan::IndexedEXXPlan(Grid grid, Basis ao, Basis aux, Cell period, const Blocks& c,
                               const Blocks& v, Options opts)
    : impl_(std::make_unique<Impl>(grid,std::move(ao),std::move(aux),period,c,v,opts)) {}
IndexedEXXPlan::~IndexedEXXPlan() = default;
IndexedEXXPlan::Native IndexedEXXPlan::apply(const Native& d, double budget) {
    return impl_->apply(d,budget);
}
IndexedEXXPlan::Stats IndexedEXXPlan::stats() const { return impl_->profile; }

} // namespace gdla::contractions
