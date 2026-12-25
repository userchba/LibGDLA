#include "detail/periodic_exx.hpp"

namespace gdla::contractions {
using namespace exx_detail;
namespace {
struct Left {
    Key k;
    std::size_t offset;
    int first, second;
};

// One V(I,J,T) times C(J,L,S), reused by the entire row of left C(I,K,R).
struct Tile {
    Key v, right;
    std::size_t vo, co;
    int mi, mj, j, l;
    bool self;
    std::size_t offset = 0;
    bool retained = false;

    std::size_t words() const { return std::size_t(mi)*j*l; }
    double flops() const { return 2.0*words()*mj; }
};

} // namespace

using namespace periodic_detail;

struct PeriodicEXXPlan::Impl {
    Grid grid;
    ddla::DdlaHandle_t q;
    Basis ao, aux;
    Cell period;
    Options options;
    Stats profile;
    std::map<int, std::vector<Left>> rows;
    std::vector<Tile> tiles;
    Buffer c, v, left, cv, scratch, d, h;

    Impl(Grid g, Basis a, Basis m, Cell p, const Native& cs, const Native& vs, Options opts)
        : grid(g), q(g.handle()), ao(std::move(a)), aux(std::move(m)), period(p), options(opts),
          c(q), v(q), left(q), cv(q), scratch(q), d(q), h(q) {
        if (g.size() != 1) throw std::invalid_argument("PeriodicEXXPlan requires a one-rank grid");
#if !GDLA_HAS_ATOM_PAIR_KERNELS
        if (g.on_device()) throw std::logic_error("GPU periodic exchange requires device kernels");
#endif
        for (int n : period) if (n <= 0) throw std::invalid_argument("Invalid exchange period");
        if (!std::isfinite(opts.symmetry_tolerance) || opts.symmetry_tolerance < 0)
            throw std::invalid_argument("Invalid exchange symmetry tolerance");
        const Packed coeff(cs, C, ao, aux, p), metric(vs, W, ao, aux, p);
        if (opts.transpose_symmetry) metric.check_symmetry(aux, p, opts.symmetry_tolerance);
        for (const auto& [k, off] : coeff.offset)
            rows[k[0]].push_back({k, off, int(ao.at(k[0])), int(ao.at(k[1]))});

        plan(metric.offset);
        if (tiles.empty()) return;
        upload(q, c, coeff);
        upload(q, v, metric);
        left.resize(2*c.size());
        for (const auto& [i, row] : rows) for (const auto& entry : row)
            pack(grid, left.data() + 2*entry.offset, c.data() + entry.offset,
                 int(aux.at(i)), entry.first, entry.second);
        for (const auto& t : tiles) if (t.retained) {
            build(t);
            profile.setup_flops += t.flops();
        }
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(q));
        if (profile.retained == tiles.size()) {
            c.reset();
            v.reset();
        }
    }

    void plan(const Offsets& metric) {
        std::map<int, int> max_width;
        for (const auto& [i, row] : rows) for (const auto& e : row)
            max_width[i] = std::max({max_width[i], e.first, e.second});

        std::size_t largest = 0, work = 0;
        for (const auto& [vk, vo] : metric) {
            const int i = vk[0], j = vk[1];
            if (!rows.count(i) || !rows.count(j)) continue;
            const auto reverse = mirror(vk, period);
            if (options.transpose_symmetry && reverse < vk) continue;
            for (const auto& r : rows.at(j)) {
                Tile t{vk, r.k, vo, r.offset, int(aux.at(i)), int(aux.at(j)),
                       r.first, r.second, options.transpose_symmetry && vk == reverse};
                // Validate every flattened GEMM dimension before narrowing to int.
                const auto width = std::size_t(std::max(t.j, t.l));
                const auto n = count({aux.at(i), std::size_t(t.j), std::size_t(t.l)});
                count({std::size_t(max_width[i]), width});
                work = std::max(work, aux.at(i)*width*max_width[i]);
                largest = std::max(largest, 2*std::size_t(n));
                tiles.push_back(t);
            }
        }
        const auto limit = options.cv_bytes/sizeof(double);
        if (limit < largest) throw std::length_error("CV budget cannot hold the largest exchange tile");
        // Group equal shapes. Reserve a single reusable slot only if streaming is needed.
        std::stable_sort(tiles.begin(), tiles.end(), [](const Tile& a, const Tile& b) {
            return std::tie(a.mj,a.mi,a.j,a.l) > std::tie(b.mj,b.mi,b.j,b.l);
        });
        std::size_t used = 0;
        bool fits = true;
        for (const auto& t : tiles) {
            if (2*t.words() > limit - used) { fits = false; break; }
            used += 2*t.words();
        }
        used = 0;
        const auto capacity = fits ? limit : limit - largest;
        for (auto& t : tiles) if (2*t.words() <= capacity - used) {
            t.retained = true;
            t.offset = used;
            used += 2*t.words();
            ++profile.retained;
        }
        for (auto& t : tiles) if (!t.retained) t.offset = used;
        if (!fits) used += largest;
        cv.resize(used);
        scratch.resize(work);
        profile.tiles = tiles.size();
        profile.cv_bytes = used*sizeof(double);
    }

    void build(const Tile& t) {
        const int jl = t.j*t.l;
        ddla::gemm(q, 'N','N', jl,t.mi,t.mj, 1., c.data()+t.co,jl, v.data()+t.vo,t.mj,
                   0., scratch.data(),jl);
        pack(grid, cv.data()+t.offset, scratch.data(), t.mi,t.j,t.l);
    }

    // Enumerate sparse products without storing an O(C^2 * cells) schedule.
    // x,y select the open endpoints. D uses the complementary two endpoints.
    template<class Visit>
    void walk(const Tile& t, const Offsets& density, Visit visit) const {
        for (const auto& a : rows.at(t.v[0])) {
            if (t.self && t.right < a.k) break; // rows are in canonical key order
            const bool equal = t.self && a.k == t.right;
            const Cell r = cell(a.k), s = cell(t.right);
            auto output = [&](int x, int y) {
                return key(a.k[x], t.right[y],
                           displacement(cell(t.v), y ? s : Cell{}, x ? r : Cell{}, period));
            };
            for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y) {
                if (equal && y < x) continue;
                const auto it = density.find(output(1-x, 1-y));
                if (it != density.end())
                    visit(a, x, y, it->second, output(x,y), equal && x == y ? 0.5 : 1.);
            }
        }
    }

    Native apply(const Native& input) {
        const Packed density(input, G, ao, aux, period);
        if (options.transpose_symmetry)
            density.check_symmetry(ao, period, options.symmetry_tolerance);

        Offsets out;
        std::size_t size = 0;
        auto add = [&](const Key& k) {
            if (out.emplace(k,size).second) {
                const auto n = std::size_t(count(shape(G, k, ao, aux)));
                if (n > std::numeric_limits<std::size_t>::max()/sizeof(double) - size)
                    throw std::length_error("Periodic exchange output too large");
                size += n;
            }
        };
        if (!density.offset.empty()) for (const auto& t : tiles)
            walk(t, density.offset, [&](const Left&, int, int, std::size_t, const Key& k, double) {
                add(k);
                if (options.transpose_symmetry) add(mirror(k,period));
            });
        if (!size) {
            profile.products = 0;
            profile.update_flops = 0;
            return {};
        }

        std::vector<double> host(size);
        h.resize(size);
        upload(q, d, density);
        ddla::DDLA_CHECK(ddla::ddlaMemset(q, h.data(), 0, size*sizeof(double)));
        std::size_t products = 0;
        double flops = 0;
        for (const auto& t : tiles) {
            bool ready = t.retained;
            walk(t, density.offset, [&](const Left& a, int x, int y, std::size_t off,
                                        const Key& k, double weight) {
                if (!ready) {
                    build(t);
                    flops += t.flops();
                    ready = true;
                }
                const int ni = x ? a.second : a.first, nk = x ? a.first : a.second;
                const int nj = y ? t.l : t.j, nl = y ? t.j : t.l;
                const auto lhs = left.data() + 2*a.offset + std::size_t(x)*t.mi*ni*nk;
                const auto rhs = cv.data() + t.offset + y*t.words();
                // [i,mu,k] D[k,l] -> U[i,mu,l], then U (VC)^T.
                ddla::gemm(q, 'N','N', nl,ni*t.mi,nk, 1., d.data()+off,nl, lhs,nk,
                           0., scratch.data(),nl);
                ddla::gemm(q, 'T','N', nj,ni,t.mi*nl, weight, rhs,t.mi*nl, scratch.data(),t.mi*nl,
                           1., h.data()+out.at(k),nj);
                flops += 2.0*ni*t.mi*nl*(double(nk)+nj);
                ++products;
            });
        }
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(q, host.data(), h.data(), size*sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(q));

        Native result;
        for (const auto& [k, off] : out) {
            const auto n = ao.at(k[0]), m = ao.at(k[1]);
            RI::Tensor<double> block({n,m});
            std::copy_n(host.data()+off, n*m, block.ptr());
            if (options.transpose_symmetry) {
                const auto other = host.data() + out.at(mirror(k,period));
                for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < m; ++j)
                    block.ptr()[i*m+j] += other[j*n+i];
            }
            result[k[0]][{k[1],cell(k)}] = std::move(block);
        }
        profile.products = products;
        profile.update_flops = flops;
        return result;
    }
};

PeriodicEXXPlan::PeriodicEXXPlan(Grid grid, Basis ao, Basis aux, Cell period,
                                 const Native& c, const Native& v, Options opts)
    : impl_(std::make_unique<Impl>(grid, std::move(ao), std::move(aux), period, c, v, opts)) {}
PeriodicEXXPlan::~PeriodicEXXPlan() = default;
PeriodicEXXPlan::Native PeriodicEXXPlan::apply(const Native& d) { return impl_->apply(d); }
PeriodicEXXPlan::Stats PeriodicEXXPlan::stats() const { return impl_->profile; }

} // namespace gdla::contractions
