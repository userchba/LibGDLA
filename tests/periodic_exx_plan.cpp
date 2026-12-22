#include <gdla/contractions/screened_exx_plan.hpp>
#include <gdla/contractions/indexed_exx_plan.hpp>
#include <gdla/contractions/periodic_exx_plan.hpp>
#include <gdla/contractions/periodic_exx.hpp>
#include <gdla/gdla.hpp>
#include <iostream>
#include <string>
#include <string_view>

namespace {
using Plan = gdla::contractions::PeriodicEXXPlan;
using Oracle = gdla::contractions::PeriodicEXX<double>;
using Map = Plan::Native;
using Cell = Plan::Cell;
using Tensor = RI::Tensor<double>;
const Plan::Basis ao{{2,2},{7,1}}, aux{{2,3},{7,2}};
const Cell period{4,3,1};
const std::map<int,Oracle::Position> positions{{2,{}},{7,{0.3,0.2,0.1}}};
const std::array<Oracle::Position,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};

void require(bool valid, const char* expr, int line) {
    if (!valid) throw std::runtime_error(std::string("Periodic exchange plan test at line ") +
                                         std::to_string(line) + " failed on " + expr);
}
#define check(expr) require((expr), #expr, __LINE__)
template<class E, class F> void expect(F&& f) {
    try { f(); } catch (const E&) { return; }
    throw std::runtime_error("Missing periodic exchange exception");
}

Tensor block(RI::Shape_Vector dims, double seed) {
    Tensor t(dims);
    for (std::size_t i = 0; i < t.data->size(); ++i) t.ptr()[i] = seed + 0.013*i;
    return t;
}

Map symmetric(const Plan::Basis& b) {
    Map result;
    auto n = b.at(2), m = b.at(7);
    auto t = block({n,n}, .2);
    for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < i; ++j)
        t.ptr()[i*n+j] = t.ptr()[j*n+i];
    result[2][{2,{2,0,0}}] = t; // self-inverse on the even axis
    auto u = block({n,m}, -.12);
    Tensor v({m,n});
    for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < m; ++j)
        v.ptr()[j*n+i] = u.ptr()[i*m+j];
    result[2][{7,{1,-1,0}}] = u;
    result[7][{2,{-1,1,0}}] = v;
    return result;
}

void compare(const Map& a, const Map& b) {
    // The generic solver may omit exactly zero blocks.
    for (const auto& [i,row] : a) for (const auto& [jr,x] : row) {
        auto r = b.find(i);
        const auto* y = r != b.end() && r->second.count(jr) ? &r->second.at(jr) : nullptr;
        if (y) check(y->data->size() == x.data->size());
        for (std::size_t t = 0; t < x.data->size(); ++t)
            check(std::abs(x.ptr()[t] - (y ? y->ptr()[t] : 0.)) < 2e-12);
    }
}

using Selection = gdla::contractions::EXXSelection;
using Screened = gdla::contractions::ScreenedEXXPlan;
using Indexed = gdla::contractions::IndexedEXXPlan;

// The oracle uses full AO and auxiliary dimensions and the old dense solver.
Map expand(const Indexed::Blocks& blocks, bool coeff) {
    Map out;
    for (const auto& [k,b] : blocks) {
        using namespace gdla::contractions::periodic_detail;
        auto dims = shape(coeff ? C : W,k,ao,aux);
        Tensor t(dims);
        std::fill_n(t.ptr(),count(dims),0.);
        std::size_t z = 0;
        for (int i : b.axes[0]) for (int j : b.axes[1]) {
            if (coeff) for (int l : b.axes[2])
                t.ptr()[(i*dims[1]+j)*dims[2]+l] = b.values.ptr()[z++];
            else t.ptr()[i*dims[1]+j] = b.values.ptr()[z++];
        }
        out[k[0]][{k[1],cell(k)}] = std::move(t);
    }
    return out;
}

void indexed(gdla::Grid grid) {
    Indexed::Blocks c,v;
    c[{2,2,0,0,0}] = {{{0,2},{0,1},{1}},block({2,2,1},.4)};
    c[{2,7,1,1,0}] = {{{0},{1},{0}},block({1,1,1},.6)}; // disjoint from V
    c[{7,2,0,0,0}] = {{{0,1},{0},{0,1}},block({2,1,2},.25)};
    auto g = block({2,2},.13);
    g.ptr()[2] = g.ptr()[1];
    v[{2,2,2,0,0}] = {{{1,2},{1,2}},g};
    v[{2,7,1,-1,0}] = {{{1,2},{1}},block({2,1},.27)};
    v[{7,2,-1,1,0}] = {{{1},{1,2}},block({1,2},.27)};
    auto d = symmetric(ao);
    Indexed plan(grid,ao,aux,period,c,v,{512});
    Plan dense(grid,ao,aux,period,expand(c,true),expand(v,false),{4096,true});
    auto check_exact = [&](const Map& density) {
        auto expected = dense.apply(density);
        auto actual = plan.apply(density);
        compare(actual,expected);
        compare(expected,actual);
        check(plan.stats().max_omitted_bound == 0);
        check(plan.stats().candidates == plan.stats().products);
        return expected;
    };
    auto expected = check_exact(d);
    Screened grouped(grid,ao,aux,period,c,v);
    auto test_grouped = [&](const Map& density, const Map& ref) {
        auto result=grouped.apply(density);
        compare(result,ref);
        compare(ref,result);
        const auto full=grouped.stats();
        check(full.pairs==full.pairs_kept && full.pairs_tested==0);
        auto orbital=grouped.apply(density,{0,.015});
        const auto one=grouped.stats();
        auto both=grouped.apply(density,{.015,.015});
        compare(orbital,both);
        compare(both,orbital);
        check(grouped.stats().pairs_kept==one.pairs_kept);
        check(grouped.stats().flops()==one.flops());
    };
    test_grouped(d,expected);
    expect<std::invalid_argument>([&]{ Screened bad(grid,ao,aux,period,c,v,0,{2,2}); });
    expect<std::invalid_argument>([&]{ grouped.apply(d,{0,0,static_cast<Selection>(-1)}); });
    auto axes=grouped.apply(d,{.015,.015,Selection::RowsAndColumns});
    auto fine=grouped.apply(d,{0,.015,Selection::RowsAndColumns});
    compare(axes,fine);
    compare(fine,axes);
    Map sum;
    for (int rank=0; rank<3; ++rank) {
        Screened shard(grid,ao,aux,period,c,v,0,{rank,3});
        auto part=shard.apply(d,{.015,.015,Selection::RowsAndColumns});
        for (const auto& [i,row] : part) for (const auto& [jk,b] : row) {
            auto& a=sum[i][jk];
            if (a.empty()) {
                a=Tensor(b.shape);
                std::fill_n(a.ptr(),a.data->size(),0.);
            }
            for (std::size_t q=0; q<b.data->size(); ++q) a.ptr()[q]+=b.ptr()[q];
        }
    }
    compare(sum,axes);
    compare(axes,sum);
    check(plan.stats().products > 0 && plan.stats().tiles_built > 0);
    check(plan.stats().cv_bytes < dense.stats().cv_bytes);
    const double budget = 10;
    auto dropped = plan.apply(d,budget);
    auto stats = plan.stats();
    check(stats.tiles_built == 0 && stats.products == 0 && stats.max_omitted_bound > 0);
    check(stats.max_omitted_bound <= budget);
    for (const auto& [i,row] : expected) for (const auto& [jr,t] : row)
        for (std::size_t u = 0; u < t.data->size(); ++u)
            check(std::abs(t.ptr()[u]) <= stats.max_omitted_bound+1e-13);
    compare(dropped,{});
    auto changed = symmetric(ao);
    changed[2].erase({2,{2,0,0}});
    test_grouped(changed,check_exact(changed));
    check(grouped.apply({}).empty() && grouped.stats().flops()==0);
    test_grouped(d,expected);
    expect<std::invalid_argument>([&]{ grouped.apply(d,{-1,0}); });
    expect<std::invalid_argument>([&]{ grouped.apply(d,{0,std::numeric_limits<double>::quiet_NaN()}); });
    expect<std::invalid_argument>([&]{ grouped.apply(d,{0,std::numeric_limits<double>::infinity()}); });
    check(plan.apply({}).empty() && plan.stats().candidates == 0);
    check_exact(d);
    expect<std::length_error>([&]{ Indexed bad(grid,ao,aux,period,c,v,{1}); });
    expect<std::invalid_argument>([&]{ plan.apply(d,-1); });
    auto invalid = c;
    invalid.begin()->second.axes[0] = {0,0};
    expect<std::invalid_argument>([&]{ Indexed bad(grid,ao,aux,period,invalid,v,{512}); });
    invalid = c;
    invalid[{2,2,4,0,0}] = c.at({2,2,0,0,0});
    expect<std::invalid_argument>([&]{ Indexed bad(grid,ao,aux,period,invalid,v,{512}); });
    auto asym = symmetric(ao);
    asym[7].clear();
    expect<std::invalid_argument>([&]{ grouped.apply(asym); });
    expect<std::invalid_argument>([&]{ plan.apply(asym); });
    v.erase({7,2,-1,1,0});
    expect<std::invalid_argument>([&]{ Indexed bad(grid,ao,aux,period,c,v,{512}); });
}

// Analytic reference. With V=1, D=I, diagonal C=(1,.01), the four
// attachments each contribute diag(1,.0001). Only FE and HC are screened.
void test_thresholds(gdla::Grid grid) {
    Screened::Blocks c,v;
    Tensor a({1,2,2}), b({1,1}), rho({2,2});
    std::fill_n(a.ptr(),4,0.);
    std::fill_n(rho.ptr(),4,0.);
    a.ptr()[0]=b.ptr()[0]=rho.ptr()[0]=rho.ptr()[3]=1.;
    a.ptr()[3]=.01;
    c[{3,3,0,0,0}]={{{0},{0,1},{0,1}},a};
    v[{3,3,0,0,0}]={{{0},{0}},b};
    Map d;
    d[3][{3,{0,0,0}}]=rho;
    Screened grouped(grid,{{3,2}},{{3,1}},{1,1,1},c,v);
    a.ptr()[0]=b.ptr()[0]=7.; // check snapshot ownership
    auto check_diag=[&](double block,double pair,double first,double last) {
        auto out=grouped.apply(d,{block,pair});
        const auto val=out.at(3).at({3,{0,0,0}}).ptr();
        check(std::abs(val[0]-first)<1e-12 && std::abs(val[3]-last)<1e-12);
        check(val[1]==0 && val[2]==0);
        return grouped.stats();
    };
    auto all=check_diag(0,0,4,.0004);
    auto coarse=check_diag(.1,0,4,.0004);
    auto fine=check_diag(0,.1,4,.0002);
    auto both=check_diag(.1,.1,4,.0002);
    check(all.pairs==4 && coarse.pairs_tested==0 && coarse.pairs_kept==4);
    check(fine.pairs_kept==1 && both.pairs_kept==1 && both.cv_flops==2);
    auto split=check_diag(.001,.001,4,.0003);
    check(split.fe_pairs==1 && split.hc_pairs==2 && split.pairs_kept==2);
    auto closed=grouped.apply(d,{.001,.001,Selection::RowsAndColumns});
    check(grouped.stats().fe_pairs==1 && grouped.stats().hc_pairs==4);
    check(grouped.stats().pairs_kept==4 && grouped.stats().cv_windows==1);
    check(std::abs(closed.at(3).at({3,{0,0,0}}).ptr()[3]-.0003)<1.e-12);
    auto skip=check_diag(1.,.1,2,.0002);
    check(skip.blocks_skipped==1 && skip.pairs_tested==0 && skip.tiles_built==0);
    check_diag(0,1.,2,.0002);
    // Both off-diagonal entries are below the threshold but nonzero.
    a.ptr()[0]=b.ptr()[0]=1.;
    a.ptr()[1]=a.ptr()[2]=.00001;
    a.ptr()[3]=1.;
    Screened holes(grid,{{3,2}},{{3,1}},{1,1,1},c,v);
    auto exact=holes.apply(d);
    auto rectangle=holes.apply(d,{.001,.001,Selection::RowsAndColumns});
    compare(rectangle,exact);
    compare(exact,rectangle);
    auto pairs=holes.apply(d,{.001,.001});
    check(holes.stats().pairs_kept==2);
    check(std::abs(pairs.at(3).at({3,{0,0,0}}).ptr()[1]-exact.at(3).at({3,{0,0,0}}).ptr()[1])>1.e-6);
    rho.ptr()[0]=rho.ptr()[3]=.01;
    check(check_diag(.1,.1,.02,.000002).blocks_skipped==1);
    check_diag(0,0,.04,.000004);
}

// A uniform window, one singleton tail and shared K destinations.
// With one AO and C=V=D=1 each attachment sums over two cell labels.
void test_cv_window(gdla::Grid grid) {
    constexpr int cells=33;
    Screened::Blocks c,v;
    Map d;
    Tensor a({1,1,1}), b({1,1});
    a.ptr()[0]=b.ptr()[0]=1.;
    for (int t=0; t<cells; ++t) {
        c[{0,0,t,0,0}]={{{0},{0},{0}},a};
        v[{0,0,t,0,0}]={{{0},{0}},b};
        d[0][{0,{t,0,0}}]=b;
    }
    Screened grouped(grid,{{0,1}},{{0,1}},{cells,1,1},c,v);
    for (auto mode : {Selection::OrbitalPairs, Selection::RowsAndColumns}) {
        auto out=grouped.apply(d,{.5,.5,mode});
        auto counts=grouped.stats();
        check(out.at(0).size()==cells && counts.tiles_built==cells*cells);
        check(counts.batched_tiles==32*cells && counts.cv_windows==2*cells);
        for (const auto& [jr,val] : out.at(0))
            check(std::abs(val.ptr()[0]-4.*cells*cells)<1.e-10);
    }
}

void run(gdla::Grid grid) {
    test_thresholds(grid);
    test_cv_window(grid);
    indexed(grid);
    Map c;
    c[2][{2,{0,0,0}}] = block({3,2,2}, .31);
    c[2][{7,{1,1,0}}] = block({3,2,1}, .17);
    c[2][{7,{-3,1,0}}] = block({3,2,1}, -.08); // additive alias
    c[7][{2,{0,-1,0}}] = block({2,1,2}, -.29);
    auto v = symmetric(aux), d = symmetric(ao);
    Oracle cpu(ao,aux);
    cpu.set_parallel(MPI_COMM_SELF, positions, lattice, period);
    cpu.set_Cs(c);
    cpu.set_Vs(v);
    auto verify = [&](Plan& plan, const Map& density) {
        cpu.set_Ds(density);
        cpu.cal_Hs();
        auto y = plan.apply(density);
        check(!y.empty());
        compare(y,cpu.Hs);
        compare(cpu.Hs,y);
    };

    constexpr std::size_t slot = 2*3*2*2*sizeof(double);
    expect<std::length_error>([&]{ Plan p(grid,ao,aux,period,c,v,{slot-1}); });
    expect<std::invalid_argument>([&]{ Plan p(grid,ao,aux,{},c,v,{slot}); });
    auto broken = symmetric(aux);
    broken.erase(7);
    expect<std::invalid_argument>([&]{ Plan p(grid,ao,aux,period,c,broken,{slot,true}); });
    Plan exact(grid,ao,aux,period,c,v,{slot});
    verify(exact,d);
    check(exact.stats().retained == 0 && exact.stats().cv_bytes == slot);
    const auto all = exact.stats().products;

    // Symmetry leaves one 192-byte and two 96-byte tiles. With 288
    // bytes we can pin one small tile and stream through the large slot.
    constexpr auto budget = slot + slot/2;
    Plan partial(grid,ao,aux,period,c,v,{budget,true});
    verify(partial,d);
    check(partial.stats().retained > 0 && partial.stats().retained < partial.stats().tiles);
    check(partial.stats().products < all && partial.stats().cv_bytes == budget);
    Plan full(grid,ao,aux,period,c,v,{8192,true});
    verify(full,d);
    check(full.stats().tiles == full.stats().retained && full.stats().setup_flops > 0);
    check(full.stats().tiles == 3 && full.stats().cv_bytes == 2*slot);
    auto sparse = symmetric(ao);
    sparse[2].erase({2,{2,0,0}});
    verify(full,sparse);
    check(full.apply({}).empty() && full.stats().products == 0);
    auto asym = symmetric(ao);
    asym.at(2).at({7,{1,-1,0}}).ptr()[0] += .1;
    expect<std::invalid_argument>([&]{ full.apply(asym); });
    verify(exact,asym);
    auto bad = symmetric(ao);
    bad[2][{7,{1,-1,0}}] = block({1,1}, .1);
    expect<std::invalid_argument>([&]{ full.apply(bad); });
    verify(full,d);
}
} // namespace

int main(int argc, char** argv) {
    int level = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &level);
    try {
        const bool gpu = argc > 1 && std::string_view(argv[1]) == "--gpu";
        auto context = gdla::init(MPI_COMM_WORLD, gpu ? gdla::Backend::GPU : gdla::Backend::CPU,
                                  1, 1, 'R', gdla::Communication::MPI);
        run(context.grid());
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
