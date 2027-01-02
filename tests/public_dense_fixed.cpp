// Public Gamma dense/fixed dispatch, including missing pairs and zero-output delivery.
#include <gdla/contractions.hpp>
#include <gdla/gdla_config.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace gdla::contractions;
using Positions = std::map<int,GW::Position>;
const std::array<GW::Position,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
const std::array<std::string,3> fields{"c","w","g"};

void compare_output(const Basis& ao, const Native& actual, const Native& baseline,
                    int rank, int ranks, bool zero = false) {
    int dimensions[2]{};
    MPI_Dims_create(ranks,2,dimensions);
    size_t expected = 0, count = 0;
    for (const auto& row : actual) count += row.second.size();
    for (const auto& row : baseline) {
        const auto i = std::distance(ao.begin(),ao.find(row.first));
        for (const auto& [key,t] : row.second) {
            const auto j = std::distance(ao.begin(),ao.find(key.first));
            if ((i%dimensions[0])*dimensions[1]+j%dimensions[1] != rank) continue;
            const auto words = t.shape.get_shape_all();
            if (std::all_of(t.ptr(),t.ptr()+words,[](double v){return v==0;})) continue;
            ++expected;
            const auto& value = actual.at(row.first).at(key);
            if (value.shape.size()!=2 || t.shape[0]!=value.shape[0] || t.shape[1]!=value.shape[1])
                throw std::runtime_error("Wrong output shape");
            for (size_t k=0; k<words; ++k) {
                const double ref=t.ptr()[k], v=value.ptr()[k];
                if (!std::isfinite(v) || std::abs(ref-v) > 1e-11 + 1e-10*std::abs(ref))
                    throw std::runtime_error("Public dense Sigma differs from CPU atom pairs");
            }
        }
    }
    if (count != expected || (zero && count)) throw std::runtime_error("Wrong output keys");
}

Native scaled(const Native& source, double factor) {
    Native result;
    for (const auto& row : source) {
        for (const auto& [key, tensor] : row.second) {
            auto copy = tensor.copy();
            *copy.data *= factor;
            result[row.first][key] = std::move(copy);
        }
    }
    return result;
}

void check_lifecycle(GW& actual, GW& baseline, const Basis& ao, const Positions& positions,
                     const Native& c, const Native& w, const Native& g, int rank, int ranks) {
    const Native empty;
    auto calculate = [&](const char* step, const char* suffix) {
        if (!rank) std::fprintf(stderr, "PUBLIC_FIXED_LIFECYCLE_CASE %s\n", step);
        const std::array<std::string,3> keys{suffix, fields[1], fields[2]};
        baseline.cal_Sigmas(keys);
        actual.cal_Sigmas(keys);
        compare_output(ao, actual.Sigmas, baseline.Sigmas, rank, ranks);
        if (!rank) std::fprintf(stderr, "PUBLIC_FIXED_LIFECYCLE_OK %s\n", step);
    };
    auto set_c = [&](const char* suffix, double factor) {
        const auto next = scaled(c, factor);
        baseline.set_Cs(next, 0, suffix);
        actual.set_Cs(rank == 0 ? next : empty, 0, suffix);
    };
    auto require_missing_c = [&](const char* suffix) {
        try {
            actual.cal_Sigmas({suffix, fields[1], fields[2]});
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Freed or reset C remained available");
    };

    calculate("first", "c");
    const auto next_g = scaled(g, -2.0);
    baseline.set_Gs(next_g, 0, fields[2]);
    actual.set_Gs(rank == 0 ? next_g : empty, 0, fields[2]);
    calculate("changed_g", "c");
    const auto next_w = scaled(w, 0.5);
    baseline.set_Ws(next_w, 0, fields[1]);
    actual.set_Ws(rank == 0 ? next_w : empty, 0, fields[1]);
    calculate("changed_w", "c");

    set_c("other", 2.0);
    calculate("secondary", "other");
    calculate("switch_back", "c");
    set_c("c", 3.0);
    calculate("replaced", "c");
    actual.free_Cs("c");
    baseline.free_Cs("c");
    require_missing_c("c");
    calculate("surviving_suffix", "other");
    set_c("c", 4.0);
    calculate("republished", "c");

    actual.set_parallel(MPI_COMM_WORLD, positions, lattice, {1,1,1});
    baseline.set_parallel(MPI_COMM_SELF, positions, lattice, {1,1,1});
    baseline.set_Ws(w, 0, fields[1]); baseline.set_Gs(g, 0, fields[2]);
    actual.set_Ws(rank == 0 ? w : empty, 0, fields[1]);
    actual.set_Gs(rank == 0 ? g : empty, 0, fields[2]);
    require_missing_c("other");
    set_c("other", 5.0);
    calculate("reset", "other");
}

enum class DistributedPair { None, Explicit, Automatic, Disabled };

void check_case(const std::string& name, bool gpu, int rank, int ranks,
                DistributedPair pair_mode = DistributedPair::None) {
    const bool mpi_pair = pair_mode != DistributedPair::None;
    const bool automatic_pair = pair_mode == DistributedPair::Automatic || pair_mode == DistributedPair::Disabled;
    const bool mixed = name == "mixed";
    const bool zero = name == "zero_result";
    const bool sparse = name == "sparse";
    const bool screened_symmetric = name == "screened_symmetric";
    const bool symmetric = name == "symmetric" || screened_symmetric;
    Basis ao{{2,13},{7,mixed ? 4u : 13u},{11,13}};
    Basis aux{{2,61},{7,mixed ? 3u : 61u},{11,61}};
    if (automatic_pair) {
        ao.emplace(16, 13);
        aux.emplace(16, 61);
        if (ranks == 8) {
            for (int atom : {18, 23, 31, 42}) {
                ao.emplace(atom, 13);
                aux.emplace(atom, 61);
            }
        }
    }
    Native c, w, g;
    Positions positions;
    auto tile = [&](RI::Shape_Vector shape, int seed) {
        RI::Tensor<double> result(shape);
        for (size_t k=0; k<shape.get_shape_all(); ++k)
            result.ptr()[k] = zero ? 0.0 : (int((k * 17 + seed) % 53) - 26) * 0.001;
        return result;
    };
    for (auto [a,m] : ao) {
        positions[a] = {0.01*a,0,0};
        for (auto [b,n] : ao) {
            const std::pair<int,Cell> key{b,Cell{}};
            auto cc = tile({aux.at(a),m,n}, 2*a+b);
            auto ww = tile({aux.at(a),aux.at(b)}, 3*a+b);
            auto gg = tile({m,n}, a+4*b);
            if (symmetric) {
                const auto fill_symmetric = [a, b](auto& matrix, int basis) {
                    for (int i = 0; i < basis; ++i)
                        for (int j = 0; j < basis; ++j)
                            matrix.ptr()[i * basis + j] =
                                0.004 / (1 + std::abs((a - b) * basis + i - j));
                };
                fill_symmetric(ww, aux.at(a));
                fill_symmetric(gg, m);
            }
            if (zero) {
                // Every key survives screening. Both coefficient orbitals are 1,
                // but G acts only on orbital 0, giving an exactly zero Sigma.
                cc.ptr()[n+1] = 1;
                ww.ptr()[0] = 1;
                gg.ptr()[0] = 1;
            }
            const bool screened_row = a == 7 || (ranks == 8 && a == 18);
            if (!(sparse || screened_symmetric) || !screened_row || (!automatic_pair && b != 2))
                c[a][key] = std::move(cc);
            w[a][key] = std::move(ww);
            g[a][key] = std::move(gg);
        }
    }
    GW baseline, actual;
    baseline.use_atom_pairs(ao,aux);
    baseline.set_parallel(MPI_COMM_SELF,positions,lattice,{1,1,1});
    // The atom-pair setter may alias its input; both signed references must
    // keep the original C when the caller mutates the dense solver's input below.
    baseline.set_Cs(scaled(c, 1.0),0,fields[0]);
    baseline.set_Ws(w,0,fields[1]); baseline.set_Gs(g,0,fields[2]);

    if (mpi_pair) actual.use_atom_pairs(ao,aux);
    else actual.use_dense_blocks(ao,aux,64);
    actual.use_gpu(gpu);
    actual.set_parallel(MPI_COMM_WORLD,positions,lattice,{1,1,1});
    if (actual.uses_dense_blocks() == mpi_pair) throw std::runtime_error("Wrong public GW layout");
    const Native empty;
    actual.set_Cs(rank==0 ? c : empty,0,fields[0]);
    actual.set_Ws(rank==0 ? w : empty,0,fields[1]);
    actual.set_Gs(rank==0 ? g : empty,0,fields[2]);
    if (name == "lifecycle") {
        check_lifecycle(actual, baseline, ao, positions, c, w, g, rank, ranks);
        return;
    }
    baseline.cal_Sigmas(fields);
    // The dense setter takes a snapshot. Caller-side mutations after the
    // reference run must not affect the stored coefficients.
    if (!mpi_pair) c.begin()->second.begin()->second.ptr()[0] += 1;
    if (!rank) std::fprintf(stderr,"PUBLIC_FIXED_CASE %s\n",name.c_str());
#if GDLA_HAS_ATOM_PAIR_KERNELS
    const bool expected = gpu && (!mixed || mpi_pair) && pair_mode != DistributedPair::Disabled &&
        (mpi_pair ? !(automatic_pair && sparse) : (ranks == 1 && !sparse));
#else
    const bool expected = false;
#endif
    if (!mpi_pair || !expected) {
        actual.cal_Sigmas(fields);
        compare_output(ao, actual.Sigmas, baseline.Sigmas, rank, ranks, zero);
    }
    // The second signed Green's function has independent orbital and atom dependence.
    Native other;
    for (const auto& [a, row] : g) for (const auto& [key, tensor] : row) {
        auto next = tensor.copy();
        for (size_t k = 0; k < next.shape.get_shape_all(); ++k)
            next.ptr()[k] = zero ? -tensor.ptr()[k]
                : symmetric ? -0.5 * tensor.ptr()[k]
                : 0.002 * (int((k * 7 + 3*a + key.first) % 29) - 14);
        other[a][key] = std::move(next);
    }
    actual.set_Gs(rank == 0 ? other : empty, 0, "other");
    baseline.set_Gs(other, 0, "other");
    const auto sentinel = actual.Sigmas;
    std::array<Native,2> paired{sentinel, sentinel};
    const bool ran = actual.try_cal_Sigmas_pair(fields[0], fields[1], {fields[2],"other"}, paired);
    if (ran != expected) throw std::runtime_error("Wrong signed-pair dispatch for " + name);
    compare_output(ao, paired[0], baseline.Sigmas, rank, ranks, zero);
    if (ran) baseline.cal_Sigmas({fields[0],fields[1],"other"});
    compare_output(ao, paired[1], baseline.Sigmas, rank, ranks, zero);
    if (!ran && automatic_pair) {
        actual.cal_Sigmas({fields[0],fields[1],"other"});
        baseline.cal_Sigmas({fields[0],fields[1],"other"});
        compare_output(ao, actual.Sigmas, baseline.Sigmas, rank, ranks, zero);
    }
    if (ran && name == "full") {
        // Compare warm reuse and replacement of the same coefficient suffix.
        auto compare_pair = [&] {
            if (!actual.try_cal_Sigmas_pair(fields[0],fields[1],{fields[2],"other"},paired))
                throw std::runtime_error("Missing signed pair");
            baseline.cal_Sigmas(fields);
            compare_output(ao,paired[0],baseline.Sigmas,rank,ranks);
            baseline.cal_Sigmas({fields[0],fields[1],"other"});
            compare_output(ao,paired[1],baseline.Sigmas,rank,ranks);
        };
        compare_pair();
        if (mpi_pair) {
            c.begin()->second.begin()->second.ptr()[0] += 1;
            baseline.set_Cs(scaled(c,1.0),0,fields[0]);
            compare_pair();
        }
        auto replacement = scaled(c,0.75);
        actual.set_Cs(rank == 0 ? replacement : empty,0,fields[0]);
        baseline.set_Cs(replacement,0,fields[0]);
        compare_pair();
    }
    if (ran && name == "full") {
        other.begin()->second.erase(other.begin()->second.begin());
        actual.set_Gs(rank == 0 ? other : empty, 0, "other");
        const bool ran_sparse = actual.try_cal_Sigmas_pair(fields[0], fields[1], {fields[2],"other"}, paired);
        if (ran_sparse != mpi_pair) throw std::runtime_error("Wrong paired dispatch for incomplete second G");
        if (ran_sparse) {
            baseline.set_Gs(other, 0, "other");
            baseline.cal_Sigmas({fields[0],fields[1],"other"});
        }
        compare_output(ao, paired[1], baseline.Sigmas, rank, ranks);
    }
    if (!rank) std::fprintf(stderr,"PUBLIC_FIXED_OK %s\n",name.c_str());
}
} // namespace

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        bool gpu = false, lifecycle = false, no_transport = false;
        auto pair_mode = DistributedPair::None;
        gdla::Options opts;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string flag = argv[arg];
            if (flag == "--gpu") gpu = true;
            else if (flag == "--cache-lifecycle") lifecycle = true;
            else if (flag == "--dense-pair-gemm") {
                opts.gamma_gw.h11_dense = true;
                opts.gamma_gw.term22_dense = true;
                opts.gamma_gw.term22_j_panel = 2;
            }
            else if (flag == "--weight-algo0") opts.gamma_gw.experiment_weight_algo0 = true;
            else if (flag == "--mpi-dense-pair") {
                pair_mode = DistributedPair::Explicit;
                opts.gamma_gw.mpi_dense_pair = gdla::GammaDensePairMode::On;
            }
            else if (flag == "--mpi-dense-auto") {
                pair_mode = DistributedPair::Automatic;
                opts.gamma_gw.mpi_dense_pair = gdla::GammaDensePairMode::Auto;
            }
            else if (flag == "--mpi-dense-disabled") {
                pair_mode = DistributedPair::Disabled;
                opts.gamma_gw.mpi_dense_pair = gdla::GammaDensePairMode::Off;
            }
            else if (flag == "--expect-no-device-transport") no_transport = true;
            else throw std::invalid_argument("Unknown test argument " + flag);
        }
        gdla::ScopedDefaultOptions guard(opts);
        if (no_transport) {
            int rejected = 0;
            try {
                check_case("full", gpu, rank, ranks);
            } catch (const std::runtime_error& e) {
                rejected = std::string_view(e.what()).find("require RCCL or NCCL") != std::string_view::npos;
                if (!rejected) throw;
            }
            MPI_Allreduce(MPI_IN_PLACE,&rejected,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
            if (!rejected) throw std::runtime_error("Distributed GPU contraction did not reject missing device transport");
            if (!rank) std::fprintf(stderr,"GAMMA_DEVICE_TRANSPORT_REQUIRED_OK\n");
        }
        else if (lifecycle) check_case("lifecycle", gpu, rank, ranks);
        else if (pair_mode == DistributedPair::Disabled) {
            check_case("full",gpu,rank,ranks,pair_mode);
            check_case("mixed",gpu,rank,ranks,pair_mode);
        }
        else {
            for (auto name : {"full","sparse","mixed","zero_result"})
                check_case(name,gpu,rank,ranks,pair_mode);
            if (pair_mode == DistributedPair::Automatic) {
                check_case("symmetric",gpu,rank,ranks,pair_mode);
                check_case("screened_symmetric",gpu,rank,ranks,pair_mode);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr,"rank %d: %s\n",rank,e.what());
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    return MPI_Finalize();
}
