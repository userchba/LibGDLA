#include <gdla/pgemm.hpp>
#include "backend_args.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using gdla::Axis;
using gdla::Format;
using gdla::Grid;
using gdla::Matrix;
using gdla::Structure;
using gdla::Uplo;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> struct Real { using type = T; };
template<class R> struct Real<std::complex<R>> { using type = R; };

template<class T> T number(double re, double im = 0) {
    if constexpr (std::is_arithmetic_v<T>) return static_cast<T>(re);
    else return T(static_cast<typename Real<T>::type>(re), static_cast<typename Real<T>::type>(im));
}

template<class T> T conjugate(T x) {
    if constexpr (std::is_arithmetic_v<T>) return x;
    else return std::conj(x);
}

// Small binary fractions keep the float oracle accurate and give asymmetric
// complex data even for transpose tests on square operands.
template<class T> T sample(int seed, int i, int j) {
    return number<T>(((7*i + 11*j + 3*i*j + 5*seed) % 19 - 9) / 8.0,
                     ((13*i + 5*j + i*j + 7*seed) % 17 - 8) / 8.0);
}

constexpr auto all_tiles = [](int, int) { return true; };

template<class T, class Value, class Pattern>
void fill(Matrix<T>& a, Value value, Pattern present) {
    for (int row = 0; row < a.rows().blocks(); ++row) {
        for (int col = 0; col < a.cols().blocks(); ++col) {
            if (a.owner(row,col) != a.grid().rank() || !a.stored_side(row,col) || !present(row,col)) continue;
            auto tile = gdla::make_tile<T>(a.physical_rows(row), a.physical_cols(col));
            std::fill_n(tile.ptr(), tile.data->size(), number<T>(777,-666));
            for (int i = 0; i < a.rows().width(row); ++i)
                for (int j = 0; j < a.cols().width(col); ++j)
                    tile(i,j) = value(a.rows().offset(row)+i, a.cols().offset(col)+j);
            a.set_tile_by_id(a.rows().id(row), a.cols().id(col), tile);
        }
    }
}

// Compare every stored logical entry with a scalar oracle. Count owners
// independently on MPI to catch duplicate or missing sparse output tiles.
template<class T, class Value, class Pattern>
void verify(const Matrix<T>& a, Value expected, Pattern present, const std::string& name) {
    const int ncols = a.cols().blocks();
    std::vector<int> owners(a.rows().blocks() * ncols, 0);
    for (int row = 0; row < a.rows().blocks(); ++row) {
        for (int col = 0; col < ncols; ++col) {
            const int rank = a.grid().rank_at(row % a.grid().nrows(), col % a.grid().ncols());
            require(a.owner(row,col) == rank, name + " owner mapping");
            if (!a.has_local(row,col)) continue;
            owners[row*ncols + col] = 1;
            auto tile = a.local_tile(row,col);
            const int pr = a.partition() == gdla::Partition::AtomPair ? a.rows().width(row) : a.rows().fixed_size();
            const int pc = a.partition() == gdla::Partition::AtomPair ? a.cols().width(col) : a.cols().fixed_size();
            require(tile.shape.size() == 2 && tile.shape[0] == std::size_t(pr) &&
                    tile.shape[1] == std::size_t(pc) && tile.data->size() == std::size_t(pr)*pc,
                    name + " physical allocation");
            for (int i = 0; i < pr; ++i) {
                for (int j = 0; j < pc; ++j) {
                    if (i >= a.rows().width(row) || j >= a.cols().width(col)) {
                        require(tile(i,j) == T{}, name + " nonzero padding");
                        continue;
                    }
                    const int gi = a.rows().offset(row)+i, gj = a.cols().offset(col)+j;
                    const T ref = expected(gi,gj);
                    const auto tol = 128 * std::numeric_limits<typename Real<T>::type>::epsilon();
                    if (!(std::abs(tile(i,j)-ref) <= tol * (1 + std::abs(ref)))) {
                        std::cerr << name << " entry (" << gi << "," << gj << ") got " << tile(i,j)
                                  << ", expected " << ref << '\n';
                        throw std::runtime_error(name + " numerical mismatch");
                    }
                }
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()), MPI_INT, MPI_SUM, a.grid().comm());
    for (int row = 0; row < a.rows().blocks(); ++row)
        for (int col = 0; col < ncols; ++col)
            require(owners[row*ncols + col] == (present(row,col) ? 1 : 0), name + " stored tile pattern");
}

template<class T, class Value>
T read_op(char op, Value value, int i, int j) {
    if (op == 'N') return value(i,j);
    return op == 'C' ? conjugate(T(value(j,i))) : T(value(j,i));
}

template<class T, class Left, class Right>
T dot(char oa, char ob, int i, int j, int k, Left left, Right right) {
    T sum{};
    for (int p = 0; p < k; ++p) sum += read_op<T>(oa,left,i,p) * read_op<T>(ob,right,p,j);
    return sum;
}

template<class T> void formats(const Grid& grid) {
    const auto rows = Axis::fixed(5,4,{11,42});
    const auto shared = Axis::fixed(7,4,{20,24});
    const auto cols = Axis::fixed(6,4,{81,14});
    const auto left = [](int i,int j){ return sample<T>(1,i,j); };
    const auto right = [](int i,int j){ return sample<T>(3,i,j); };
    const auto old = [](int i,int j){ return sample<T>(7,i,j); };
    const T alpha = number<T>(1.25,-0.25), beta = number<T>(-0.5,0.125);
    const Format kinds[] = {Format::Dense,Format::Tiled,Format::AtomPair};
    // Every operand pair also runs with the other fixed output format, which
    // takes the tiled path for Dense C and Dense operands.
    for (auto fa : kinds) for (auto fb : kinds) for (bool inferred : {true,false}) {
        const auto product = fa == Format::Dense && fb == Format::Dense ? Format::Dense : Format::Tiled;
        const auto fc = inferred ? product : (product == Format::Dense ? Format::Tiled : Format::Dense);
        for (char oa : {'N','T','C'}) for (char ob : {'N','T','C'}) {
            Matrix<T> a(grid,fa,oa=='N' ? rows : shared,oa=='N' ? shared : rows);
            Matrix<T> b(grid,fb,ob=='N' ? shared : cols,ob=='N' ? cols : shared);
            Matrix<T> c(grid,fc,rows,cols);
            fill(a,left,all_tiles);
            fill(b,right,all_tiles);
            fill(c,old,all_tiles);
            const std::string name = "formats " + std::to_string(static_cast<int>(fa)) +
                                     "/" + std::to_string(static_cast<int>(fb)) + "->" +
                                     std::to_string(static_cast<int>(fc)) + " " + oa + ob;
            if (oa=='N' && ob=='N') {
                verify(a,left,all_tiles,name + " A");
                verify(b,right,all_tiles,name + " B");
            }
            gdla::pgemm(oa,ob,alpha,a,b,beta,c);
            verify(c,[&](int i,int j) { return alpha*dot<T>(oa,ob,i,j,7,left,right) + beta*old(i,j); },
                   all_tiles,name);
            if (oa=='N' && ob=='N' && inferred) {
                auto fresh = gdla::multiply(oa,ob,alpha,a,b);
                require(fresh.format() == fc && fresh.rows() == rows && fresh.cols() == cols,
                        name + " inferred layout and IDs");
                verify(fresh,[&](int i,int j){return alpha*dot<T>(oa,ob,i,j,7,left,right);},
                       all_tiles,name + " fresh");
            }
        }
    }
}

void variable_axes(const Grid& grid) {
    auto shared = Axis::fixed(7,4,{36,29});
    auto cols = Axis::atom({4,7,3},{71,9,18});
    for (Format left_format : {Format::Dense,Format::AtomPair}) {
        auto rows = left_format==Format::Dense ? Axis::fixed(5,3) : Axis::atom({2,5,1},{12,53,10});
        Matrix<double> a(grid,left_format,rows,shared), b(grid,Format::AtomPair,shared,cols);
        const auto left = [](int i,int j){return sample<double>(4,i,j);};
        const auto right = [](int i,int j){return sample<double>(5,i,j);};
        fill(a,left,all_tiles);
        fill(b,right,all_tiles);
        auto c = gdla::multiply('N','N',1.0,a,b);
        require(c.format()==Format::AtomPair && c.rows()==rows && c.cols()==cols,"irregular result IDs and cuts");
        verify(c,[&](int i,int j){return dot<double>('N','N',i,j,7,left,right);},all_tiles,"variable tiles");
    }
}

void sparse_fill(const Grid& grid) {
    const auto ax = Axis::fixed(5,2);
    Matrix<double> a(grid,Format::Tiled,ax,ax), b(grid,Format::Tiled,ax,ax);
    auto a_has = [](int i,int j){return (i==0 && j<2) || (i==1 && j==2);};
    auto b_has = [](int i,int j){return (i<2 && j==1) || (i==2 && j==2);};
    auto c_has = [](int i,int j){return (i==0 && j==1) || (i==2 && j==0);};
    auto left = [&](int i,int j){return a_has(i/2,j/2) ? sample<double>(4,i,j) : 0.0;};
    auto right = [&](int i,int j){return b_has(i/2,j/2) ? sample<double>(5,i,j) : 0.0;};
    auto old = [&](int i,int j){return c_has(i/2,j/2) ? sample<double>(1,i,j) : 0.0;};
    fill(a,left,a_has);
    fill(b,right,b_has);
    for (double beta : {0.0, -0.75}) {
        Matrix<double> c(grid,Format::Tiled,ax,ax);
        fill(c,old,c_has);
        gdla::pgemm('N','N',2.0,a,b,beta,c);
        verify(c,[&](int i,int j){return 2.0*dot<double>('N','N',i,j,5,left,right) + beta*old(i,j);},
               [&](int i,int j){return (i==0 && j==1) || (i==1 && j==2) || (beta!=0 && c_has(i,j));},
               "sparse fill and beta");
    }
}

void structured(const Grid& grid) {
    using T = std::complex<double>;
    for (Format format : {Format::Tiled,Format::AtomPair}) {
        const auto axis = format==Format::Tiled ? Axis::fixed(5,2) : Axis::atom({2,3,1},{30,5,16});
        for (auto kind : {Structure::Hermitian,Structure::Triangular}) for (auto side : {Uplo::Upper,Uplo::Lower}) {
            Matrix<T> a(grid,format,axis,axis,kind,side), b(grid,format,axis,axis,kind,side);
            const auto selected = [&](int i,int j){return side==Uplo::Lower ? i>=j : i<=j;};
            const auto raw = [&](int seed,int i,int j){return selected(i,j) ? sample<T>(seed,i,j) : T(333,888);};
            const auto logical = [&](int seed,int i,int j) {
                if (kind==Structure::Hermitian && i==j) return T(sample<T>(seed,i,j).real());
                if (selected(i,j)) return sample<T>(seed,i,j);
                return kind==Structure::Hermitian ? std::conj(sample<T>(seed,j,i)) : T{};
            };
            fill(a,[&](int i,int j){return raw(1,i,j);},all_tiles);
            fill(b,[&](int i,int j){return raw(3,i,j);},all_tiles);
            auto left = [&](int i,int j){return logical(1,i,j);};
            auto right = [&](int i,int j){return logical(3,i,j);};
            verify(a,left,selected,"UPLO diagonal and padding");
            for (char oa : {'N','T','C'}) for (char ob : {'N','T','C'}) {
                auto c = gdla::multiply(oa,ob,T(1),a,b);
                const int blocks = axis.blocks();
                auto operand_has = [&](char op,int i,int j){
                    return kind==Structure::Hermitian || (op=='N' ? selected(i,j) : selected(j,i));
                };
                auto has = [&](int i,int j) {
                    for (int p=0;p<blocks;++p)
                        if (operand_has(oa,i,p) && operand_has(ob,p,j)) return true;
                    return false;
                };
                require(c.structure()==Structure::General,"general product structure");
                verify(c,[&](int i,int j){return dot<T>(oa,ob,i,j,axis.size(),left,right);},has,"UPLO product");
            }
        }
    }
}

void dense_pairs(const Grid& grid) {
    using gdla::Storage;
    using gdla::Partition;
    using T = std::complex<double>;
    const auto x = Axis::atom({2,1,3}, {-8,7,4});
    const auto y = Axis::atom({1,3,2}, {9,-4,5});
    const auto f = [](int i, int j){ return sample<T>(2,i,j); };
    const auto g = [](int i, int j){ return sample<T>(4,i,j); };
    for (auto right : {Storage::Dense, Storage::Tiled}) {
        Matrix<T> a(grid, Storage::Dense, Partition::AtomPair, x, y);
        Matrix<T> b(grid, right, Partition::AtomPair, x, y);
        require(!a.has_descriptor(), "irregular dense descriptor");
        bool rejected = false;
        try { (void)a.descriptor(); } catch (const std::logic_error&) { rejected = true; }
        require(rejected, "irregular descriptor access");
        fill(a,f,all_tiles); fill(b,g,all_tiles);
        auto c = gdla::multiply('C','N',T(1),a,b);
        require(c.storage() == right && c.partition() == Partition::AtomPair, "dense pair result layout");
        auto ref = [&](int i,int j){ return dot<T>('C','N',i,j,x.size(),f,g); };
        verify(c,ref,all_tiles,"irregular dense atom pairs");
        Matrix<T> out(grid, Storage::Dense, Partition::AtomPair, y, y);
        fill(out,g,all_tiles);
        gdla::pgemmt(Uplo::Upper,'C','N',T(1),a,b,T(2),out);
        verify(out,[&](int i,int j){ return i <= j ? ref(i,j) + T(2)*g(i,j) : g(i,j); },
               all_tiles,"dense atom-pair triangle");
    }
    auto regular = Axis::atom({3,3,2}, {-7,11,3});
    for (auto partition : {Partition::Fixed,Partition::AtomPair}) {
        Matrix<T> a(grid,Storage::Dense,partition,regular,regular);
        require(a.has_descriptor() && a.partition() == partition, "regular dense dispatch");
        fill(a,f,all_tiles);
        auto c = gdla::multiply('N','N',T(1),a,a);
        verify(c,[&](int i,int j){ return dot<T>('N','N',i,j,regular.size(),f,f); },
               all_tiles,"regular dense pair product");
    }
}

void caller_storage(const Grid& grid) {
    const auto axis = Axis::fixed(2, 2);
    const bool owner = grid.rank() == grid.rank_at(0, 0);
    for (auto format : {Format::Dense, Format::Tiled, Format::AtomPair}) {
        Matrix<double> a(grid.handle(), format, axis, axis), b(a), c(a);
        const bool gpu = ddla::ddlaGetBackend(grid.handle()) == ddla::DdlaBackend::GPU;
        require(a.on_device() == gpu && b.on_device() == gpu && c.on_device() == gpu, "matrix backend");
        auto data = [&](Matrix<double>& m) -> double* {
            if (format == Format::Dense)
                return m.dense_data();
            return owner ? m.allocate_tile(0, 0) : nullptr;
        };
        double *ap = data(a), *bp = data(b), *cp = data(c);
        double identity[] = {1, 0, 0, 1};
        if (owner) {
            for (auto ptr : {ap, bp, cp})
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(grid.handle(), ptr, identity, sizeof(identity)));
            ddla::scal(grid.handle(), 4, 2., ap, 1);
            ddla::scal(grid.handle(), 4, 3., bp, 1);
        }
        gdla::pgemm('N', 'N', 1., a, b, 2., c); // C = 8I
        gdla::pgemm('N', 'N', 1., c, b, 1., a); // A = 26I
        gdla::pgemm('N', 'N', 1., a, b, 0., a); // aliased input and output: A = 78I
        // Empty ranks can supply a different local object as their output.
        gdla::pgemm('N', 'N', 1., a, b, 0., owner ? c : a);
        if (owner)
            require(c.local_tile(0, 0)(0, 0) == 234., "rank-local alias");
        require(data(a) == ap && data(b) == bp && data(c) == cp, "caller buffer replaced");
        if (owner) {
            auto tile = a.local_tile(0, 0);
            require(tile(0, 0) == 78. && tile(1, 1) == 78. && tile(0, 1) == 0. && tile(1, 0) == 0.,
                    "chained backend GEMM");
        }
    }
}

void rejection(const Grid& grid) {
    const auto ax = Axis::fixed(5,4);
    auto old = [](int i,int j){return sample<double>(9,i,j);};
    for (int mismatch=0; mismatch<3; ++mismatch) {
        const auto inner = mismatch==2 ? Axis::fixed(3,4) : Axis::fixed(7,4);
        const auto other = mismatch==0 ? Axis::fixed(6,4) :
                           mismatch==1 ? Axis::fixed(7,3) : Axis::fixed(3,8);
        Matrix<double> a(grid,Format::Tiled,ax,inner), b(grid,Format::Tiled,other,ax);
        Matrix<double> c(grid,Format::Tiled,ax,ax);
        fill(c,old,all_tiles);
        bool rejected = false;
        try { gdla::pgemm('N','N',1.0,a,b,0.0,c); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"incompatible dimensions or block sizes accepted");
        verify(c,old,all_tiles,"rejection preserves C");
    }
}
} // namespace

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        require(provided >= MPI_THREAD_FUNNELED,"MPI_THREAD_FUNNELED required");
        const auto config = gdla::test::backend_args(argc, argv);
        int rows = size % 2 == 0 ? 2 : 1, cols = size/rows;
        ddla::DdlaHandle_t handle = nullptr;
        ddla::DDLA_CHECK(ddla::ddlaInit(handle, config.backend));
        if (config.communication)
            ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle, *config.communication));
        ddla::DDLA_CHECK(ddla::ddlaSet(handle,MPI_COMM_WORLD,rows,cols));
        {
            const Grid grid(handle);
            formats<float>(grid);
            formats<double>(grid);
            formats<std::complex<float>>(grid);
            formats<std::complex<double>>(grid);
            dense_pairs(grid);
            caller_storage(grid);
            variable_axes(grid);
            sparse_fill(grid);
            structured(grid);
            rejection(grid);
        }
        ddla::DDLA_CHECK(ddla::ddlaDestroy(handle));
        if (rank==0) std::cout << "PASS LibGDLA matrix acceptance, " << (config.on_device() ? "GPU" : "CPU")
                               << ", " << rows << "x" << cols << " MPI grid\n";
    } catch (const std::exception& ex) {
        std::cerr << "Rank " << rank << ": " << ex.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
