#include <gdla/factor.hpp>

#include "detail/dense_factor.hpp"
#include "detail/tile_factor.hpp"

namespace gdla {
namespace detail {

inline char factor_uplo(Uplo uplo) {
    switch (uplo) {
    case Uplo::Lower: return 'L';
    case Uplo::Upper: return 'U';
    default: throw std::invalid_argument("Invalid factor triangle");
    }
}

inline Uplo factor_uplo(char uplo) {
    switch (uplo) {
    case 'l': case 'L': return Uplo::Lower;
    case 'u': case 'U': return Uplo::Upper;
    default: throw std::invalid_argument("Factor triangle must be L or U");
    }
}

inline bool aligned_lu_pivots(const Axis& rows, const Axis& cols) {
    const int end = std::min(rows.size(), cols.size());
    for (int k = 0; k < std::min(rows.blocks(),cols.blocks()); ++k) {
        const int next_row = std::min(end, rows.offset(k+1));
        const int next_col = std::min(end, cols.offset(k+1));
        if (next_row != next_col) return false;
        if (next_row == end) return true;
    }
    return end == 0;
}

// LibGDLA factors square diagonal blocks where they are and never reblocks.
// Dense storage needs equal row and column block sizes. Sparse storage needs
// row and column cuts that agree up to the last pivot.
template<class T>
bool square_pivot_blocks(const Matrix<T>& a) {
    if (a.has_descriptor()) return a.rows().fixed_size() == a.cols().fixed_size();
    return aligned_lu_pivots(a.rows(), a.cols());
}

template<class T>
void validate_factor_triangle(const Matrix<T>& a, Uplo uplo) {
    (void)factor_uplo(uplo);
    if (a.on_device())
        require_device_transport(ddla::ddlaGetCommunication(a.grid().handle()));
    if (a.rows().size() != a.cols().size())
        throw std::invalid_argument("Cholesky requires a square coefficient matrix");
    if (!square_pivot_blocks(a))
        throw std::invalid_argument("Cholesky requires square diagonal blocks: matching row and column partitions");
    if (a.structure() != Structure::General && a.uplo() != uplo)
        throw std::invalid_argument("Requested UPLO differs from the stored triangle");
}

} // namespace detail

// LAPACK convention: the return is zero on success or the one-based index
// of a failing pivot. Invalid arguments throw before publication. On numerical
// failure A keeps its original data, structure, axes and format.
template<class T>
int potrf(Uplo uplo, Matrix<T>& a) {
    detail::collective_try(a.grid(), [&] { detail::validate_factor_triangle(a,uplo); });
    const char side = detail::factor_uplo(uplo);
    if (a.has_descriptor())
        return detail::factor_dense_potrf(side,a);
    if (a.on_device()) {
        using Access = detail::MatrixAccess<T>;
        auto work = detail::factor_storage(
            a.grid(), [&] { return Access::copy_to(a, Access::host_workspace(a.grid())); });
        const int info = potrf(uplo, work);
        if (!info)
            detail::factor_publish(a, work);
        return info;
    }
    return detail::tile_factor(a,side,false);
}

template<class T>
int pgetrf_nopiv(Matrix<T>& a) {
    detail::collective_try(a.grid(), [&] {
        if (a.on_device())
            detail::require_device_transport(ddla::ddlaGetCommunication(a.grid().handle()));
        if (a.structure() != Structure::General)
            throw std::invalid_argument("Pivot-free LU requires general matrix storage");
        if (!detail::square_pivot_blocks(a))
            throw std::invalid_argument("Pivot-free LU requires square pivot blocks: matching row and column partitions");
    });
    if (a.has_descriptor())
        return detail::factor_dense_lu(a);
    if (a.on_device()) {
        using Access = detail::MatrixAccess<T>;
        auto work = detail::factor_storage(
            a.grid(), [&] { return Access::copy_to(a, Access::host_workspace(a.grid())); });
        const int info = pgetrf_nopiv(work);
        if (!info)
            detail::factor_publish(a, work);
        return info;
    }
    return detail::tile_factor(a,'L',true);
}

template<class T>
int potrs(Uplo uplo, const Matrix<T>& a, Matrix<T>& b) {
    detail::collective_try(a.grid(), [&] {
        detail::validate_factor_triangle(a,uplo);
        if (a.grid().handle() != b.grid().handle() || a.rows().size() != b.rows().size())
            throw std::invalid_argument("Cholesky solve needs a shared grid and matching system size");
        if (&a == &b || b.structure() != Structure::General || a.structure() == Structure::Hermitian)
            throw std::invalid_argument("Cholesky solve needs a triangular factor and a separate general RHS");
        if (!a.rows().aligned(b.rows()) || (a.has_descriptor() && b.has_descriptor() &&
                                            a.rows().fixed_size() != b.rows().fixed_size()))
            throw std::invalid_argument("Cholesky solve needs RHS rows partitioned like the factor");
    });
    if (a.rows().size() == 0 || b.cols().size() == 0) return 0;
    const char side = detail::factor_uplo(uplo);
    if (a.has_descriptor() && b.has_descriptor())
        return detail::factor_dense_potrs(side,a,b);
    if (b.on_device()) {
        using Access = detail::MatrixAccess<T>;
        const Grid host = Access::host_workspace(b.grid());
        auto factor = detail::factor_storage(a.grid(), [&] { return Access::copy_to(a, host); });
        auto rhs = detail::factor_storage(b.grid(), [&] { return Access::copy_to(b, host); });
        const int info = potrs(uplo, factor, rhs);
        if (!info)
            detail::factor_publish(b, rhs);
        return info;
    }
    if (a.storage() == Storage::Dense) {
        auto tiles = detail::factor_storage(a.grid(), [&] { return detail::factor_work(a, a.structure()); });
        return detail::tile_cholesky_solve(tiles,b,side);
    }
    return detail::tile_cholesky_solve(a,b,side);
}

template<class T> int potrf(char uplo, Matrix<T>& a) { return potrf(detail::factor_uplo(uplo),a); }
template<class T> int potrs(char uplo, const Matrix<T>& a, Matrix<T>& b) {
    return potrs(detail::factor_uplo(uplo),a,b);
}


template int potrf(Uplo, Matrix<float>&);
template int pgetrf_nopiv(Matrix<float>&);
template int potrs(Uplo, const Matrix<float>&, Matrix<float>&);
template int potrf(char, Matrix<float>&);
template int potrs(char, const Matrix<float>&, Matrix<float>&);

template int potrf(Uplo, Matrix<double>&);
template int pgetrf_nopiv(Matrix<double>&);
template int potrs(Uplo, const Matrix<double>&, Matrix<double>&);
template int potrf(char, Matrix<double>&);
template int potrs(char, const Matrix<double>&, Matrix<double>&);

template int potrf(Uplo, Matrix<std::complex<float>>&);
template int pgetrf_nopiv(Matrix<std::complex<float>>&);
template int potrs(Uplo, const Matrix<std::complex<float>>&, Matrix<std::complex<float>>&);
template int potrf(char, Matrix<std::complex<float>>&);
template int potrs(char, const Matrix<std::complex<float>>&, Matrix<std::complex<float>>&);

template int potrf(Uplo, Matrix<std::complex<double>>&);
template int pgetrf_nopiv(Matrix<std::complex<double>>&);
template int potrs(Uplo, const Matrix<std::complex<double>>&, Matrix<std::complex<double>>&);
template int potrf(char, Matrix<std::complex<double>>&);
template int potrs(char, const Matrix<std::complex<double>>&, Matrix<std::complex<double>>&);

} // namespace gdla
