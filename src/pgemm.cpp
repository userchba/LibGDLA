#include <gdla/pgemm.hpp>

#include "detail/tiled_product.hpp"

namespace gdla {
namespace detail {
inline char normalize_op(char op) {
    switch (op) {
    case 'n': case 'N': return 'N';
    case 't': case 'T': return 'T';
    case 'c': case 'C': return 'C';
    default: throw std::invalid_argument("pgemm operation must be N, T or C");
    }
}

template <class T>
void validate_product(const Matrix<T>& a, const Matrix<T>& b, const Matrix<T>& c, const Axis& left,
                      const Axis& right, const Axis& rows, const Axis& cols,
                      std::optional<Uplo> selection) {
    const bool fixed_a = a.partition() == Partition::Fixed, fixed_b = b.partition() == Partition::Fixed;
    const auto structure = c.structure();
    if (a.grid().handle() != b.grid().handle() || a.grid().handle() != c.grid().handle())
        throw std::invalid_argument("pgemm matrices must share a configured handle");
    if (c.on_device())
        require_device_transport(ddla::ddlaGetCommunication(c.grid().handle()));
    if (!left.aligned(right) || (fixed_a && fixed_b && left.fixed_size() != right.fixed_size()))
        throw std::invalid_argument("pgemm requires aligned logical inner dimensions and blocks");
    if (selection) {
        if (*selection != Uplo::Upper && *selection != Uplo::Lower)
            throw std::invalid_argument("Invalid output triangle");
        if (rows.size() != cols.size() || !c.rows().same_blocks(rows) || !c.cols().same_blocks(cols))
            throw std::invalid_argument(
                "Triangle update requires square C matching the outer partitions");
        if (structure != Structure::General && c.uplo() != *selection)
            throw std::invalid_argument("Requested triangle differs from C's stored triangle");
    } else if (c.rows() != rows || c.cols() != cols) {
        throw std::invalid_argument("C must have the product axes");
    }
}

template <class T>
void update(char oa, char ob, T alpha, const Matrix<T>& a, const Matrix<T>& b, T beta, Matrix<T>& c,
            std::optional<Uplo> selection = {}) {
    const auto& g = a.grid();
    if (!selection && c.structure() != Structure::General)
        selection = c.uplo();
    const bool normal_a = oa == 'N' || oa == 'n', normal_b = ob == 'N' || ob == 'n';
    const auto& rows = normal_a ? a.rows() : a.cols();
    const auto& left = normal_a ? a.cols() : a.rows();
    const auto& right = normal_b ? b.rows() : b.cols();
    const auto& cols = normal_b ? b.cols() : b.rows();
    const bool dense = a.has_descriptor() && b.has_descriptor();
    const bool active = alpha != T{} && rows.size() && cols.size() && left.size();
    const int block = c.rows().fixed_size();
    const bool native =
        dense && c.has_descriptor() && left.fixed_size() == right.fixed_size() && active &&
        (!selection || (block == c.cols().fixed_size() && block == a.rows().fixed_size() &&
                        block == a.cols().fixed_size() && block == b.rows().fixed_size() &&
                        block == b.cols().fixed_size()));
    std::optional<Matrix<T>> alias, rollback;
    collective_try(g, [&] {
        oa = normalize_op(oa);
        ob = normalize_op(ob);
        validate_product(a, b, c, left, right, rows, cols, selection);
        // Aliasing can differ between ranks. Keep the agreement unconditional.
        if (active && (&c == &a || &c == &b))
            alias.emplace(c);
        else if (active && !native && !c.on_device())
            rollback.emplace(c);
    });
    if (!active && beta == T(1))
        return;
    const auto& lhs = alias && &c == &a ? *alias : a;
    const auto& rhs = alias && &c == &b ? *alias : b;
    if (native) {
        if (selection)
            ddla::pgemmt<T>(g.handle(), OutputTriangle(selection).flag(), oa, ob, rows.size(),
                            left.size(), alpha, lhs.dense_data(), lhs.descriptor(), rhs.dense_data(),
                            rhs.descriptor(), beta, c.dense_data(), c.descriptor());
        else
            ddla::pgemm<T>(g.handle(), oa, ob, rows.size(), cols.size(), left.size(), alpha,
                           lhs.dense_data(), lhs.descriptor(), rhs.dense_data(), rhs.descriptor(), beta,
                           c.dense_data(), c.descriptor());
        return;
    }
    // Allocation failures are recoverable. Host panel routing allocates per
    // panel, so host C keeps its old values until all ranks have consumed the
    // last panel. The GPU path allocates and agrees before C changes.
    try {
        tiled_product(oa, ob, alpha, lhs, rhs, beta, c, OutputTriangle(selection));
    } catch (...) {
        if (!c.on_device() && active) {
            auto& old = alias ? *alias : *rollback;
            if (c.format() == Format::Dense)
                std::copy(old.local_dense().begin(), old.local_dense().end(), c.dense_data());
            else
                MatrixAccess<T>::publish_host_tiles(c, old);
        }
        throw;
    }
}
} // namespace detail

// Collective over the shared DDLA grid. All ranks supply identical metadata,
// op flags and coefficients; only local tile payloads differ between ranks.
template<class T>
Matrix<T> multiply(char op_a, char op_b, T alpha, const Matrix<T>& a, const Matrix<T>& b) {
    const bool normal_a = op_a == 'N' || op_a == 'n', normal_b = op_b == 'N' || op_b == 'n';
    const auto& rows = normal_a ? a.rows() : a.cols();
    const auto& cols = normal_b ? b.cols() : b.rows();
    const bool dense = a.storage() == Storage::Dense && b.storage() == Storage::Dense;
    const bool fixed = dense ? a.partition() == Partition::Fixed && b.partition() == Partition::Fixed
                             : rows.fixed_size() && cols.fixed_size();
    std::optional<Matrix<T>> result;
    detail::collective_try(a.grid(), [&] {
        result.emplace(a.grid(), dense ? Storage::Dense : Storage::Tiled,
                       fixed ? Partition::Fixed : Partition::AtomPair, rows, cols);
    });
    detail::update(op_a, op_b, alpha, a, b, T{}, *result);
    return std::move(*result);
}

template<class T>
void pgemm(char op_a, char op_b, T alpha, const Matrix<T>& a, const Matrix<T>& b,
           T beta, Matrix<T>& c) {
    detail::update(op_a, op_b, alpha, a, b, beta, c);
}

// Update only the selected scalar triangle of square C. General C retains
// its opposite triangle. Structured C must store the requested triangle.
template<class T>
void pgemmt(Uplo uplo, char op_a, char op_b, T alpha, const Matrix<T>& a,
            const Matrix<T>& b, T beta, Matrix<T>& c) {
    detail::update(op_a, op_b, alpha, a, b, beta, c, uplo);
}

template Matrix<float> multiply(char, char, float, const Matrix<float>&, const Matrix<float>&);
template void pgemm(char, char, float, const Matrix<float>&, const Matrix<float>&,
           float, Matrix<float>&);
template void pgemmt(Uplo, char, char, float, const Matrix<float>&,
            const Matrix<float>&, float, Matrix<float>&);

template Matrix<double> multiply(char, char, double, const Matrix<double>&, const Matrix<double>&);
template void pgemm(char, char, double, const Matrix<double>&, const Matrix<double>&,
           double, Matrix<double>&);
template void pgemmt(Uplo, char, char, double, const Matrix<double>&,
            const Matrix<double>&, double, Matrix<double>&);

template Matrix<std::complex<float>> multiply(char, char, std::complex<float>, const Matrix<std::complex<float>>&, const Matrix<std::complex<float>>&);
template void pgemm(char, char, std::complex<float>, const Matrix<std::complex<float>>&, const Matrix<std::complex<float>>&,
           std::complex<float>, Matrix<std::complex<float>>&);
template void pgemmt(Uplo, char, char, std::complex<float>, const Matrix<std::complex<float>>&,
            const Matrix<std::complex<float>>&, std::complex<float>, Matrix<std::complex<float>>&);

template Matrix<std::complex<double>> multiply(char, char, std::complex<double>, const Matrix<std::complex<double>>&, const Matrix<std::complex<double>>&);
template void pgemm(char, char, std::complex<double>, const Matrix<std::complex<double>>&, const Matrix<std::complex<double>>&,
           std::complex<double>, Matrix<std::complex<double>>&);
template void pgemmt(Uplo, char, char, std::complex<double>, const Matrix<std::complex<double>>&,
            const Matrix<std::complex<double>>&, std::complex<double>, Matrix<std::complex<double>>&);

} // namespace gdla
