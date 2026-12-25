#pragma once
#include <gdla/contractions/periodic_exx_plan.hpp>
#include <gdla/gdla_config.h>
#include <cassert>

namespace gdla::contractions {
namespace periodic_detail {
#if GDLA_HAS_ATOM_PAIR_KERNELS
void pack_exx_coeff(void*, double*, const double*, int, int, int);
#endif
} // namespace periodic_detail

namespace exx_detail {
using namespace periodic_detail;
using Buffer = ddla::vector<double>;
using Offsets = std::map<Key, std::size_t>;

inline Key mirror(const Key& k, Cell period) {
    return key(k[1], k[0], displacement({}, {}, cell(k), period));
}

struct Packed {
    Offsets offset;
    std::vector<double> words;

    Packed(const Native<double>& blocks, Field field, const Basis& ao, const Basis& aux, Cell period) {
        for (const auto& [i, row] : blocks) for (const auto& [jr, tensor] : row) {
            if (is_absent_tile(tensor)) continue;
            const auto k = key(i, jr.first, displacement(jr.second, {}, {}, period));
            const auto dims = shape(field, k, ao, aux);
            if (!has_valid_shape_and_storage(tensor, dims))
                throw std::invalid_argument("Invalid periodic exchange tensor");
            const int n = count(dims);
            const auto [it, fresh] = offset.emplace(k, words.size());
            if (fresh) words.insert(words.end(), tensor.ptr(), tensor.ptr() + n);
            else for (int a = 0; a < n; ++a) words[it->second + a] += tensor.ptr()[a];
        }
    }

    void check_symmetry(const Basis& widths, Cell period, double tolerance) const {
        for (const auto& [k, start] : offset) {
            const auto reverse = mirror(k, period);
            if (reverse < k && offset.count(reverse)) continue;
            const auto it = offset.find(reverse);
            if (it == offset.end()) throw std::invalid_argument("Missing inverse-cell transpose");
            const auto n = widths.at(k[0]), m = widths.at(k[1]);
            for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < m; ++j) {
                const double a = words[start + i*m + j], b = words[it->second + j*n + i];
                if (!(std::abs(a - b) <= tolerance))
                    throw std::invalid_argument("Periodic exchange input violates transpose symmetry");
            }
        }
    }
};

inline void pack(Grid grid, double* dst, const double* src, int m, int n, int k) {
#if GDLA_HAS_ATOM_PAIR_KERNELS
    if (grid.on_device()) {
        pack_exx_coeff(ddla::ddlaGetStream(grid.handle()), dst, src, m, n, k);
        return;
    }
#else
    (void)grid;
#endif
    const auto stride = std::size_t(m)*n*k;
    for (int a = 0; a < m; ++a) for (int i = 0; i < n; ++i) for (int j = 0; j < k; ++j) {
        const double z = src[(a*n + i)*k + j];
        dst[(i*m + a)*k + j] = z;
        dst[stride + (j*m + a)*n + i] = z;
    }
}

inline void upload(ddla::DdlaHandle_t q, Buffer& dst, const Packed& src) {
    dst.resize(src.words.size());
    if (dst.size()) ddla::DDLA_CHECK(ddla::ddlaMemcpy(q, dst.data(), src.words.data(), dst.size()*sizeof(double)));
}
} // namespace exx_detail
} // namespace gdla::contractions
