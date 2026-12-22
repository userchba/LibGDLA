#pragma once
#include <gdla/contractions/indexed_exx_plan.hpp>
#include "periodic_exx.hpp"
#include "exx_slice.hpp"
#include <functional>

namespace gdla::contractions::exx_detail::indexed {
using Input = IndexedEXXPlan::Block;
inline void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

using Blocks = std::map<Key, const Input*>;
inline Blocks validate(const IndexedEXXPlan::Blocks& src, Field field, const Basis& ao,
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

inline double frobenius(const double* base, int n) {
    long double sum = 0;
    for (int k = 0; k < n; ++k) {
        const long double a = base[k];
        sum += a*a;
    }
    return double(std::sqrt(sum));
}

inline void transfer(Grid grid, double* dst, const double* src, Slice s, bool scatter) {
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
} // namespace gdla::contractions::exx_detail::indexed
