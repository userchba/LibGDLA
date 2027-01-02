// Batched GEMM launcher on a DDLA GPU queue.
#pragma once
#include "periodic_products.hpp"
#include "periodic_gpu_context.hpp"
#include <ddla/ddla_vector.h>
#include <gdla/gdla_config.h>
#include <gdla/options.hpp>
#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gdla::contractions::periodic_detail {
namespace gpu = detail::GPU_Backend;

#if GDLA_HAS_CHI0_KERNELS
bool periodic_batch_default_vbatched() noexcept;
int periodic_batch_stream_limit();
// Dispatches heterogeneous buckets in greedy LPT order across the caller's stream
// (index 0, invoked via run_main) and up to max_streams-1 pooled worker streams.
void launch_periodic_batched_gemm(
    void* queue_handle, void* main_stream, int max_streams,
    bool trans_a_col, bool trans_b_col,
    const std::array<int, 6>* dims, const int* counts, const std::size_t* ptr_offsets,
    std::size_t group_count, const void* device_ptrs,
    bool is_complex, const void* alpha, const void* beta,
    void (*run_main)(void*, const std::uint8_t*, std::size_t), void* run_main_ctx);
#endif

// Selects the heterogeneous BatchGemm backend from Options::periodic_gw.batch_mode,
// otherwise the backend-calibrated default (HIP: batched, CUDA: vbatched).
inline bool periodic_batch_use_vbatched() {
    switch (gdla::detail::active_options().periodic_gw.batch_mode) {
    case gdla::PeriodicBatchMode::Auto:
#if GDLA_HAS_CHI0_KERNELS
        return periodic_batch_default_vbatched();
#else
        return false;
#endif
    case gdla::PeriodicBatchMode::Batched:
        return false;
    case gdla::PeriodicBatchMode::VBatched:
        return true;
    }
    throw std::invalid_argument("Invalid Options::periodic_gw.batch_mode (expected Auto, Batched or VBatched)");
}

// Growth-only pinned host buffer backed by LibDDLA host allocation for async H2D DMA.
template<class U>
class PinnedHostBuffer {
    gpu::Queue queue_;
    U* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_ = 0;
public:
    explicit PinnedHostBuffer(gpu::Queue q) : queue_(q) {}
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& o) noexcept
        : queue_(o.queue_), data_(o.data_), size_(o.size_), cap_(o.cap_) {
        o.data_ = nullptr;
        o.size_ = 0;
        o.cap_ = 0;
    }
    PinnedHostBuffer& operator=(PinnedHostBuffer&& o) noexcept {
        if (this != &o) {
            if (data_) ddla::ddlaFreeHost(queue_, data_);
            queue_ = o.queue_;
            data_ = o.data_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.data_ = nullptr;
            o.size_ = 0;
            o.cap_ = 0;
        }
        return *this;
    }
    ~PinnedHostBuffer() {
        if (data_) ddla::ddlaFreeHost(queue_, data_);
    }

    void resize(std::size_t n) {
        if (n > cap_) {
            void* raw = nullptr;
            ddla::DDLA_CHECK(ddla::ddlaMallocHost(queue_, &raw, n * sizeof(U)));
            if (data_) ddla::ddlaFreeHost(queue_, data_);
            data_ = static_cast<U*>(raw);
            cap_ = n;
        }
        size_ = n;
    }

    void assign(std::size_t n, const U& val) {
        resize(n);
        if (n) std::fill_n(data_, n, val);
    }

    U* data() noexcept { return data_; }
    const U* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    U& operator[](std::size_t i) noexcept { return data_[i]; }
    const U& operator[](std::size_t i) const noexcept { return data_[i]; }
};

// Row-major matrices are handed to column-major BLAS in reverse order.
// Each entry has independent output storage, even when terms share a physical key.
template<class T>
class BatchGemm {
    static constexpr std::size_t kMaxFastBuckets = 64;
    struct Bucket {
        std::array<int, 6> dims;
        int count;
        std::size_t ptr_offset;
        std::size_t cursor;
    };
    gpu::Queue queue_;
    PinnedHostBuffer<T*> pointers_;
    PinnedHostBuffer<T*> sorted_ptrs_;
    PinnedHostBuffer<int> sizes_;
    ddla::vector<T*> device_ptrs_;
    ddla::vector<int> device_sizes_;
    std::array<int, 6> first_dims_{};
    std::vector<Bucket> buckets_;
    std::vector<std::uint16_t> bucket_id_;
    std::vector<std::size_t> order_;
    std::vector<std::array<int, 6>> group_dims_;
    std::vector<int> group_counts_;
    std::vector<std::size_t> group_offsets_;
    std::size_t entries_=0, used_=0;
    bool transpose_a_=false, transpose_b_=false, uniform_=true, bucket_overflow_=false, use_vbatched_=false;
    double flops_=0;

    std::array<int, 6> entry_dims(int m, int n, int k, int stride_b) const noexcept {
        return {n, m, k, stride_b ? stride_b : (transpose_b_ ? k : n), transpose_a_ ? m : k, n};
    }

    struct MainLaunchCtx {
        gpu::Queue queue;
        char ta, tb;
        const std::array<int, 6>* dims;
        const int* counts;
        const std::size_t* offsets;
        std::size_t group_count;
        T** device_ptrs;
        T beta;
    };
    static void run_main_buckets(void* raw, const std::uint8_t* assign, std::size_t group_count) {
        auto* ctx = static_cast<MainLaunchCtx*>(raw);
        for (std::size_t b = 0; b < group_count; ++b) {
            if (assign[b] != 0) continue;
            const auto& s = ctx->dims[b];
            const int g = ctx->counts[b];
            auto a = ctx->device_ptrs + ctx->offsets[b];
            auto bp = a + g;
            auto c = bp + g;
            ddla::gemmBatched(ctx->queue, ctx->ta, ctx->tb, s[0], s[1], s[2],
                              T(1), a, s[3], bp, s[4], ctx->beta, c, s[5], g);
        }
    }

public:
    explicit BatchGemm(gpu::Queue q)
        : queue_(q), pointers_(q), sorted_ptrs_(q), sizes_(q), device_ptrs_(q), device_sizes_(q) {}
    void prepare(std::size_t n, bool ta=false, bool tb=false) {
        entries_=n; used_=0; transpose_a_=ta; transpose_b_=tb;
        uniform_=true; bucket_overflow_=false; flops_=0;
        use_vbatched_=periodic_batch_use_vbatched();
        pointers_.resize(3*n);
        buckets_.clear();
        if (use_vbatched_) {
            // MAGMA's batched dimension arrays have a spare sentinel slot.
            sizes_.assign(6*(n+1), 0);
        }
    }
    // FLOPs of the entries added since prepare (8 per complex multiply-add);
    // reset on read.
    double take_flops() noexcept { const double v=flops_; flops_=0; return v; }
    void add(int m, int n, int k, T* a, T* b, T* c, int stride_b=0) {
        const auto i = used_++;
        flops_+=(std::is_floating_point_v<T> ? 2. : 8.)*double(m)*double(n)*double(k);
        const auto dims = entry_dims(m, n, k, stride_b);
        pointers_[i] = b;
        pointers_[entries_ + i] = a;
        pointers_[2*entries_ + i] = c;
        if (i == 0) {
            first_dims_ = dims;
            if (use_vbatched_) {
                for (std::size_t s = 0; s < dims.size(); ++s) sizes_[s*(entries_ + 1)] = dims[s];
            }
            return;
        }
        if (use_vbatched_) {
            for (std::size_t s = 0; s < dims.size(); ++s) {
                const auto offset = s*(entries_ + 1);
                sizes_[offset + i] = dims[s];
                uniform_ = uniform_ && sizes_[offset] == dims[s];
            }
            return;
        }
        if (uniform_) {
            if (dims == first_dims_) return;
            uniform_ = false;
            bucket_id_.resize(entries_);
            std::fill_n(bucket_id_.begin(), i, std::uint16_t(0));
            buckets_.reserve(16);
            buckets_.push_back({first_dims_, int(i), 0, 0});
        }
        if (bucket_overflow_) {
            group_dims_[i] = dims;
            return;
        }
        for (std::size_t bi = 0; bi < buckets_.size(); ++bi) {
            if (buckets_[bi].dims == dims) {
                ++buckets_[bi].count;
                bucket_id_[i] = std::uint16_t(bi);
                return;
            }
        }
        if (buckets_.size() < kMaxFastBuckets) {
            bucket_id_[i] = std::uint16_t(buckets_.size());
            buckets_.push_back({dims, 1, 0, 0});
            return;
        }
        // Pathological >64 distinct shapes: fall back to sorting keys once in launch().
        bucket_overflow_ = true;
        group_dims_.resize(entries_);
        for (std::size_t j = 0; j < i; ++j) group_dims_[j] = buckets_[bucket_id_[j]].dims;
        group_dims_[i] = dims;
    }
    void launch(T beta=T(0)) {
        if (!entries_) return;
        if (used_ != entries_) throw std::logic_error("Incomplete periodic GEMM batch");
        device_ptrs_.resize(pointers_.size());
        const char ta = transpose_b_ ? 'T' : 'N', tb = transpose_a_ ? 'T' : 'N';
        if (uniform_) {
            gpu::upload(pointers_.size(), pointers_.data(), device_ptrs_.data(), queue_);
            auto a = device_ptrs_.data(), b = a + entries_, c = b + entries_;
            ddla::gemmBatched(queue_, ta, tb, first_dims_[0], first_dims_[1], first_dims_[2],
                              T(1), a, first_dims_[3], b, first_dims_[4], beta, c, first_dims_[5], int(entries_));
            return;
        }
        if (use_vbatched_) {
            gpu::upload(pointers_.size(), pointers_.data(), device_ptrs_.data(), queue_);
            device_sizes_.resize(sizes_.size());
            gpu::upload(sizes_.size(), sizes_.data(), device_sizes_.data(), queue_);
            auto a = device_ptrs_.data(), b = a + entries_, c = b + entries_;
            const auto stride = entries_ + 1;
            auto s = device_sizes_.data();
            ddla::gemmVbatched(queue_, ta, tb, s, s + stride, s + 2*stride,
                               T(1), a, s + 3*stride, b, s + 4*stride, beta, c, s + 5*stride, int(entries_));
            return;
        }
        sorted_ptrs_.resize(pointers_.size());
        group_dims_.reserve(bucket_overflow_ ? entries_ : buckets_.size());
        group_counts_.clear();
        group_offsets_.clear();
        if (!bucket_overflow_) {
            const std::size_t nb = buckets_.size();
            group_dims_.resize(nb);
            group_counts_.resize(nb);
            group_offsets_.resize(nb);
            std::size_t base = 0;
            for (std::size_t b = 0; b < nb; ++b) {
                buckets_[b].ptr_offset = base;
                buckets_[b].cursor = 0;
                group_dims_[b] = buckets_[b].dims;
                group_counts_[b] = buckets_[b].count;
                group_offsets_[b] = base;
                base += 3 * std::size_t(buckets_[b].count);
            }
            for (std::size_t i = 0; i < entries_; ++i) {
                auto& bk = buckets_[bucket_id_[i]];
                const auto pos = bk.cursor++;
                const auto off = bk.ptr_offset;
                const auto g = std::size_t(bk.count);
                sorted_ptrs_[off + pos] = pointers_[i];
                sorted_ptrs_[off + g + pos] = pointers_[entries_ + i];
                sorted_ptrs_[off + 2*g + pos] = pointers_[2*entries_ + i];
            }
        } else {
            order_.resize(entries_);
            for (std::size_t i = 0; i < entries_; ++i) order_[i] = i;
            std::stable_sort(order_.begin(), order_.end(), [&](std::size_t x, std::size_t y) {
                return group_dims_[x] < group_dims_[y];
            });
            std::vector<std::array<int, 6>> unique_dims;
            std::size_t first = 0;
            while (first < entries_) {
                const auto dims = group_dims_[order_[first]];
                std::size_t last = first + 1;
                while (last < entries_ && group_dims_[order_[last]] == dims) ++last;
                const std::size_t g = last - first;
                const std::size_t base = 3 * first;
                for (std::size_t j = 0; j < g; ++j) {
                    const auto idx = order_[first + j];
                    sorted_ptrs_[base + j] = pointers_[idx];
                    sorted_ptrs_[base + g + j] = pointers_[entries_ + idx];
                    sorted_ptrs_[base + 2*g + j] = pointers_[2*entries_ + idx];
                }
                unique_dims.push_back(dims);
                group_counts_.push_back(int(g));
                group_offsets_.push_back(base);
                first = last;
            }
            group_dims_.swap(unique_dims);
        }
        gpu::upload(sorted_ptrs_.size(), sorted_ptrs_.data(), device_ptrs_.data(), queue_);
        const std::size_t ng = group_dims_.size();
#if GDLA_HAS_CHI0_KERNELS
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>) {
            const int max_streams = periodic_batch_stream_limit();
            if (max_streams > 1 && ng > 1) {
                const T alpha(1);
                MainLaunchCtx ctx{queue_, ta, tb, group_dims_.data(), group_counts_.data(),
                                  group_offsets_.data(), ng, device_ptrs_.data(), beta};
                launch_periodic_batched_gemm(
                    queue_, ddla::ddlaGetStream(queue_), max_streams,
                    ta == 'T', tb == 'T',
                    group_dims_.data(), group_counts_.data(), group_offsets_.data(), ng,
                    device_ptrs_.data(), std::is_same_v<T, std::complex<double>>,
                    &alpha, &beta, &BatchGemm::run_main_buckets, &ctx);
                return;
            }
        }
#endif
        for (std::size_t b = 0; b < ng; ++b) {
            const auto& s = group_dims_[b];
            const int g = group_counts_[b];
            auto a = device_ptrs_.data() + group_offsets_[b];
            auto bp = a + g;
            auto c = bp + g;
            ddla::gemmBatched(queue_, ta, tb, s[0], s[1], s[2],
                              T(1), a, s[3], bp, s[4], beta, c, s[5], g);
        }
    }
};

} // namespace gdla::contractions::periodic_detail
