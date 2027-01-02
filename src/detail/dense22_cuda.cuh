// Single-GPU real-Gamma CWCG term a0b0_a2b2, for uniform carbon DZP tiles.
#pragma once
#include "atom_pair_gpu_api.hpp"
#include <gdla/options.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdla::contractions::detail::Pair2D::dense22 {

using Stream = GPU_RUNTIME(Stream_t);
using Event = GPU_RUNTIME(Event_t);

constexpr int ao = 13;
constexpr int aux = 61;
constexpr int ao_pair = ao * ao;
constexpr int tile = aux * ao_pair;

inline void checked(gpu::Status status) {
    if (status != gpu::success)
        throw std::runtime_error(std::string("dense22 device runtime: ") + GPU_RUNTIME(GetErrorString)(status));
}
inline void checked(gpu::BlasStatus status) {
    if (status != gpu::blas_success)
        throw std::runtime_error("dense22 GPU BLAS: " + std::to_string(static_cast<int>(status)));
}

class DeviceArray {
    double* data_ = nullptr;

public:
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { if (data_) (void)GPU_RUNTIME(Free)(data_); }
    double* data() const { return data_; }
    void allocate(size_t words) {
        checked(GPU_RUNTIME(Malloc)(reinterpret_cast<void**>(&data_), words * sizeof(double)));
    }
};

// Form W[A,u,B,v]. The last dimension stays contiguous on both sides.
__global__ void pack_weights(const double* source, double* dest, int n, int ldw) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int v = threadIdx.x;
    if (row >= n * aux * n || v >= aux)
        return;
    const int b = row % n, u = row / n % aux, a = row / n / aux;
    dest[(a * aux + u) * ldw + b * aux + v] = source[((a * n + b) * aux + u) * aux + v];
}

// Transpose a tile C[B,J] from [v,s,q] to [s,q,v] with coalesced access.
__global__ void pack_coefficients(const double* source, double* dest, int n, int j) {
    __shared__ double block[32][33];
    const int b = blockIdx.z;
    const int sq0 = blockIdx.x * 32, v0 = blockIdx.y * 32;
    const int sq = sq0 + threadIdx.x, v = v0 + threadIdx.x;
    source += (b * n + j) * tile;
    dest += b * tile;
    for (int r = threadIdx.y; r < 32; r += blockDim.y)
        if (v0 + r < aux && sq < ao_pair)
            block[r][threadIdx.x] = source[(v0 + r) * ao_pair + sq];
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += blockDim.y)
        if (sq0 + r < ao_pair && v < aux)
            dest[(sq0 + r) * aux + v] = block[threadIdx.x][r];
}

// For fixed J, move [A,p,q,B,v] to [B,A,p,q,v] on this device.
__global__ void pack_u(const double* source, double* dest, int rows, int b_count) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int b = blockIdx.y, v = threadIdx.x;
    if (row < rows && v < aux)
        dest[(b * rows + row) * aux + v] = source[(row * b_count + b) * aux + v];
}

__global__ void add_result(const double* source, double* dest, int n) {
    const int a = blockIdx.x, b = blockIdx.y, ps = threadIdx.x;
    if (ps < ao_pair)
        dest[(a * n + b) * ao_pair + ps] += source[(b * n + a) * ao_pair + ps];
}

enum class Stage { pack_w, pack_c, weight, pack_u, closure, scatter, count };

// Opt-in device events; the normal timed path has no per-stage fences.
class Timings {
    struct Span {
        Event start = nullptr, stop = nullptr;
        Stage stage;
        explicit Span(Stage s) : stage(s) {
            checked(GPU_RUNTIME(EventCreate)(&start));
            const auto status = GPU_RUNTIME(EventCreate)(&stop);
            if (status != gpu::success) {
                (void)GPU_RUNTIME(EventDestroy)(start);
                checked(status);
            }
        }
        Span(Span&& other) noexcept : start(other.start), stop(other.stop), stage(other.stage) {
            other.start = other.stop = nullptr;
        }
        Span(const Span&) = delete;
        ~Span() {
            if (start) (void)GPU_RUNTIME(EventDestroy)(start);
            if (stop) (void)GPU_RUNTIME(EventDestroy)(stop);
        }
    };
    bool enabled_;
    std::vector<Span> spans_;

public:
    Timings() {
        enabled_ = gdla::detail::active_options().diagnostics.dense22_gpu_profile;
    }
    void start(Stage stage, Stream stream) {
        if (!enabled_) return;
        spans_.emplace_back(stage);
        checked(GPU_RUNTIME(EventRecord)(spans_.back().start, stream));
    }
    void stop(Stream stream) {
        if (enabled_) checked(GPU_RUNTIME(EventRecord)(spans_.back().stop, stream));
    }
    void report(int n, int width) {
        if (!enabled_) return;
        checked(GPU_RUNTIME(EventSynchronize)(spans_.back().stop));
        std::array<double, static_cast<size_t>(Stage::count)> total{};
        for (const auto& span : spans_) {
            float ms = 0;
            checked(GPU_RUNTIME(EventElapsedTime)(&ms, span.start, span.stop));
            total[static_cast<size_t>(span.stage)] += ms;
        }
        std::fprintf(stderr, "GDLA_DENSE22_GPU_MS n=%d panel=%d pack_w=%.4f pack_c=%.4f weight=%.4f pack_u=%.4f closure=%.4f scatter=%.4f\n",
                     n, width, total[0], total[1], total[2], total[3], total[4], total[5]);
    }
};

class Plan {
    gpu::BlasHandle handle_;
    Stream stream_ = nullptr;
    int n_, width_, ldw_;
    double* weights_;
    DeviceArray owned_w_, u_, packed_u_, packed_c_, sigma_;
    Timings timing_;

public:
    Plan(gpu::BlasHandle handle, int n, int panel_width, const double* w_tiles, double* weights, int ldw)
        : handle_(handle), n_(n), width_(panel_width), ldw_(ldw), weights_(weights) {
        if (n <= 0 || n > 128 || width_ <= 0 || width_ > n || !w_tiles || ldw_ < n * aux)
            throw std::invalid_argument("invalid dense22 uniform DZP panel");
        checked(GPU_BLAS(GetStream)(handle_, &stream_));
        const size_t panel_words = size_t(n) * width_ * tile;
        if (!weights_) {
            owned_w_.allocate(size_t(n) * aux * ldw_);
            weights_ = owned_w_.data();
        }
        u_.allocate(panel_words);
        packed_u_.allocate(panel_words);
        sigma_.allocate(size_t(n) * n * ao_pair);
        checked(GPU_RUNTIME(MemsetAsync)(sigma_.data(), 0, size_t(n) * n * ao_pair * sizeof(double), stream_));
        timing_.start(Stage::pack_w, stream_);
        pack_weights<<<(n * aux * n + 3) / 4, dim3(64, 4), 0, stream_>>>(w_tiles, weights_, n, ldw_);
        checked(GPU_RUNTIME(GetLastError)());
        timing_.stop(stream_);
    }

    // x_tiles[A,J,u,p,q] is the resident uniform atom-pair field. c2 holds
    // C[B,J] for this J, packed as [B,s,q,v] (the existing aux-last panel).
    void add_partner(int j, const double* x_tiles, const double* c2) {
        if (j < 0 || j >= n_ || !x_tiles || !c2)
            throw std::invalid_argument("invalid dense22 partner");
        const double one = 1.0, zero = 0.0;
        const int rows = n_ * ao_pair;
        for (int first_b = 0; first_b < n_; first_b += width_) {
            const int count = std::min(width_, n_ - first_b);
            // Column-major BLAS computes the transpose of the row-major result for each A.
            const int ncols = count * aux;
            timing_.start(Stage::weight, stream_);
            checked(GPU_BLAS(DgemmStridedBatched)(handle_, gpu::no_transpose, gpu::transpose,
                ncols, ao_pair, aux, &one,
                weights_ + first_b * aux, ldw_, ldw_ * aux,
                x_tiles + j * tile, ao_pair, n_ * tile,
                &zero, u_.data(), ncols, ao_pair * ncols, n_));
            timing_.stop(stream_);

            timing_.start(Stage::pack_u, stream_);
            pack_u<<<dim3((rows + 3) / 4, count), dim3(64, 4), 0, stream_>>>(
                u_.data(), packed_u_.data(), rows, count);
            checked(GPU_RUNTIME(GetLastError)());
            timing_.stop(stream_);

            // Each B has its own contiguous (n*ao, q*v) left matrix and
            // (s, q*v) right tile. All J contributions accumulate in sigma.
            timing_.start(Stage::closure, stream_);
            checked(GPU_BLAS(DgemmStridedBatched)(handle_, gpu::transpose, gpu::no_transpose,
                ao, n_ * ao, ao * aux, &one,
                c2 + first_b * tile, ao * aux, tile,
                packed_u_.data(), ao * aux, n_ * tile,
                &one, sigma_.data() + first_b * n_ * ao_pair, ao, n_ * ao_pair, count));
            timing_.stop(stream_);
        }
    }

    void add_raw_partner(int j, const double* x_tiles, const double* c_tiles) {
        if (j < 0 || j >= n_ || !c_tiles)
            throw std::invalid_argument("invalid dense22 raw partner");
        if (!packed_c_.data()) packed_c_.allocate(size_t(n_) * tile);
        timing_.start(Stage::pack_c, stream_);
        pack_coefficients<<<dim3((ao_pair + 31) / 32, (aux + 31) / 32, n_),
                              dim3(32, 8), 0, stream_>>>(c_tiles, packed_c_.data(), n_, j);
        checked(GPU_RUNTIME(GetLastError)());
        timing_.stop(stream_);
        add_partner(j, x_tiles, packed_c_.data());
    }

    void finish(double* out_tiles) {
        if (!out_tiles) throw std::invalid_argument("invalid dense22 output");
        timing_.start(Stage::scatter, stream_);
        add_result<<<dim3(n_, n_), 192, 0, stream_>>>(sigma_.data(), out_tiles, n_);
        checked(GPU_RUNTIME(GetLastError)());
        timing_.stop(stream_);
        timing_.report(n_, width_);
    }
};

} // namespace gdla::contractions::detail::Pair2D::dense22
