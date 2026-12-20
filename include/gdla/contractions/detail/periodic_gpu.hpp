// Batched GEMM launcher on a DDLA GPU queue.
#pragma once
#include "periodic_products.hpp"
#include "periodic_gpu_context.hpp"
#include <ddla/ddla_vector.h>
#include <algorithm>
#include <utility>

namespace gdla::contractions::periodic_detail {
namespace gpu = detail::GPU_Backend;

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
    gpu::Queue queue_;
    PinnedHostBuffer<T*> pointers_;
    PinnedHostBuffer<int> sizes_;
    ddla::vector<T*> device_ptrs_;
    ddla::vector<int> device_sizes_;
    std::size_t entries_=0, used_=0;
    bool transpose_a_=false,transpose_b_=false, uniform_=true;
    double flops_=0;
public:
    explicit BatchGemm(gpu::Queue q)
        : queue_(q),pointers_(q),sizes_(q),device_ptrs_(q),device_sizes_(q) {}
    void prepare(std::size_t n,bool ta=false,bool tb=false) {
        entries_=n; used_=0; transpose_a_=ta; transpose_b_=tb; uniform_=true; flops_=0;
        pointers_.resize(3*n);
        // MAGMA's batched dimension arrays have a spare sentinel slot.
        sizes_.assign(6*(n+1),0);
    }
    // FLOPs of the entries added since prepare (8 per complex multiply-add);
    // reset on read.
    double take_flops() noexcept { const double v=flops_; flops_=0; return v; }
    void add(int m,int n,int k,T* a,T* b,T* c,int stride_b=0) {
        auto i=used_++;
        flops_+=(std::is_floating_point_v<T> ? 2. : 8.)*double(m)*double(n)*double(k);
        const std::array<int,6> sizes{n,m,k,stride_b ? stride_b : (transpose_b_?k:n),transpose_a_?m:k,n};
        for (std::size_t s=0;s<sizes.size();++s) {
            auto offset=s*(entries_+1);
            sizes_[offset+i]=sizes[s];
            uniform_=uniform_ && sizes_[offset]==sizes[s];
        }
        pointers_[i]=b; pointers_[entries_+i]=a; pointers_[2*entries_+i]=c;
    }
    void launch(T beta=T(0)) {
        if (!entries_) return;
        if (used_!=entries_) throw std::logic_error("Incomplete periodic GEMM batch");
        device_ptrs_.resize(pointers_.size());
        gpu::upload(pointers_.size(),pointers_.data(),device_ptrs_.data(),queue_);
        auto a=device_ptrs_.data(),b=a+entries_,c=b+entries_;
        char ta=transpose_b_?'T':'N',tb=transpose_a_?'T':'N';
        auto stride=entries_+1;
        if (uniform_) {
            ddla::gemmBatched(queue_,ta,tb,sizes_[0],sizes_[stride],sizes_[2*stride],
                              T(1),a,sizes_[3*stride],b,sizes_[4*stride],beta,c,sizes_[5*stride],int(entries_));
        } else {
            device_sizes_.resize(sizes_.size());
            gpu::upload(sizes_.size(),sizes_.data(),device_sizes_.data(),queue_);
            auto d=device_sizes_.data();
            ddla::gemmVbatched(queue_,ta,tb,d,d+stride,d+2*stride,T(1),a,d+3*stride,
                               b,d+4*stride,beta,c,d+5*stride,int(entries_));
        }
    }
};

struct Operands {
    std::array<Field,3> field;
    int count;
};
inline Operands operands(Stage stage) {
    switch (stage) {
    case Stage::LeftCG: case Stage::RightCG: return {{C,G,G},2};
    case Stage::Pair11: return {{C,W,G},3};
    case Stage::Close11: return {{H,C,C},2};
    default: return {{X,W,C},3};
    }
}

} // namespace gdla::contractions::periodic_detail
