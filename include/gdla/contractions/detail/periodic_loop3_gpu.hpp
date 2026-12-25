// Device-resident 5-topology engine for all 18 periodic Loop3 contractions.
#pragma once
#include "periodic_loop3_core.hpp"
#include <ddla/ddla_config.h>
#include <gdla/gdla_config.h>
#if DDLA_HAS_GPU
#include "periodic_gpu.hpp"
#include "periodic_ccl.hpp"
#include "periodic_chi_copy.hpp"
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace gdla::contractions::periodic_detail {

struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept {
        std::size_t h = 14695981039346656037ULL;
        for (int v : k) {
            h ^= static_cast<std::size_t>(static_cast<unsigned int>(v))
                 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct PanelGroup {
    Key out;
    std::uint32_t begin;
    std::uint32_t end;
};

struct FlatPanel {
    std::vector<PanelGroup> groups;
    std::size_t jobs = 0;
};

// Single-layout raw device arena with lazy on-device 3D layout packing.
// Layout 0: (d0, d1, d2) - raw axis=0, Close21/12 axis=1
// Layout 1: (d2, d0, d1) - Close22 axis=0
// Layout 2: (d1, d0, d2) - Close21/12 axis=0, raw axis=1
// Layout 3: (d2, d1, d0) - Close22 axis=1
template<class T>
struct Loop3Arena {
    struct Block {
        std::size_t offset;
        RI::Shape_Vector dims;
        RI::Shape_Vector dims_swapped;
        int size;
    };
    struct View {
        T* ptr;
        const RI::Shape_Vector& shape;
        double* real=nullptr;
        double* swapped=nullptr;
    };

    ddla::vector<T> values;
    std::unique_ptr<ddla::vector<double>> real_values; // Verified real C in FP64.
    // Real C or W converted in place: a tile holds its FP64 values, followed
    // for C by the same values as [aux,partner AO,local AO].
    bool split=false;
    // Compact CWCG permutes a complex C in place.
    int compact_layout = 0;
    std::set<Key> direct;
    std::array<ddla::vector<T>, 3> extra_layouts;
    std::array<bool, 3> has_layout{false, false, false};
    std::map<Key, Block> blocks;
    std::unordered_map<Key, const Block*, KeyHash> index;
    std::size_t length = 0;

    explicit Loop3Arena(gpu::Queue q)
        : values(q), extra_layouts{ddla::vector<T>(q), ddla::vector<T>(q), ddla::vector<T>(q)} {}

    void add(const Key& k, RI::Shape_Vector dims) {
        const int n = count(dims);
        if (std::size_t(n) > values.max_size() - length)
            throw std::length_error("Resident Loop3 arena exceeds addressable storage");
        RI::Shape_Vector swapped = dims;
        if (swapped.size() == 3) std::swap(swapped[0], swapped[1]);
        auto [it, inserted] = blocks.emplace(k, Block{length, std::move(dims), std::move(swapped), n});
        index[k] = &it->second;
        length += std::size_t(n);
    }

    static int required_layout(int axis, Loop3Stage stage, bool is_3d) {
        if (!is_3d) return 0;
        if (stage == Loop3Stage::Close22) return axis == 0 ? 1 : 3;
        if (stage == Loop3Stage::Close21 || stage == Loop3Stage::Close12) return axis == 0 ? 2 : 0;
        return axis == 0 ? 0 : 2;
    }

    void ensure_layout(int layout_id, ddla::vector<ChiCopy>& copy_buf) {
        if (layout_id == 0 || has_layout[layout_id - 1]) return;
        auto& dst_vec = extra_layouts[layout_id - 1];
        dst_vec.resize(length);
        if (length == 0) {
            has_layout[layout_id - 1] = true;
            return;
        }
#if GDLA_HAS_CHI0_KERNELS
        std::vector<ChiCopy> host_copies;
        host_copies.reserve(blocks.size());
        std::size_t largest = 0;
        for (const auto& [k, b] : blocks) {
            const std::size_t d0 = b.dims[0], d1 = b.dims[1], d2 = b.dims[2];
            largest = std::max(largest, std::size_t(b.size));
            ChiCopy c{};
            c.source = values.data() + b.offset;
            c.target = dst_vec.data() + b.offset;
            c.source_stride[0] = d1 * d2;
            c.source_stride[1] = d2;
            c.source_stride[2] = 1;
            if (layout_id == 1) {
                // (d0, d1, d2) -> (d2, d0, d1)
                c.target_stride[0] = d1;
                c.target_stride[1] = 1;
                c.target_stride[2] = d0 * d1;
            } else if (layout_id == 2) {
                // (d0, d1, d2) -> (d1, d0, d2)
                c.target_stride[0] = d2;
                c.target_stride[1] = d0 * d2;
                c.target_stride[2] = 1;
            } else {
                // (d0, d1, d2) -> (d2, d1, d0)
                c.target_stride[0] = 1;
                c.target_stride[1] = d0;
                c.target_stride[2] = d1 * d0;
            }
            c.extent[0] = int(d0);
            c.extent[1] = int(d1);
            c.extent[2] = int(d2);
            host_copies.push_back(c);
        }
        copy_buf.resize(host_copies.size());
        gpu::upload(host_copies.size(), host_copies.data(), copy_buf.data(), values.handle());
        copy_chi_tiles(ddla::ddlaGetStream(values.handle()), copy_buf.data(),
                       host_copies.size(), largest, sizeof(T));
        gpu::sync(values.handle());
#else
        std::vector<T> host_src(length), host_dst(length);
        gpu::download(length, values.data(), host_src.data(), values.handle());
        gpu::sync(values.handle());
        for (const auto& [k, b] : blocks) {
            const std::size_t d0 = b.dims[0], d1 = b.dims[1], d2 = b.dims[2];
            const T* s = host_src.data() + b.offset;
            T* d = host_dst.data() + b.offset;
            if (layout_id == 1) {
                for (std::size_t c = 0; c < d2; ++c)
                    for (std::size_t a = 0; a < d0; ++a)
                        for (std::size_t f = 0; f < d1; ++f)
                            d[(c * d0 + a) * d1 + f] = s[(a * d1 + f) * d2 + c];
            } else if (layout_id == 2) {
                for (std::size_t f = 0; f < d1; ++f)
                    for (std::size_t a = 0; a < d0; ++a)
                        std::copy_n(s + (a * d1 + f) * d2, d2, d + (f * d0 + a) * d2);
            } else {
                for (std::size_t c = 0; c < d2; ++c)
                    for (std::size_t f = 0; f < d1; ++f)
                        for (std::size_t a = 0; a < d0; ++a)
                            d[(c * d1 + f) * d0 + a] = s[(a * d1 + f) * d2 + c];
            }
        }
        gpu::upload(length, host_dst.data(), dst_vec.data(), values.handle());
        gpu::sync(values.handle());
#endif
        has_layout[layout_id - 1] = true;
    }

    View view(const Key& k, int axis = 0, int layout_id = 0) const {
        const auto& b = *index.at(k);
        if (real_values) return {nullptr,b.dims,real_values->data()+b.offset};
        if (split) {
            auto* real = reinterpret_cast<double*>(const_cast<T*>(values.data()) + b.offset);
            return {nullptr, b.dims, real, real + b.size};
        }
        T* base = layout_id == 0
            ? const_cast<T*>(values.data())
            : const_cast<T*>(extra_layouts[layout_id - 1].data());
        return {base + b.offset, axis == 1 ? b.dims_swapped : b.dims};
    }

    std::vector<T> download() const {
        std::vector<T> host(length);
        if (length) {
            gpu::download(length, values.data(), host.data(), values.handle());
            gpu::sync(values.handle());
        }
        return host;
    }
};

template<class T>
class PeriodicLoop3Device {
    struct PanelSlot {
        gpu::Queue queue;
        ddla::vector<T> tmp, partials;
        ddla::vector<ChiCopy> copy_buf;
        PinnedHostBuffer<ChiCopy> host_copies;
        BatchGemm<T> first, second, reduce;
        ddla::ddlaEvent_t done = nullptr;
        bool in_flight = false;

        explicit PanelSlot(gpu::Queue q)
            : queue(q), tmp(q), partials(q), copy_buf(q), host_copies(q),
              first(q), second(q), reduce(q) {
            ddla::DDLA_CHECK(ddla::ddlaEventCreate(queue, &done));
        }
        PanelSlot(const PanelSlot&) = delete;
        PanelSlot& operator=(const PanelSlot&) = delete;
        ~PanelSlot() {
            if (done) {
                if (in_flight) ddla::ddlaEventSynchronize(queue, done);
                ddla::ddlaEventDestroy(queue, done);
            }
        }

        void wait() {
            if (in_flight) {
                ddla::DDLA_CHECK(ddla::ddlaEventSynchronize(queue, done));
                in_flight = false;
            }
        }
        void wait_nothrow() noexcept {
            if (in_flight) {
                ddla::ddlaEventSynchronize(queue, done);
                in_flight = false;
            }
        }
        void record() {
            ddla::DDLA_CHECK(ddla::ddlaEventRecord(queue, done));
            in_flight = true;
        }
    };

    std::shared_ptr<gpu::Context> context_;
    gpu::Queue queue_;
    std::array<std::unique_ptr<PanelSlot>, 2> slots_;
    std::size_t slot_idx_ = 0;
    ddla::vector<T> ones_;
    PinnedHostBuffer<T> ones_host_;
    PinnedHostBuffer<T> upload_stage_;
    ddla::vector<ChiCopy> layout_copy_buf_;
    std::unordered_map<Key, std::size_t, KeyHash> wx_offsets_;

    PanelSlot& acquire_slot() {
        auto& slot = slots_[slot_idx_];
        slot_idx_ ^= 1;
        if (!slot) slot = std::make_unique<PanelSlot>(queue_);
        slot->wait();
        return *slot;
    }

    void ensure_ones(std::size_t longest) {
        if (ones_.size() >= longest) return;
        // Wait for all in-flight slots before reallocating shared ones_ device buffer.
        for (auto& s : slots_) if (s) s->wait();
        ones_host_.assign(longest, T(1));
        ones_.resize(longest);
        gpu::upload(longest, ones_host_.data(), ones_.data(), queue_);
    }

    template<class ForEachGroup, class Input, class Output>
    void products_impl(Loop3Stage stage, std::size_t num_groups, std::size_t jobs,
                       ForEachGroup&& for_each_group, Input&& view, Output&& output) {
        if (!jobs) return;
        auto& slot = acquire_slot();

        if (stage == Loop3Stage::CloseCrossed) {
            std::size_t ntemp = 0;
            std::size_t largest = 0;
            for_each_group([&](const Key&, std::size_t, auto&& for_each_term) {
                for_each_term([&](const Term* t) {
                    const auto b = view(1, t->input[1]);
                    const std::size_t v = b.shape[0], s = b.shape[1], p = b.shape[2];
                    const std::size_t sz = v * p * s;
                    largest = std::max(largest, sz);
                    ntemp += sz;
                });
            });
            slot.tmp.resize(ntemp);
            slot.host_copies.resize(jobs);
            slot.first.prepare(jobs, false, true);
            std::size_t ti = 0, ci = 0;
            for_each_group([&](const Key& k, std::size_t, auto&& for_each_term) {
                const auto target = output(k);
                for_each_term([&](const Term* t) {
                    const auto a = view(0, t->input[0]);
                    const auto b = view(1, t->input[1]);
                    const std::size_t u = a.shape[0], p = a.shape[1], s = a.shape[2];
                    const std::size_t v = b.shape[0];
                    T* yt = slot.tmp.data() + ti;
                    ChiCopy c{};
                    c.source = b.ptr;
                    c.target = yt;
                    // Y(v, s, p) -> Yt(v, p, s)
                    c.source_stride[0] = s * p;
                    c.source_stride[1] = 1;
                    c.source_stride[2] = p;
                    c.target_stride[0] = p * s;
                    c.target_stride[1] = s;
                    c.target_stride[2] = 1;
                    c.extent[0] = int(v);
                    c.extent[1] = int(p);
                    c.extent[2] = int(s);
                    slot.host_copies[ci++] = c;
                    slot.first.add(int(u), int(v), int(p * s), a.ptr, yt, target.ptr);
                    ti += v * p * s;
                });
            });
#if GDLA_HAS_CHI0_KERNELS
            slot.copy_buf.resize(jobs);
            gpu::upload(jobs, slot.host_copies.data(), slot.copy_buf.data(), queue_);
            copy_chi_tiles(ddla::ddlaGetStream(queue_), slot.copy_buf.data(),
                           jobs, largest, sizeof(T));
#else
            throw std::runtime_error("CloseCrossed on GPU requires GDLA_HAS_CHI0_KERNELS");
#endif
            slot.first.launch(T(1));
            slot.record();
            return;
        }

        const bool three_op = operands(stage).count==3;
        const bool pair = (stage == Loop3Stage::Pair11);
        const bool reverse = (stage == Loop3Stage::Close12);
        const bool share_wx = (stage == Loop3Stage::Close21 || reverse);
        if (share_wx) wx_offsets_.clear();
        std::size_t ntemp = 0, npartial = 0, longest = 0;
        for_each_group([&](const Key& k, std::size_t nterms, auto&& for_each_term) {
            longest = std::max(longest, nterms);
            npartial += nterms * std::size_t(count(output(k).shape));
            if (three_op) {
                for_each_term([&](const Term* t) {
                    if (share_wx && !wx_offsets_.try_emplace(t->input[1], ntemp).second) return;
                    const auto& a = view(0, t->input[0]).shape;
                    const auto& b = view(1, t->input[1]).shape;
                    ntemp += a[1] * a[2] * b[reverse ? 0 : 1];
                });
            }
        });
        slot.tmp.resize(ntemp);
        slot.partials.resize(npartial);
        ensure_ones(longest);
        slot.first.prepare(share_wx ? wx_offsets_.size() : jobs, three_op,
                           reverse || stage == Loop3Stage::RightCG);
        if (three_op) slot.second.prepare(jobs, pair || reverse, reverse);
        slot.reduce.prepare(num_groups);
        std::size_t ti = 0, pi = 0;
        for_each_group([&](const Key& k, std::size_t nterms, auto&& for_each_term) {
            const auto target = output(k);
            const auto& out = target.shape;
            const int elements = count(out);
            slot.reduce.add(1, elements, int(nterms), ones_.data(), slot.partials.data() + pi, target.ptr);
            for_each_term([&](const Term* t) {
                const auto a = view(0, t->input[0]);
                const auto b = view(1, t->input[1]);
                T* partial = slot.partials.data() + pi;
                if (stage == Loop3Stage::Close11) {
                    slot.first.add(int(out[0]), int(out[1]), int(a.shape[1] * a.shape[2]), a.ptr, b.ptr, partial);
                } else if (!three_op) {
                    slot.first.add(int(a.shape[0] * a.shape[1]), int(out[2]), int(a.shape[2]), a.ptr, b.ptr, partial);
                } else {
                    const auto c = view(2, t->input[2]);
                    const auto p = a.shape[1], j = a.shape[2], v = b.shape[reverse ? 0 : 1];
                    const auto offset = share_wx ? wx_offsets_.at(t->input[1]) : ti;
                    T* tmp = slot.tmp.data() + offset;
                    if (offset == ti) {
                        slot.first.add(int(p * j), int(v), int(a.shape[0]), a.ptr, b.ptr, tmp);
                        ti += p * j * v;
                    }
                    if (pair) slot.second.add(int(j * v), int(c.shape[1]), int(p), tmp, c.ptr, partial);
                    else if (reverse) slot.second.add(int(out[0]), int(p), int(j * v), c.ptr, tmp, partial);
                    else slot.second.add(int(p), int(out[1]), int(j * v), tmp, c.ptr, partial);
                }
                pi += std::size_t(elements);
            });
        });
        slot.first.launch();
        if (three_op) slot.second.launch();
        slot.reduce.launch(T(1));
        slot.record();
    }
public:
    using View = typename Loop3Arena<T>::View;
    gpu::Queue queue() const { return queue_; }
    ddla::vector<ChiCopy>& copy_buffer() { return layout_copy_buf_; }

    explicit PeriodicLoop3Device(std::shared_ptr<gpu::Context> context)
        : context_(std::move(context)), queue_(context_->queue()),
          ones_(queue_), ones_host_(queue_), upload_stage_(queue_), layout_copy_buf_(queue_) {}

    void sync() {
        for (auto& s : slots_) if (s) s->wait();
        slot_idx_ = 0;
        gpu::sync(queue_);
    }

    void sync_nothrow() noexcept {
        for (auto& s : slots_) if (s) s->wait_nothrow();
        slot_idx_ = 0;
        try { gpu::sync(queue_); } catch (...) {}
    }

    void upload(const std::vector<T>& host, ddla::vector<T>& device) {
        device.resize(host.size());
        if (!host.empty()) gpu::upload(host.size(), host.data(), device.data(), queue_);
    }

    // Upload a local tile map into arena->values in bounded 64 MiB pinned chunks,
    // avoiding a full zero-initialized pageable host mirror and enabling async DMA.
    void upload_arena(Loop3Arena<T>& arena, const std::map<Key, RI::Tensor<T>>& local) {
        if (arena.length > arena.values.capacity() && arena.values.capacity())
            arena.values.reset();
        arena.values.resize(arena.length);
        if (!arena.length) return;
        struct Item { const T* src; std::size_t offset; int size; };
        std::vector<Item> items;
        items.reserve(arena.blocks.size());
        std::size_t largest = 0;
        for (const auto& [k, b] : arena.blocks) {
            items.push_back({local.at(k).ptr(), b.offset, b.size});
            largest = std::max(largest, std::size_t(b.size));
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.offset < b.offset;
        });
        const std::size_t chunk_cap = std::min(arena.length,
            std::max<std::size_t>((64u << 20) / sizeof(T), largest));
        upload_stage_.resize(chunk_cap);
        for (std::size_t pos = 0; pos < items.size();) {
            const std::size_t base_off = items[pos].offset;
            std::size_t end = pos;
            std::size_t words = 0;
            while (end < items.size() &&
                   (end == pos || (items[end].offset == base_off + words &&
                                   words + std::size_t(items[end].size) <= chunk_cap))) {
                words += std::size_t(items[end].size);
                ++end;
            }
            const std::size_t count_items = end - pos;
            parallel_tiles(count_items, [&](std::size_t i) {
                const auto& it = items[pos + i];
                std::copy_n(it.src, it.size, upload_stage_.data() + (it.offset - base_off));
            });
            gpu::upload(words, upload_stage_.data(), arena.values.data() + base_off, queue_);
            gpu::sync(queue_);
            pos = end;
        }
    }

    // Fast path for pre-grouped FlatPanel (zero per-panel std::map allocation).
    template<class Input, class Output>
    void products_flat(Loop3Stage stage, const std::vector<Term>& work, const FlatPanel& panel,
                       Input view, Output output) {
        products_impl(stage, panel.groups.size(), panel.jobs,
                      [&](auto&& group_fn) {
                          for (const auto& g : panel.groups) {
                              group_fn(g.out, std::size_t(g.end - g.begin), [&](auto&& term_fn) {
                                  for (std::uint32_t idx = g.begin; idx < g.end; ++idx)
                                      term_fn(&work[idx]);
                              });
                          }
                      },
                      view, output);
    }

    // Streaming fallback path accepting std::map-grouped panel.
    template<class Input, class Output>
    void products(Loop3Stage stage, const std::map<Key, std::vector<const Term*>>& groups,
                  std::size_t jobs, Input view, Output output) {
        products_impl(stage, groups.size(), jobs,
                      [&](auto&& group_fn) {
                          // C++17 OpenMP frontends cannot capture a structured binding.
                          for (const auto& group : groups) {
                              group_fn(group.first, group.second.size(), [&](auto&& term_fn) {
                                  for (const Term* t : group.second) term_fn(t);
                              });
                          }
                      },
                      view, output);
    }
};

template<class T>
class PeriodicLoop3Transport {
    using PeerKeys = std::map<int, std::set<Key>>;
    gpu::Queue queue_;
    std::unique_ptr<PeriodicCCL, decltype(&destroy_periodic_ccl)> ccl_{nullptr, &destroy_periodic_ccl};
    MPI_Comm comm_;
    int rank_, ranks_;

    void exchange_packets(const std::vector<unsigned long long>& all_sizes,
                          const std::vector<std::size_t>& send_offsets,
                          const std::vector<std::size_t>& recv_offsets,
                          const ddla::vector<T>& outgoing, ddla::vector<T>& incoming, Verdict& verdict) {
        int rows, cols, row, col;
        ddla::ddlaGetGridDims(queue_, rows, cols);
        ddla::ddlaGetGridCoords(queue_, row, col);
        const auto limit = std::size_t(INT_MAX / rows);
        const auto at = [&](int source, int dest) { return all_sizes[std::size_t(source) * ranks_ + dest]; };
        ddla::vector<T> send_scratch(queue_), recv_scratch(queue_);
        for (int dr = 0; dr < rows; ++dr) for (int dc = 0; dc < cols; ++dc) {
            if (dr == 0 && dc == 0) continue;
            std::size_t width = 0;
            for (int source = 0; source < ranks_; ++source) {
                int sr, sc;
                ddla::ddlaRankToRc(queue_, source, sr, sc);
                const int dest = ddla::ddlaRcToRank(queue_, (sr + dr) % rows, (sc + dc) % cols);
                width = std::max(width, std::size_t(at(source, dest)));
            }
            if (!width) continue;
            const int send_peer = ddla::ddlaRcToRank(queue_, (row + dr) % rows, (col + dc) % cols);
            const int recv_peer = ddla::ddlaRcToRank(queue_, (row + rows - dr) % rows, (col + cols - dc) % cols);
            const std::size_t send_size = at(rank_, send_peer), recv_size = at(recv_peer, rank_);
            for (std::size_t offset = 0; offset < width;) {
                const int n = int(std::min(limit, width - offset));
                const auto ns = offset < send_size ? std::min<std::size_t>(n, send_size - offset) : 0;
                const auto nr = offset < recv_size ? std::min<std::size_t>(n, recv_size - offset) : 0;
                const T* send = nullptr;
                T* recv = nullptr;
                std::array<int, ddla::DDLA_DLEN_> a{}, c{};
                verdict.run([&] {
                    if (ns == std::size_t(n)) {
                        send = outgoing.data() + send_offsets[send_peer] + offset;
                    } else {
                        send_scratch.resize(n);
                        if (ns) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_, send_scratch.data(),
                            outgoing.data() + send_offsets[send_peer] + offset, gpu::bytes<T>(ns)));
                        ddla::DDLA_CHECK(ddla::ddlaMemset(queue_, send_scratch.data() + ns, 0, gpu::bytes<T>(n - ns)));
                        send = send_scratch.data();
                    }
                    if (nr == std::size_t(n)) recv = incoming.data() + recv_offsets[recv_peer] + offset;
                    else { recv_scratch.resize(n); recv = recv_scratch.data(); }
                    ddla::DDLA_CHECK(ddla::ddlaDescInit(a.data(), queue_, n * rows, cols, n, 1, 0, 0));
                    ddla::DDLA_CHECK(ddla::ddlaDescInit(c.data(), queue_, n * rows, cols, n, 1, dr, dc));
                });
                verdict.agree();
                verdict.run([&] {
                    ddla::pgeadd<T>(queue_, 'N', 'N', n * rows, cols, T(1), send, 1, 1, a.data(),
                                    T{}, recv, 1, 1, c.data(), recv, 1, 1, c.data());
                    if (nr && nr < std::size_t(n)) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_,
                        incoming.data() + recv_offsets[recv_peer] + offset, recv, gpu::bytes<T>(nr)));
                });
                verdict.agree();
                offset += std::size_t(n);
            }
        }
        verdict.run([&] { gpu::sync(queue_); });
        verdict.agree();
    }
public:
    struct Route {
        PeerKeys send, recv;
        void add(const Key& k, int from, int dest, int rank) {
            if (from == dest) return;
            if (rank == from) send[dest].insert(k);
            if (rank == dest) recv[from].insert(k);
        }
    };

    PeriodicLoop3Transport(gpu::Queue q, MPI_Comm comm, int rank, int ranks)
        : queue_(q), comm_(comm), rank_(rank), ranks_(ranks) {}

    PeriodicCCL* ccl() const noexcept { return ccl_.get(); }
    void initialize(bool force_ccl = false) {
        if (force_ccl || ddla::ddlaGetCommunication(queue_) == ddla::DdlaCommunication::CCL)
            ccl_.reset(create_periodic_ccl(comm_));
    }

    template<class ShapeFn>
    std::unique_ptr<Loop3Arena<T>> exchange(const Route& route, const Loop3Arena<T>& local,
                                            const ShapeFn& shape_fn, Verdict& verdict) {
        std::unique_ptr<Loop3Arena<T>> halo;
        ddla::vector<T> outgoing(queue_);
        std::vector<unsigned long long> sizes, all_sizes;
        std::vector<std::size_t> send_offsets, recv_offsets, recv_sizes;
        verdict.run([&] {
            halo = std::make_unique<Loop3Arena<T>>(queue_);
            if (ranks_ == 1) return;
            sizes.resize(ranks_);
            if (ccl_) recv_sizes.resize(ranks_);
            else all_sizes.resize(std::size_t(ranks_) * ranks_);
            send_offsets.resize(ranks_);
            recv_offsets.resize(ranks_);
            for (const auto& [peer, keys] : route.recv) {
                recv_offsets[peer] = halo->length;
                for (const auto& k : keys) halo->add(k, shape_fn(k));
                if (ccl_) recv_sizes[peer] = halo->length - recv_offsets[peer];
            }
            halo->values.resize(halo->length);
            std::size_t total = 0;
            for (const auto& [peer, keys] : route.send) {
                send_offsets[peer] = total;
                for (const auto& k : keys) {
                    const auto n = std::size_t(local.blocks.at(k).size);
                    if (n > outgoing.max_size() - total)
                        throw std::length_error("Periodic Loop3 send buffer too large");
                    total += n;
                }
                sizes[peer] = total - send_offsets[peer];
            }
            outgoing.resize(total);
            for (const auto& [peer, keys] : route.send) {
                auto offset = send_offsets[peer];
                for (const auto& k : keys) {
                    const auto& b = local.blocks.at(k);
                    const auto n = std::size_t(b.size);
                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_, outgoing.data() + offset,
                                                       local.values.data() + b.offset, gpu::bytes<T>(n)));
                    offset += n;
                }
            }
            gpu::sync(queue_);
        });
        verdict.agree();
        if (ranks_ == 1) return halo;
        if (ccl_) {
            std::vector<PeriodicCCLTransfer> sends, recvs;
            verdict.run([&] {
                sends.reserve(route.send.size());
                for (const auto& [peer, keys] : route.send)
                    if (sizes[peer]) sends.push_back({peer, outgoing.data() + send_offsets[peer],
                                                     gpu::bytes<T>(sizes[peer])});
                recvs.reserve(route.recv.size());
                for (const auto& [peer, keys] : route.recv)
                    if (recv_sizes[peer]) recvs.push_back({peer, halo->values.data() + recv_offsets[peer],
                                                          gpu::bytes<T>(recv_sizes[peer])});
            });
            verdict.agree();
            verdict.run([&] {
                exchange_periodic_ccl(ccl_.get(), ddla::ddlaGetStream(queue_),
                                      sends.data(), sends.size(), recvs.data(), recvs.size());
                gpu::sync(queue_);
            });
            verdict.agree();
            return halo;
        }
        MPI_Allgather(sizes.data(), ranks_, MPI_UNSIGNED_LONG_LONG,
                      all_sizes.data(), ranks_, MPI_UNSIGNED_LONG_LONG, comm_);
        exchange_packets(all_sizes, send_offsets, recv_offsets, outgoing, halo->values, verdict);
        return halo;
    }

    void exchange_buffers(const std::vector<std::size_t>& send_counts,
                          const std::vector<std::size_t>& send_offsets,
                          const ddla::vector<T>& send_buf,
                          const std::vector<std::size_t>& recv_counts,
                          const std::vector<std::size_t>& recv_offsets,
                          ddla::vector<T>& recv_buf,
                          Verdict& verdict) {
        if (ranks_ <= 1) return;
        if (ccl_) {
            std::vector<PeriodicCCLTransfer> sends, recvs;
            verdict.run([&] {
                sends.reserve(ranks_);
                recvs.reserve(ranks_);
                for (int peer = 0; peer < ranks_; ++peer) {
                    if (peer == rank_) continue;
                    if (send_counts[peer])
                        sends.push_back({peer, const_cast<T*>(send_buf.data() + send_offsets[peer]),
                                         gpu::bytes<T>(send_counts[peer])});
                    if (recv_counts[peer])
                        recvs.push_back({peer, recv_buf.data() + recv_offsets[peer],
                                         gpu::bytes<T>(recv_counts[peer])});
                }
            });
            verdict.agree();
            verdict.run([&] {
                if (!sends.empty() || !recvs.empty()) {
                    exchange_periodic_ccl(ccl_.get(), ddla::ddlaGetStream(queue_),
                                          sends.data(), sends.size(), recvs.data(), recvs.size());
                    gpu::sync(queue_);
                }
            });
            verdict.agree();
            return;
        }
        std::vector<unsigned long long> sizes, all_sizes;
        verdict.run([&] {
            sizes.assign(ranks_, 0);
            all_sizes.assign(std::size_t(ranks_) * ranks_, 0);
            for (int peer = 0; peer < ranks_; ++peer)
                if (peer != rank_) sizes[peer] = static_cast<unsigned long long>(send_counts[peer]);
        });
        verdict.agree();
        MPI_Allgather(sizes.data(), ranks_, MPI_UNSIGNED_LONG_LONG,
                      all_sizes.data(), ranks_, MPI_UNSIGNED_LONG_LONG, comm_);
        exchange_packets(all_sizes, send_offsets, recv_offsets, send_buf, recv_buf, verdict);
    }
};

} // namespace gdla::contractions::periodic_detail
#endif
