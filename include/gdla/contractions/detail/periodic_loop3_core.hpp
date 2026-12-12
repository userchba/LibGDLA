// Unified 5-topology periodic Loop3 core covering all 18 RI::Label::ab_ab patterns.
#pragma once
#include "periodic_products.hpp"
#include <RI/ri/Label_Tools.h>
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <unordered_map>
#include <valarray>

namespace gdla::contractions::periodic_detail {

// One linked list of indices per output, in first-appearance order.
// The links become the old-to-new permutation as each index is consumed.
class OutputLanes {
    std::vector<std::size_t> heads_, next_;
public:
    explicit OutputLanes(const std::vector<Term>& terms) : next_(terms.size(), terms.size()) {
        std::map<Key, std::size_t> tail;
        for (std::size_t i = 0; i < terms.size();) {
            // In Close22 each output is already one contiguous run.
            const auto first = i++;
            while (i < terms.size() && terms[i].out == terms[first].out) {
                next_[i - 1] = i;
                ++i;
            }
            const auto [it, fresh] = tail.try_emplace(terms[first].out, i - 1);
            if (fresh) heads_.push_back(first);
            else {
                next_[it->second] = first;
                it->second = i - 1;
            }
        }
    }
    const std::vector<std::size_t>& heads() const { return heads_; }
    // Consume each lane in order, dropping exhausted lanes after each round.
    template<class Emit>
    void walk(std::size_t chunk, Emit emit) const {
        auto active = heads_;
        while (!active.empty()) {
            std::size_t kept = 0;
            for (std::size_t i : active) {
                for (std::size_t k = 0; k < chunk && i != next_.size(); ++k) {
                    const auto current = i;
                    i = next_[current];
                    emit(current);
                }
                if (i != next_.size()) active[kept++] = i;
            }
            active.resize(kept);
        }
    }
    void apply(std::vector<Term>& terms, std::size_t chunk) {
        std::size_t pos = 0;
        walk(chunk, [&](std::size_t i) { next_[i] = pos++; });
        for (std::size_t i = 0; i < terms.size(); ++i) {
            while (next_[i] != i) {
                const auto j = next_[i];
                std::swap(terms[i], terms[j]);
                std::swap(next_[i], next_[j]);
            }
        }
    }
};

inline void interleave_outputs(std::vector<Term>& terms) {
    OutputLanes(terms).apply(terms, 1);
}

// Zero identifies the unmodified term stream. It is never a lane width.
inline constexpr int close22_walk_order = 0;

// Close22 has one W per output. A wider turn can save repeated transfers
// of a remote W, at the expense of C/X reuse and independent output tiles.
// Score exactly the same owner slices and remote references as run_batch.
template<class T, class OpShape>
std::size_t close22_chunk_for(const std::vector<Term>& terms, const OutputLanes& lanes,
                              const std::array<const Store<T>*, 3>& ops,
                              const std::array<OpShape, 3>& op_shapes,
                              int owner, std::size_t batches, std::size_t team) {
    if (batches < 2 || terms.size() <= batches) return 1;
    const bool remote_w = std::any_of(lanes.heads().begin(), lanes.heads().end(),
        [&](std::size_t i) { return ops[1]->owner.at(terms[i].out) != owner; });
    // In Close22 each W forms one run with distinct X and C keys. If all
    // runs start on panel boundaries, walk order has no X/C reuse. Keep
    // the local-W fast path for aligned panels (including MgO k444).
    if (!remote_w && terms.size() % batches == 0) {
        const std::size_t panel = terms.size() / batches;
        if (std::all_of(lanes.heads().begin(), lanes.heads().end(),
                        [&](std::size_t i) { return i % panel == 0; })) return 1;
    }

    // Resolve ownership and dimensions only once per distinct operand.
    // The last panel stamp deduplicates a tile without a per-batch allocation.
    struct Ref { std::size_t stamp = 0; int elements = 0; };
    struct Hash {
        std::size_t operator()(const Key& k) const noexcept {
            std::size_t h = 0;
            for (int x : k) h = h * 1000003u + static_cast<unsigned>(x);
            return h;
        }
    };
    std::array<std::unordered_map<Key, Ref, Hash>, 3> refs;
    std::size_t stamp = 0;
    std::size_t best = 1, required = 0;
    std::uint64_t best_elements = 0;
    for (int chunk : {1, 2, 4, close22_walk_order}) {
        if (!remote_w && (chunk == 2 || chunk == 4)) continue;
        EvenSplit split(terms.size(), batches);
        std::size_t pos = 0, end = 0, eligible = 0;
        std::uint64_t elements = 0;
        std::size_t outputs = 0;
        auto score = [&](std::size_t index) {
            if (pos == end) {
                end = split.advance();
                ++stamp;
                outputs = 0;
            }
            const auto& t = terms[index];
            for (int i = 0; i < 3; ++i) {
                const auto& k = t.input[i];
                const auto [it, fresh] = refs[i].try_emplace(k);
                auto& ref = it->second;
                if (fresh && ops[i]->owner.at(k) != owner)
                    ref.elements = count(op_shapes[i](k));
                if (ref.stamp == stamp) continue;
                ref.stamp = stamp;
                elements += ref.elements;
                if (i == 1) ++outputs; // In Close22 the W key is the output key.
            }
            if (++pos == end && outputs >= team) ++eligible;
        };
        if (chunk == close22_walk_order) {
            for (std::size_t i = 0; i < terms.size(); ++i) score(i);
        } else {
            lanes.walk(chunk, score);
        }
        if (chunk == 1) required = eligible;
        if (chunk == 1 || (eligible >= required && elements < best_elements)) {
            best_elements = elements;
            best = chunk;
        }
    }
    return best;
}

template<class T>
std::size_t close22_chunk(const std::vector<Term>& terms, const OutputLanes& lanes,
                          const std::array<const Store<T>*, 5>& data, const Basis& ao,
                          const Basis& aux, int owner, std::size_t batches, std::size_t team) {
    struct FieldShape {
        Field f;
        const Basis* ao;
        const Basis* aux;
        RI::Shape_Vector operator()(const Key& k) const { return shape(f, k, *ao, *aux); }
    };
    const std::array<const Store<T>*, 3> ops{data[X], data[W], data[C]};
    const std::array<FieldShape, 3> shapes{
        FieldShape{X, &ao, &aux},
        FieldShape{W, &ao, &aux},
        FieldShape{C, &ao, &aux},
    };
    return close22_chunk_for(terms, lanes, ops, shapes, owner, batches, team);
}

// Stage-local payload, in elements. Active receives plus idle buffers never
// exceed twice the largest batch seen so far. Only idle buffers can be evicted.
template<class T>
class ReceivePool {
    using Buffer = std::shared_ptr<std::valarray<T>>;
    std::map<std::size_t, std::vector<Buffer>> spare_;
    std::size_t active_ = 0, largest_ = 0, live_ = 0;
public:
    Buffer acquire(std::size_t n) {
        active_ += n;
        largest_ = std::max(largest_, active_);
        auto it = spare_.find(n);
        if (it != spare_.end() && !it->second.empty()) {
            auto buffer = std::move(it->second.back());
            it->second.pop_back();
            return buffer;
        }
        // Evict largest idle tiles first to free space with few releases.
        while (live_ + n > 2 * largest_) {
            auto last = std::prev(spare_.end());
            if (!last->second.empty()) {
                live_ -= last->first;
                last->second.pop_back();
            }
            if (last->second.empty()) spare_.erase(last);
        }
        live_ += n;
        return std::make_shared<std::valarray<T>>(n);
    }
    // Called only after all MPI requests and all worker reads are complete.
    void release(Buffer buffer) {
        const auto n = buffer->size();
        spare_[n].push_back(std::move(buffer));
        active_ -= n;
    }
    std::size_t live_elements() const { return live_; }
};

using Pattern = RI::Label::ab_ab;
using Link = RI::Label::ab;
using Dims3 = std::array<Basis, 3>;

inline std::array<Link, 2> loop3_links(Pattern label) {
    const int a = RI::Label_Tools::get_unused_a(label);
    const int b = RI::Label_Tools::get_unused_b(label);
    std::array<int, 2> l{}, r{};
    for (int k = 0, i = 0, j = 0; k < 3; ++k) {
        if (k != a) l[i++] = k;
        if (k != b) r[j++] = k;
    }
    if (int(label) % 2) std::swap(r[0], r[1]);
    return {RI::Label::array_ab[2 + 3 * l[0] + r[0]],
            RI::Label::array_ab[2 + 3 * l[1] + r[1]]};
}

enum class Loop3Topology { Pair11, Close12, Close21, Close22, Crossed };

struct CanonicalPattern {
    Pattern label;
    Loop3Topology topology;
    Link link_w;
    Link link_g;
    int axis_a;
    int axis_b;
    int unused_a;
    int unused_b;
    bool exchange;
};

inline CanonicalPattern canonicalize(Pattern label) {
    const auto e = loop3_links(label);
    int x = RI::Label_Tools::get_a(e[0]);
    int y = RI::Label_Tools::get_b(e[0]);
    int z = RI::Label_Tools::get_a(e[1]);
    int t = RI::Label_Tools::get_b(e[1]);
    const bool exchange = (y == 2 && z != 2);
    const Link link_w = exchange ? e[1] : e[0];
    const Link link_g = exchange ? e[0] : e[1];
    if (exchange) {
        std::swap(x, z);
        std::swap(y, t);
    }
    const bool crossed = (y == 2);
    const int axis_a = crossed ? (1 - x) : x;
    const int axis_b = crossed ? (1 - t) : y;
    Loop3Topology topo = Loop3Topology::Pair11;
    if (crossed) topo = Loop3Topology::Crossed;
    else if (z == 2 && t == 2) topo = Loop3Topology::Close22;
    else if (z == 2) topo = Loop3Topology::Close21;
    else if (t == 2) topo = Loop3Topology::Close12;
    else topo = Loop3Topology::Pair11;
    return {label, topo, link_w, link_g, axis_a, axis_b,
            RI::Label_Tools::get_unused_a(label),
            RI::Label_Tools::get_unused_b(label), exchange};
}

inline RI::Shape_Vector loop3_tensor_shape(Link role, const Key& k,
                                           const Dims3& left, const Dims3& right) {
    if (role == Link::a) return {left[0].at(k[0]), left[1].at(k[0]), left[2].at(k[1])};
    if (role == Link::b) return {right[0].at(k[0]), right[1].at(k[0]), right[2].at(k[1])};
    const int x = RI::Label_Tools::get_a(role);
    const int y = RI::Label_Tools::get_b(role);
    return {left[x].at(k[0]), right[y].at(k[1])};
}

inline Dims3 permute_dims(const Dims3& d, int axis) {
    return axis == 0 ? d : Dims3{d[1], d[0], d[2]};
}

template<class T>
RI::Tensor<T> swap01_tile(const RI::Tensor<T>& src) {
    const std::size_t d0 = src.shape[0], d1 = src.shape[1], d2 = src.shape[2];
    RI::Tensor<T> dst({d1, d0, d2});
    const T* s = src.ptr();
    T* d = dst.ptr();
    for (std::size_t i = 0; i < d0; ++i)
        for (std::size_t j = 0; j < d1; ++j)
            std::copy_n(s + (i * d1 + j) * d2, d2, d + (j * d0 + i) * d2);
    return dst;
}

template<class T>
Store<T> swap01_store(const Store<T>& src) {
    Store<T> out;
    out.owner = src.owner;
    for (const auto& [k, t] : src.local) out.local.emplace(k, swap01_tile(t));
    return out;
}

enum class Loop3Stage {
    LeftCG,
    RightCG,
    Pair11,
    Close22,
    Close21,
    Close12,
    Close11,
    CloseCrossed
};

// Generalized sparse join supporting distinct left (A) and right (B) 3-index tensors
// and all 5 canonical topologies (8 stages).
template<class Emit>
void visit_loop3(Loop3Stage stage,
                 const Directory& a_dir,
                 const Directory& b_dir,
                 const Directory& w_dir,
                 const Directory& g_dir,
                 const Directory& tmp_dir,
                 const Directory& tmp2_dir,
                 Cell period,
                 Emit emit) {
    if (stage == Loop3Stage::CloseCrossed) {
        for (const auto& [x, owner] : tmp_dir) {
            const Key y = key(x[1], x[0], displacement({}, {}, cell(x), period));
            if (tmp2_dir.count(y)) emit(Term{x, {x, y, {}}});
        }
        return;
    }
    std::map<int, std::vector<Key>> by_atom;
    if (stage == Loop3Stage::LeftCG) {
        for (const auto& [g, owner] : g_dir) by_atom[g[0]].push_back(g);
        for (const auto& [a, owner] : a_dir)
            for (const auto& g : by_atom[a[1]]) {
                const auto r = displacement(cell(a), cell(g), {}, period);
                emit(Term{key(a[0], g[1], r), {a, g, {}}});
            }
        return;
    }
    if (stage == Loop3Stage::RightCG) {
        // RightCG joins B(B, J, R_BJ) with M(A, J, R_AJ) -> Y(B, A, R_BJ - R_AJ).
        for (const auto& [g, owner] : g_dir) by_atom[g[1]].push_back(g);
        for (const auto& [b, owner] : b_dir)
            for (const auto& g : by_atom[b[1]]) {
                const auto r = displacement(cell(b), {}, cell(g), period);
                emit(Term{key(b[0], g[0], r), {b, g, {}}});
            }
        return;
    }
    if (stage == Loop3Stage::Close11) {
        for (const auto& [b, owner] : b_dir) by_atom[b[0]].push_back(b);
        for (const auto& [h, owner] : tmp_dir)
            for (const auto& b : by_atom[h[1]])
                emit(Term{key(h[0], b[1], displacement(cell(h), cell(b), {}, period)), {h, b, {}}});
        return;
    }
    if (stage == Loop3Stage::Pair11) {
        for (const auto& [a, owner] : a_dir) by_atom[a[0]].push_back(a);
        for (const auto& [w, owner] : w_dir) {
            if (!g_dir.count(w)) continue;
            for (const auto& a : by_atom[w[0]])
                emit(Term{key(a[1], w[1], displacement(cell(w), {}, cell(a), period)), {a, w, w}});
        }
        return;
    }
    const bool reverse = (stage == Loop3Stage::Close12);
    const Directory& c_dir = reverse ? a_dir : b_dir;
    for (const auto& [c, owner] : c_dir) by_atom[c[0]].push_back(c);
    for (const auto& [w, owner] : w_dir) {
        for (const auto& c : by_atom[w[reverse ? 0 : 1]]) {
            Key x, out;
            if (stage == Loop3Stage::Close22) {
                x = key(w[0], c[1], displacement(cell(w), cell(c), {}, period));
                out = w;
            } else if (reverse) {
                x = key(w[1], w[0], displacement({}, {}, cell(w), period));
                out = key(c[1], w[1], displacement(cell(w), {}, cell(c), period));
            } else {
                x = w;
                out = key(w[0], c[1], displacement(cell(w), cell(c), {}, period));
            }
            if (tmp_dir.count(x)) emit(Term{out, {x, w, c}});
        }
    }
}

template<class T>
void product_loop3(ProductScratch<T>& scratch, Loop3Stage stage, const Key& w_key,
                   const RI::Tensor<T>& a, const RI::Tensor<T>& b,
                   const RI::Tensor<T>* third, RI::Tensor<T>& out) {
    if (stage == Loop3Stage::CloseCrossed) {
        // X is (u, p, s), Y is (v, s, p), out is (u, v).
        const std::size_t u = a.shape[0], p = a.shape[1], s = a.shape[2];
        const std::size_t v = b.shape[0];
        scratch.packed.resize(v * p * s);
        const T* y = b.ptr();
        T* yt = scratch.packed.data();
        for (std::size_t h = 0; h < v; ++h)
            for (std::size_t f = 0; f < p; ++f)
                for (std::size_t q = 0; q < s; ++q)
                    yt[(h * p + f) * s + q] = y[(h * s + q) * p + f];
        gemm(false, true, int(u), int(v), int(p * s), a.ptr(), yt, out.ptr(), true);
        return;
    }
    Stage mapped = Stage::LeftCG;
    switch (stage) {
    case Loop3Stage::LeftCG: mapped = Stage::LeftCG; break;
    case Loop3Stage::RightCG: mapped = Stage::RightCG; break;
    case Loop3Stage::Pair11: mapped = Stage::Pair11; break;
    case Loop3Stage::Close22: mapped = Stage::Close22; break;
    case Loop3Stage::Close21: mapped = Stage::Close21; break;
    case Loop3Stage::Close12: mapped = Stage::Close12; break;
    case Loop3Stage::Close11: mapped = Stage::Close11; break;
    case Loop3Stage::CloseCrossed: break;
    }
    product(scratch, mapped, w_key, a, b, third, out);
}

} // namespace gdla::contractions::periodic_detail
