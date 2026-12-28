// Unified 5-topology periodic Loop3 core covering all 18 RI::Label::ab_ab patterns.
#pragma once
#include "periodic_products.hpp"
#include "periodic_planning.hpp"
#include <RI/ri/Label_Tools.h>
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <unordered_set>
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

// When all remote inputs are available, a larger local panel keeps
// a thread on the same output for multiple products. Keep at least
// 16 panels on the busiest rank before widening. WX panels need the
// shorter window to keep the shared packed products within budget.
inline std::size_t gw_local_panel(Stage stage, std::size_t terms) {
    if (operands(stage).reuse==Reuse::WX) return 128;
    return std::clamp<std::size_t>(terms/16,128,2048);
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
                              int owner, std::size_t batches, std::size_t team, bool paired = false) {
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
    struct Ref { std::size_t stamp = 0; int elements = 0; std::size_t terms = 0; };
    struct Hash {
        std::size_t operator()(const Key& k) const noexcept {
            std::size_t h = 0;
            for (int x : k) h = h * 1000003u + static_cast<unsigned>(x);
            return h;
        }
    };
    std::array<std::unordered_map<Key, Ref, Hash>, 3> refs;
    std::size_t stamp = 0;
    std::size_t best = 1, required = 0, shortest = 0;
    std::uint64_t best_elements = 0;
    for (int chunk : {1, 2, 4, close22_walk_order}) {
        if (!remote_w && (chunk == 2 || chunk == 4)) continue;
        EvenSplit split(terms.size(), batches);
        std::size_t pos = 0, end = 0, eligible = 0, steps = 0;
        std::uint64_t elements = 0;
        std::size_t outputs = 0, longest = 0;
        auto score = [&](std::size_t index) {
            if (pos == end) {
                end = split.advance();
                ++stamp;
                outputs = longest = 0;
            }
            const auto& t = terms[index];
            for (int i = 0; i < 3; ++i) {
                const auto& k = t.input[i];
                const auto [it, fresh] = refs[i].try_emplace(k);
                auto& ref = it->second;
                if (fresh && ops[i]->owner.at(k) != owner)
                    ref.elements = count(op_shapes[i](k));
                const bool seen = ref.stamp == stamp;
                if (i == 1) longest = std::max(longest, ref.terms = seen ? ref.terms + 1 : 1);
                if (seen) continue;
                ref.stamp = stamp;
                elements += ref.elements;
                if (paired && i == 0) elements += ref.elements; // Only X has a second sign.
                if (i == 1) ++outputs; // In Close22 the W key is the output key.
            }
            if (++pos == end && outputs >= team) {
                ++eligible;
                // One thread takes a whole output. Eight outputs of four terms
                // keep seven threads for eight steps, 32 single terms for five.
                steps += (outputs + team - 1) / team * longest;
            }
        };
        if (chunk == close22_walk_order) {
            for (std::size_t i = 0; i < terms.size(); ++i) score(i);
        } else {
            lanes.walk(chunk, score);
        }
        if (chunk == 1) {
            required = eligible;
            shortest = steps;
        }
        if (chunk == 1 || (eligible >= required && steps <= shortest && elements < best_elements)) {
            best_elements = elements;
            best = chunk;
        }
    }
    return best;
}

template<class T>
std::size_t close22_chunk(const std::vector<Term>& terms, const OutputLanes& lanes,
                          const std::array<const Store<T>*, 5>& data, const Basis& ao,
                          const Basis& aux, int owner, std::size_t batches, std::size_t team, bool paired = false) {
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
    return close22_chunk_for(terms, lanes, ops, shapes, owner, batches, team, paired);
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

// One stage has immutable operands. Both ends of each directed link see
// the same sorted references, so they can admit exactly the same tiles
// without another handshake. Keep both signs or neither. Never evict a
// retained tile until the stage ends, even when a later panel is sparse.
struct StageTransfers {
    using Ref = std::pair<int, Key>;
    struct LinkState {
        std::size_t remaining;
        std::set<Ref> retained;
        bool admit(const Ref& ref, std::size_t words) {
            if (words > remaining) return false;
            retained.insert(ref);
            remaining -= words;
            return true;
        }
    };
    std::vector<LinkState> incoming, outgoing;
    void init(int ranks, std::size_t words) {
        if (ranks < 2 || words == 0) return;
        const LinkState empty{words / std::size_t(ranks - 1), {}};
        incoming.assign(ranks, empty);
        outgoing.assign(ranks, empty);
    }
    bool has(int from, int to, int rank, const Ref& ref) const {
        return !incoming.empty() &&
               (from == rank ? outgoing[to] : incoming[from]).retained.count(ref);
    }
};

// One immutable Loop3 field, including aliased coefficient roles. Unlike a
// StageTransfers::Ref, a key here is independent of the operand slot.
// Source and destination visit the same sorted misses on each directed
// link. They charge the same shared allowance without exchanging requests.
template<class T>
class CpuHalo {
public:
    struct Credit {
        std::size_t send = 0, receive = 0;
    };
    using Budget = std::vector<Credit>;
    using Local = std::map<Key, RI::Tensor<T>>;

    explicit CpuHalo(const std::shared_ptr<Budget>& budget)
        : budget_(budget), used_(budget->size()) {}
    CpuHalo(const CpuHalo&) = delete;
    CpuHalo& operator=(const CpuHalo&) = delete;
    ~CpuHalo() { clear(); }

    void clear() noexcept {
        for (std::size_t i = 0; i < used_.size(); ++i) {
            (*budget_)[i].send += used_[i].send;
            (*budget_)[i].receive += used_[i].receive;
            used_[i] = {};
        }
        sent_.clear();
        received_.clear();
    }

    bool covers(const Store<T>& input, const std::vector<Term>& terms, int slot) const;
    bool has(int from, int to, int rank, const Key& k) const {
        return from == rank ? sent_.count({to, k}) : received_.count(k);
    }
    bool send(int to, const Key& k, std::size_t words) {
        auto& left = (*budget_)[to].send;
        if (words > left) return false;
        sent_.emplace(to, k);
        left -= words;
        used_[to].send += words;
        return true;
    }
    bool receive(int from, const Key& k, std::size_t words, const RI::Shape_Vector& dims) {
        auto& left = (*budget_)[from].receive;
        if (words > left) return false;
        received_.try_emplace(k, dims);
        left -= words;
        used_[from].receive += words;
        return true;
    }
    RI::Tensor<T>* find(const Key& k) {
        const auto it = received_.find(k);
        return it == received_.end() ? nullptr : &it->second;
    }

private:
    std::shared_ptr<Budget> budget_;
    Budget used_;
    std::set<std::pair<int, Key>> sent_;
    Local received_;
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

// The host executes closures in attachment order. Generate it from
// the same producer/consumer groups used for resident GW slices.
constexpr std::array<Pattern,4> gw_attachments() {
    std::array<Pattern,4> labels{};
    std::size_t i=0;
    for (const auto s:gw_stages) {
        switch (s) {
        case Stage::Close22: labels[i++]=Pattern::a0b0_a2b2; break;
        case Stage::Close21: labels[i++]=Pattern::a0b0_a2b1; break;
        case Stage::Close12: labels[i++]=Pattern::a0b0_a1b2; break;
        case Stage::Close11: labels[i++]=Pattern::a0b0_a1b1; break;
        default: break;
        }
    }
    return labels;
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

template<class T>
constexpr std::size_t wx_capacity(int signs) {
    return (32u << 20) / sizeof(T) / signs;
}

template<class T>
std::size_t wx_words(bool reverse,const RI::Tensor<T>& x,const RI::Tensor<T>& w) {
    return x.shape[1] * x.shape[2] * w.shape[reverse ? 0 : 1];
}

// The Close21/12 walk emits a contiguous run for each W. Cut only
// between runs, leaving an oversized run to the worker-local path.
template<class T,class Get>
std::size_t wx_panel_end(Stage stage,const std::vector<Term>& terms,
                         std::size_t begin,std::size_t end,int signs,const Get& get) {
    auto available=wx_capacity<T>(signs);
    for (auto i=begin;i<end;++i) {
        const auto& inputs=terms[i].input;
        if (i>begin && inputs[1]==terms[i-1].input[1]) continue;
        const auto words=wx_words(stage==Stage::Close12,get(0,inputs[0]),get(1,inputs[1]));
        if (words>available) {
            if (i>begin) return i;
            available=0;
        } else available-=words;
    }
    return end;
}

// With all inputs resident, compute across adjacent EXX panels within
// the same MPI round. Bound grouping metadata and keep complete W runs
// together, subject to the independent 32 MiB packing limit.
template<class T, class Get>
std::size_t exx_panel_end(Stage stage, const std::vector<Term>& terms,
                          std::size_t begin, std::size_t end, bool combine, const Get& get) {
    const auto limit = combine ? 8192u : gw_local_panel(stage, terms.size());
    auto next = begin + std::min(limit, end - begin);
    if (operands(stage).reuse != Reuse::WX) return next;
    if (combine) {
        while (next < end && terms[next].input[1] == terms[next-1].input[1]) ++next;
    } else {
        // Preserve the original replay window for one worker.
        std::size_t runs = 0;
        for (next = begin; next < end; ++next) {
            if (next > begin && terms[next-1].input[1] == terms[next].input[1]) continue;
            if (++runs > 64) break;
        }
    }
    return wx_panel_end<T>(stage, terms, begin, next, 1, get);
}

template<class T>
struct WxPanel {
    using Tile = RI::Tensor<T>;
    struct Job { const Tile* x; const Tile* w; std::vector<T>* packed; };
    std::map<Key, std::array<std::vector<T>, 2>> blocks;
    std::vector<Job> jobs;

    // Called collectively inside the output team. The worksharing
    // barrier publishes all packed products before the first closure.
    void pack(bool reverse, std::exception_ptr& error) const {
        std::vector<T> tmp;
        #pragma omp for schedule(dynamic)
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            try {
                const auto& job = jobs[i];
                pack_wx(reverse, *job.x, *job.w, tmp, *job.packed);
            } catch (...) {
                #pragma omp critical(gdla_periodic_loop3_cpu_failure)
                {
                    if (!error) error = std::current_exception();
                }
            }
        }
    }
};

// As on the resident GPU path, each W key determines X in Close21/12.
// Build a read-only panel before distributing outputs across workers.
// Close22 has no such invariant. Keep the worker-local path when there
// is no reuse or the combined signed payload would exceed 32 MiB.
template<class T, class Tasks, class Get>
WxPanel<T> shared_wx_panel(Loop3Stage stage, const Tasks& tasks, const Get& get, int signs, bool enabled) {
    WxPanel<T> panel;
    const bool reverse = stage == Loop3Stage::Close12;
    if (!enabled || operands(stage).reuse != Reuse::WX) return panel;
    std::size_t available = wx_capacity<T>(signs);
    std::size_t terms = 0;
    for (const auto& task : tasks) {
        for (auto t : task.terms) {
            ++terms;
            const auto& key = t->input[1];
            auto [it, fresh] = panel.blocks.try_emplace(key);
            if (!fresh) continue;
            const auto& x = get(0, t->input[0]);
            const auto& w = get(1, key);
            const auto words = wx_words(reverse,x,w);
            if (words > available) return {};
            available -= words;
            for (int i = 0; i < signs; ++i)
                panel.jobs.push_back({&get(0, t->input[0], i != 0), &w, &it->second[i]});
        }
    }
    if (panel.blocks.size() == terms) return {};
    return panel;
}

// Missing reverse keys and self-mirrors must be evaluated directly.
// A resident row plan can balance owners. The host plan preserves
// translation order and needs no extra storage for the pairs.
enum class MirrorOrder { Translation, Balance };
inline void plan_gw_mirrors(const Directory& outputs,Cell period,int ranks,
                            MirrorOrder order,std::set<Key>& skipped) {
    std::vector<double> load;
    std::vector<std::pair<Key,Key>> pairs;
    if (order==MirrorOrder::Balance) load.resize(ranks);
    for (const auto& [k,r]:outputs) {
        const auto m=reversed_key(k,period);
        if (order==MirrorOrder::Translation) {
            if ((cell(m)<cell(k) || (cell(m)==cell(k) && m<k)) && outputs.count(m))
                skipped.insert(k);
            continue;
        }
        // Reserve 7/8 of a closure per key for the fixed row work.
        load[r]+=0.875;
        const auto other=outputs.find(m);
        if (k==m || other==outputs.end()) ++load[r];
        else if (k<m) {
            pairs.emplace_back(k,m);
            if (r==other->second) ++load[r];
        }
    }
    for (auto& [first,second]:pairs) {
        const int a=outputs.at(first),b=outputs.at(second);
        if (a==b) continue;
        if (load[a]>load[b]) std::swap(first,second);
        ++load[outputs.at(first)];
    }
    // Move a representative only if the larger load drops.
    for (int pass=0;pass<8;++pass) {
        bool moved=false;
        for (auto& [first,second]:pairs) {
            const int a=outputs.at(first),b=outputs.at(second);
            if (load[a]>load[b]+1.) {
                --load[a]; ++load[b]; moved=true;
                std::swap(first,second);
            }
        }
        if (!moved) break;
    }
    for (const auto& p:pairs) skipped.insert(p.second);
}

// Both the host and generic device plans can share intermediates
// across arbitrary labels, including two inputs of a crossed closure.
template<class Patterns>
std::vector<int> intermediate_uses(const Patterns& patterns, std::size_t count) {
    std::vector<int> uses(count);
    for (const auto& p:patterns)
        for (int id:{p.left_id,p.right_id,p.pair_id}) if (id>=0) ++uses[id];
    return uses;
}

// Bind immutable directories once per route build. Consecutive terms
// often read the same W or X. A transfer set needs just one edge per
// (operand, key, destination), even when the two signs travel together.
// This cache cannot outlive a host exchange or a resident planning walk.
class StageReads {
    struct Input {
        const Directory* owners=nullptr;
        const Directory::value_type* last=nullptr;
        int destination=-1;
    };
    std::array<Input,3> inputs_{};
    int count_;
public:
    template<class Bind>
    StageReads(Stage stage,Bind bind):count_(operands(stage).count) {
        for (int i=0;i<count_;++i) inputs_[i].owners=bind(i);
    }

    // Emit set insertions only. Never use this to count arithmetic terms.
    template<class Read>
    void visit(const Term& term,int destination,Read read) {
        for (int i=0;i<count_;++i) {
            auto& input=inputs_[i];
            if (!input.owners) continue; // Already present on every consuming rank.
            const auto& k=term.input[i];
            if (!input.last || input.last->first!=k) {
                const auto it=input.owners->find(k);
                if (it==input.owners->end()) throw std::out_of_range("Missing periodic input owner");
                input.last=&*it;
            } else if (input.destination==destination) continue;
            input.destination=destination;
            read(i,k,input.last->second,destination);
        }
    }
};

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

// An atom grid can keep entire rows on other ranks. Only the keys
// used by this rank in this stage need to be present. Check the new
// stream every time, including after changes to screening or symmetry.
template<class T>
bool CpuHalo<T>::covers(const Store<T>& input, const std::vector<Term>& terms, int slot) const {
    if (received_.size() + input.local.size() == input.owner.size()) return true;
    std::unordered_set<Key, KeyHash> seen;
    for (const auto& term : terms) {
        const auto& k = term.input[slot];
        if (seen.insert(k).second && !input.local.count(k) && !received_.count(k)) return false;
    }
    return true;
}

// Remote blocks that one rank reads in a stage, numbered once. Comparing
// many splits of its terms then costs one array lookup per operand.
class RemoteReads {
    struct Block { std::size_t words, copies; int source; std::size_t seen = 0; };
    std::vector<Block> blocks_;
    std::vector<std::array<int, 3>> reads_; // Per term, -1 for a local operand.
    std::size_t pass_ = 0;
public:
    static constexpr std::size_t max_requests = 32768;
    // cost(i, k) returns the words and the messages of one block.
    template<class Bind, class Cost>
    RemoteReads(int operands, const std::vector<Term>& terms, int rank, Bind bind, Cost cost) {
        std::array<std::unordered_map<Key, int, KeyHash>, 3> ids;
        // Bind the same readable directories as StageReads. Skip a resident
        // field before hashing its keys or charging the exchange budget.
        std::array<const Directory*, 3> owners{};
        for (int i = 0; i < operands; ++i) owners[i] = bind(i);
        reads_.reserve(terms.size());
        for (const auto& t : terms) {
            auto& read = reads_.emplace_back(std::array<int, 3>{-1, -1, -1});
            for (int i = 0; i < operands; ++i) {
                if (!owners[i]) continue;
                const auto [it, fresh] = ids[i].try_emplace(t.input[i], -1);
                if (fresh) {
                    const int source = owners[i]->at(t.input[i]);
                    if (source != rank) {
                        const auto [words, copies] = cost(i, t.input[i]);
                        it->second = int(blocks_.size());
                        blocks_.push_back({words, copies, source});
                    }
                }
                read[i] = it->second;
            }
        }
    }
    // Words received if the terms are taken in this order in equal exchanges.
    // Empty if an exchange exceeds the budget or the request bounds.
    std::optional<std::size_t> received(const std::vector<std::uint32_t>& order, std::size_t budget,
                                        std::vector<std::vector<std::size_t>>& sends) {
        EvenSplit split(order.size(), sends.size());
        std::size_t pos = 0, total = 0;
        for (auto& sent : sends) {
            ++pass_;
            std::size_t words = 0, requests = 0;
            for (const auto end = split.advance(); pos < end; ++pos)
                for (int id : reads_[order[pos]]) {
                    if (id < 0 || blocks_[id].seen == pass_) continue;
                    auto& block = blocks_[id];
                    block.seen = pass_;
                    words += block.words;
                    requests += block.copies;
                    sent[block.source] += block.copies;
                    if (words > budget || requests > max_requests || sent[block.source] > max_requests) return {};
                }
            total += words;
        }
        return total;
    }
};

// Split a stage into a power-of-two number of exchanges that each satisfy
// the bounds on every rank. Return zero if even one local panel per exchange
// is too large. Consecutive walk terms share operands, so the fewest
// exchanges receive the least. In Close22 nearly every W reads all X blocks.
// There, tile the terms by groups of W and by the cell of X, and keep the
// tiling that receives the least. The streams then follow the exchanges.
template<class Bind, class Cost>
std::size_t plan_exchanges(Stage stage, std::vector<std::vector<Term>>& streams, std::size_t panels,
                           std::size_t budget, Bind bind, Cost cost) {
    const auto ranks = streams.size();
    std::vector<RemoteReads> reads;
    std::vector<std::vector<std::uint32_t>> order(ranks);
    for (std::size_t r = 0; r < ranks; ++r) {
        reads.emplace_back(operands(stage).count, streams[r], int(r), bind, cost);
        order[r].resize(streams[r].size());
        std::iota(order[r].begin(), order[r].end(), 0u);
    }
    auto received = [&](std::size_t rounds) -> std::optional<std::size_t> {
        std::vector<std::vector<std::size_t>> sends(rounds, std::vector<std::size_t>(ranks));
        std::size_t total = 0;
        for (std::size_t r = 0; r < ranks; ++r) {
            const auto words = reads[r].received(order[r], budget, sends);
            if (!words) return {};
            total += *words;
        }
        return total;
    };
    if (received(1)) return 1;
    if (stage != Stage::Close22) {
        for (std::size_t rounds = 2; rounds <= panels; rounds *= 2)
            if (received(rounds)) return rounds;
        return 0;
    }

    auto by_x = order;
    std::vector<std::vector<std::uint32_t>> run(ranks); // Each W is one run of terms.
    for (std::size_t r = 0; r < ranks; ++r) {
        const auto& s = streams[r];
        // Equal X keys keep their original stream order without allocating
        // optional scratch space whose allocation failure can go unreported.
        std::sort(by_x[r].begin(), by_x[r].end(), [&](std::uint32_t a, std::uint32_t b) {
            const Key &x = s[a].input[0], &y = s[b].input[0];
            if (x == y) return a < b;
            return std::make_pair(cell(x), x) < std::make_pair(cell(y), y);
        });
        run[r].resize(s.size());
        for (std::size_t i = 1; i < s.size(); ++i) run[r][i] = run[r][i - 1] + (s[i].out != s[i - 1].out);
    }
    std::size_t best = 0, least = 0;
    decltype(order) chosen;
    for (std::size_t groups = 1; groups <= std::min<std::size_t>(panels, 16); groups *= 2) {
        for (std::size_t r = 0; r < ranks; ++r) {
            if (streams[r].empty()) continue;
            const std::size_t runs = run[r].back() + 1;
            std::vector<std::vector<std::uint32_t>> tile(groups);
            for (auto i : by_x[r]) tile[run[r][i] * groups / runs].push_back(i);
            order[r].clear();
            for (const auto& t : tile) order[r].insert(order[r].end(), t.begin(), t.end());
        }
        for (std::size_t rounds = std::max<std::size_t>(groups, 2); rounds <= panels; rounds *= 2) {
            const auto words = received(rounds);
            if (!words) continue;
            if (!best || *words < least) {
                best = rounds;
                least = *words;
                chosen = order;
            }
            break;
        }
    }
    if (best)
        for (std::size_t r = 0; r < ranks; ++r) {
            std::vector<Term> sorted;
            sorted.reserve(streams[r].size());
            for (auto i : chosen[r]) sorted.push_back(streams[r][i]);
            streams[r] = std::move(sorted);
        }
    return best;
}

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
            const Key y = reversed_key(x, period);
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
        // Close21 and Close12 read one intermediate per W, independent
        // of the C neighbour. Screen it once before expanding that row.
        if (stage == Loop3Stage::Close22) {
            for (const auto& c : by_atom[w[1]]) {
                const Key x = key(w[0], c[1], displacement(cell(w), cell(c), {}, period));
                if (tmp_dir.count(x)) emit(Term{w, {x, w, c}});
            }
            continue;
        }
        const Key x = reverse ? reversed_key(w, period) : w;
        if (!tmp_dir.count(x)) continue;
        for (const auto& c : by_atom[w[reverse ? 0 : 1]]) {
            const Key out = reverse ? key(c[1], w[1], displacement(cell(w), {}, cell(c), period))
                                    : key(w[0], c[1], displacement(cell(w), cell(c), {}, period));
            emit(Term{out, {x, w, c}});
        }
    }
}

// Bind operands in product order. For a right CG, C plays the
// role of B. Only Pair11 has a separate third (Green) field.
template<class Emit>
void visit_intermediate(Stage stage,const Directory& c,const Directory& m,
                        const Directory& g,Cell period,Emit emit) {
    const Directory empty;
    visit_loop3(stage,c,c,m,stage==Stage::Pair11 ? g : m,empty,empty,period,emit);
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
    product(scratch, stage, w_key, a, b, third, out);
}

} // namespace gdla::contractions::periodic_detail
