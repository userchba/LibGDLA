#include <gdla/contractions/detail/periodic_local_exchange.hpp>

namespace gdla::contractions::periodic_detail {
namespace {

// A directory entry is visited once per connected C block. Look up
// the owner and its small consumer set together. Use a direct index
// for reasonably full Gamma-point tables, a sparse one otherwise.
struct Readers {
    int owner = -1;
    std::vector<int> peers;
    void add(int rank) {
        if (std::find(peers.begin(), peers.end(), rank) == peers.end()) peers.push_back(rank);
    }
};

class BlockLinks {
    std::size_t stride = 0;
    std::vector<Readers> dense;
    std::unordered_map<Key, Readers, KeyHash> sparse;
    std::size_t offset(const Key& k) const {
        return static_cast<std::size_t>(k[0])*stride + k[1];
    }
public:
    BlockLinks(Cell period, const Basis& ao, const Directory& owners) {
        const auto n = ao.size();
        if (period == Cell{1,1,1} && n && ao.begin()->first == 0 &&
            std::size_t(ao.rbegin()->first) == n-1 && n <= 2*owners.size()/n) {
            stride = n;
            dense.resize(n*n);
        } else sparse.reserve(owners.size());
        for (const auto& [k,r] : owners) {
            auto& entry = stride ? dense.at(offset(k)) : sparse[k];
            entry.owner = r;
        }
    }
    Readers& at(const Key& k) {
        return stride ? dense.at(offset(k)) : sparse.at(k);
    }
    int owner(const Key& k) const {
        if (stride) return dense.at(offset(k)).owner;
        const auto it = sparse.find(k);
        return it == sparse.end() ? -1 : it->second.owner;
    }
};

struct Delivery {
    Key key;
    int from, to;
    std::size_t words;
};

// Every rank sees the same directories. Cut the stream before either end
// exceeds the packing limit. Even ranks with no work join every round.
void pack(CpuExchangePlan::Route& rounds, const std::vector<Delivery>& edges, int rank, int ranks,
          std::size_t limit, bool forward) {
    std::vector<std::size_t> used(ranks);
    const auto start = rounds.size();
    for (const auto& e : edges) {
        if (rounds.size() == start || e.words > limit - used[e.from] || e.words > limit - used[e.to]) {
            rounds.emplace_back().forward = forward;
            std::fill(used.begin(), used.end(), 0);
        }
        used[e.from] += e.words;
        used[e.to] += e.words;
        if (e.from != rank && e.to != rank) continue;
        auto& round = rounds.back();
        auto& packet = rank == e.from ? round.send[e.to] : round.receive[e.from];
        packet.keys.push_back(e.key);
        packet.words += e.words;
    }
}

} // namespace

void CpuLocalStage::capture(int nop, const std::vector<Term>& terms, std::size_t limit) {
    attempted = true;
    if (terms.size() > limit / sizeof(Step) || terms.size() > UINT32_MAX) return;
    limit -= terms.size() * sizeof(Step);
    CpuLocalStage next;
    next.steps.resize(terms.size());
    for (int slot = 0; slot < 4; ++slot) {
        if (slot == nop && nop < 3) continue;
        auto& keys = next.keys[slot];
        std::unordered_map<Key, std::uint32_t, KeyHash> index;
        for (std::size_t i = 0; i < terms.size(); ++i) {
            const auto& k = slot == 3 ? terms[i].out : terms[i].input[slot];
            const auto [it, fresh] = index.try_emplace(k, static_cast<std::uint32_t>(keys.size()));
            if (fresh) {
                if (limit < sizeof(Key)) return;
                limit -= sizeof(Key);
                keys.push_back(k);
            }
            next.steps[i][slot] = it->second;
        }
        keys.shrink_to_fit();
    }
    next.attempted = next.ready = true;
    *this = std::move(next);
}

void CpuLocalStage::expand(int nop, std::vector<Term>& terms) const {
    terms.reserve(steps.size());
    for (const auto& s : steps) {
        Term t{keys[3][s[3]], {}};
        for (int i = 0; i < nop; ++i) t.input[i] = keys[i][s[i]];
        terms.push_back(t);
    }
}

CpuExchangePlan plan_cpu_exchange(int rank, int ranks, Cell period, const Basis& ao, const Basis& aux,
                                  const Directory& a, const Directory& b, const Directory& v,
                                  const Directory& d, const CpuClosures& active,
                                  const Directory& out, const std::set<Key>& skipped, const Directory* outer,
                                  std::size_t workspace, const std::vector<int>& nodes) {
    CpuExchangePlan plan;
    plan.shared_left = active.left && active.left == active.right;
    const Directory empty;
    BlockLinks readers(period, ao, d), contributors(period, ao, out);
    for (const auto& k : skipped) contributors.at(k).owner = -1;

    // Count each remote X once per consumer, even if both closures can
    // reuse the transfer. Only change ownership when partial K costs less.
    double avoided = 0;
    auto product = [&](Stage build, const Directory& x, std::initializer_list<Stage> stages) {
        const bool paired = build == Stage::Pair11;
        const int density = operands(build).varying;
        BlockLinks intermediate(period, ao, x);
        const auto& c = build == Stage::RightCG ? b : a;
        visit_intermediate(build, c, paired ? v : d, paired ? d : empty, period, [&](const Term& t) {
            // The host plan prunes intermediates with no surviving closure.
            const int consumer = intermediate.owner(t.out);
            if (consumer >= 0) readers.at(t.input[density]).add(consumer);
        });
        for (auto stage : stages) {
            if (stage == Stage::Close22 && !active.close22) continue;
            if (stage == Stage::Close21 && !active.close21) continue;
            if (stage == Stage::Close12 && build == Stage::LeftCG && !plan.shared_left) continue;
            visit_loop3(stage, a, b, v, d, x, empty, period, [&](const Term& t) {
                auto& output = contributors.at(t.out);
                if (output.owner < 0) return;
                auto& input = intermediate.at(t.input[0]);
                output.add(input.owner);
                if (input.owner != output.owner) input.add(output.owner);
            });
        }
        for (const auto& [k,r] : x) {
            const auto n = intermediate.at(k).peers.size();
            const int center = paired ? k[1] : k[0];
            avoided += double(n) * ao.at(k[0]) * ao.at(k[1]) * aux.at(center);
        }
    };
    if (active.left) product(Stage::LeftCG, *active.left, {Stage::Close22, Stage::Close21, Stage::Close12});
    if (active.right && !plan.shared_left) product(Stage::RightCG, *active.right, {Stage::Close12});
    if (active.pair) product(Stage::Pair11, *active.pair, {Stage::Close11});

    // Fan out D from the first recipient on a remote node. Reduce K
    // in the opposite direction. Relays already need the block, so this
    // changes the path of a delivery without adding replicas or edges.
    std::vector<Delivery> send_d, send_k, local_d, local_k;
    std::vector<int> relay(ranks);
    std::vector<std::size_t> traffic(ranks);
    std::vector<std::size_t> density(ranks), partials(ranks), trace(ranks);
    std::size_t largest = 0;
    double partial = 0;
    auto route = [&](const Directory& owners, BlockLinks& participants, bool output) {
        for (const auto& [k, home] : owners) {
            auto& peers = participants.at(k).peers;
            if (peers.empty()) continue;
            const auto words = ao.at(k[0]) * ao.at(k[1]);
            int owner = home;
            if (output) {
                for (int p : peers) if (p != home) partials[p] += words;
                if (outer) {
                    const auto it = outer->find(k);
                    if (it == outer->end()) continue;
                    owner = it->second;
                }
            }
            std::sort(peers.begin(), peers.end());
            if (!nodes.empty()) {
                // Rotate the inter-node work among the actual participants,
                // using a stable rank tie-break for each block.
                for (int p : peers) relay[nodes[p]] = -1;
                for (int p : peers) {
                    int& r = relay[nodes[p]];
                    if (r < 0 || traffic[p] < traffic[r]) r = p;
                }
            }
            for (const int peer : peers) {
                if (owner == peer) continue;
                if (!output) density[peer] += words;
                else if (outer) trace[peer] += words;
                largest = std::max(largest, words);
                int root = owner;
                if (!nodes.empty() && nodes[owner] != nodes[peer]) {
                    const int r = relay[nodes[peer]];
                    if (r == peer) traffic[peer] += words;
                    else root = r;
                }
                if (output) {
                    partial += words;
                    auto& edges = root == owner ? send_k : local_k;
                    if (outer) edges.push_back({k, root, peer, words});
                    else edges.push_back({k, peer, root, words});
                } else (root == owner ? send_d : local_d).push_back({k, root, peer, words});
            }
        }
    };
    route(d, readers, false);
    route(out, contributors, true);
    if (partial >= avoided) return plan;
    // Release inner D replicas before receiving the outer density.
    // Partial output blocks survive both phases.
    auto spare = workspace;
    for (int r = 0; r < ranks; ++r) {
        const auto copies = std::max(density[r], trace[r]);
        if (copies >= workspace || partials[r] >= workspace - copies) return plan;
        spare = std::min(spare, workspace - copies - partials[r]);
    }
    if (!spare || largest > spare) return plan;
    plan.stage_words = spare;
    pack(plan.density, send_d, rank, ranks, spare, false);
    pack(plan.density, local_d, rank, ranks, spare, true);
    if (outer) {
        // Reverse the reduction. Each contributor reads the outer tile
        // and contracts its own partial dH, including on relay ranks.
        pack(plan.result, send_k, rank, ranks, spare, false);
        pack(plan.result, local_k, rank, ranks, spare, true);
    } else {
        pack(plan.result, local_k, rank, ranks, spare, false);
        pack(plan.result, send_k, rank, ranks, spare, !local_k.empty());
    }
    return plan;
}

} // namespace gdla::contractions::periodic_detail
