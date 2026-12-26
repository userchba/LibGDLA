#include <gdla/contractions/detail/periodic_local_exchange.hpp>

namespace gdla::contractions::periodic_detail {
namespace {

// Readers of D and contributors to K are usually small subsets of the
// communicator. No fixed-size rank mask or dense atom numbering is needed.
using Participants = std::unordered_map<Key, std::vector<int>, KeyHash>;

void include(Participants& blocks, const Key& k, int rank) {
    auto& peers = blocks[k];
    if (std::find(peers.begin(), peers.end(), rank) == peers.end()) peers.push_back(rank);
}

struct Delivery {
    Key key;
    int from, to;
    std::size_t words;
};

// Every rank sees the same directories. Cut the stream before either end
// exceeds the packing limit. Even ranks with no work join every round.
CpuExchangePlan::Route pack(const std::vector<Delivery>& edges, int rank, int ranks, std::size_t limit) {
    std::vector<std::size_t> used(ranks);
    CpuExchangePlan::Route rounds;
    for (const auto& e : edges) {
        if (rounds.empty() || e.words > limit - used[e.from] || e.words > limit - used[e.to]) {
            rounds.emplace_back();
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
    return rounds;
}

} // namespace

CpuExchangePlan plan_cpu_exchange(int rank, int ranks, Cell period, const Basis& ao, const Basis& aux,
                                  const Directory& c, const Directory& v, const Directory& d,
                                  const Directory& left, const Directory& right, const Directory& pair,
                                  const Directory& out, const std::set<Key>& skipped,
                                  std::size_t workspace) {
    CpuExchangePlan plan;
    plan.shared_left = &left == &right;
    const Directory empty;
    Participants readers, contributors;
    auto produce = [&](Stage stage, const Directory& x) {
        const bool paired = stage == Stage::Pair11;
        visit_intermediate(stage, c, paired ? v : d, paired ? d : empty, period, [&](const Term& t) {
            // The host plan prunes intermediates with no surviving closure.
            const auto it = x.find(t.out);
            if (it != x.end()) include(readers, t.input[operands(stage).varying], it->second);
        });
    };
    produce(Stage::LeftCG, left);
    if (!plan.shared_left) produce(Stage::RightCG, right);
    produce(Stage::Pair11, pair);

    // Count each remote X once per consumer, even if both closures can
    // reuse the transfer. Only change ownership when partial K costs less.
    double avoided = 0;
    auto close = [&](const Directory& x, std::initializer_list<Stage> stages) {
        Participants remote;
        for (auto stage : stages) {
            visit_loop3(stage, c, c, v, d, x, empty, period, [&](const Term& t) {
                if (skipped.count(t.out)) return;
                const auto& k = t.input[0];
                const int from = x.at(k);
                const int to = out.at(t.out);
                include(contributors, t.out, from);
                if (from != to) include(remote, k, to);
            });
        }
        for (const auto& [k, peers] : remote) {
            const int center = &x == &pair ? k[1] : k[0];
            avoided += double(peers.size()) * ao.at(k[0]) * ao.at(k[1]) * aux.at(center);
        }
    };
    if (plan.shared_left) close(left, {Stage::Close22, Stage::Close21, Stage::Close12});
    else {
        close(left, {Stage::Close22, Stage::Close21});
        close(right, {Stage::Close12});
    }
    close(pair, {Stage::Close11});

    std::vector<Delivery> send_d, send_k;
    std::vector<std::size_t> extra(ranks);
    std::size_t largest = 0;
    double partial = 0;
    auto route = [&](const Directory& owners, Participants& participants, bool sum) {
        for (const auto& [k, owner] : owners) {
            auto it = participants.find(k);
            if (it == participants.end()) continue;
            const auto words = ao.at(k[0]) * ao.at(k[1]);
            auto& peers = it->second;
            std::sort(peers.begin(), peers.end());
            for (const int peer : peers) {
                if (owner == peer) continue;
                if (words > workspace - extra[peer]) return false;
                extra[peer] += words;
                largest = std::max(largest, words);
                if (sum) {
                    partial += words;
                    send_k.push_back({k, peer, owner, words});
                } else send_d.push_back({k, owner, peer, words});
            }
        }
        return true;
    };
    if (!route(d, readers, false) || !route(out, contributors, true) || partial >= avoided) return plan;
    // Remote D and partial K can coexist. The remaining stage workspace
    // is reused for either packing or the existing C/V panel exchanges.
    const auto spare = workspace - *std::max_element(extra.begin(), extra.end());
    if (!spare || largest > spare) return plan;
    plan.stage_words = spare;
    plan.density = pack(send_d, rank, ranks, spare);
    plan.result = pack(send_k, rank, ranks, spare);
    return plan;
}

} // namespace gdla::contractions::periodic_detail
