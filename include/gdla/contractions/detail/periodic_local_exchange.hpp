// Owner-local CPU closures for exchange and its signed derivatives.
#ifndef GDLA_PERIODIC_LOCAL_EXCHANGE_HPP
#define GDLA_PERIODIC_LOCAL_EXCHANGE_HPP

#include "periodic_loop3_core.hpp"

namespace gdla::contractions::periodic_detail {

// Retain this rank's ordered stream as indices into per-slot key tables.
// No tensor pointers survive an invocation. Index 3 is the output slot.
struct CpuLocalStage {
    using Step = std::array<std::uint32_t, 4>;
    std::array<std::vector<Key>, 4> keys;
    std::vector<Step> steps;
    bool attempted = false, ready = false;
    void capture(int nop, const std::vector<Term>& terms, std::size_t limit);
    void expand(int nop, std::vector<Term>& terms) const;
};

// Derivatives use subsets of the four closures and can differentiate
// either coefficient. Close21 and Close22 share the same left product.
struct CpuClosures {
    const Directory* left = nullptr;
    const Directory* right = nullptr;
    const Directory* pair = nullptr;
    bool close21 = false;
    bool close22 = false;
};

// The outer (unscreened) density can have different support, ownership
// and values from the density used to build the intermediates.
template<class T>
T trace_block(const RI::Tensor<T>& d, const RI::Tensor<T>& h) {
    T part{};
    for (int i = 0, n = count(h.shape); i < n; ++i) {
        if constexpr (std::is_same_v<T, double>) part += d.ptr()[i] * h.ptr()[i];
        else part += std::conj(d.ptr()[i]) * h.ptr()[i];
    }
    return part;
}

template<class T>
struct CpuForceTrace {
    const Store<T>& outer;
    int end;
    std::map<int, T> partial;
    bool materialized = false; // A signed subset fell back to output ownership.
};

// A rank needs a D block at most once across LeftCG, RightCG and Pair11.
// Conversely, it sends one sum per K block across all four closures.
// The plan owns only keys. D, partial K and packing buffers live for one call.
struct CpuExchangePlan {
    struct Packet {
        std::vector<Key> keys;
        std::size_t words = 0;
    };
    struct Round {
        std::map<int, Packet> send, receive;
        bool forward = false; // Read the first hop's result, not the input.
    };
    using Route = std::vector<Round>;
    Route density, result;
    std::array<CpuLocalStage, gw_stages.size()> stages;
    std::size_t stage_words = 0;
    bool shared_left = false;
};

CpuExchangePlan plan_cpu_exchange(int rank, int ranks, Cell period, const Basis& ao, const Basis& aux,
                                  const Directory& a, const Directory& b, const Directory& v,
                                  const Directory& d, const CpuClosures& active,
                                  const Directory& out, const std::set<Key>& skipped, const Directory* outer,
                                  std::size_t workspace, const std::vector<int>& nodes);

// Both ends traverse the same key order. Validate and allocate before
// posting any messages, then unpack in source-rank order.
template<class T, class Shape>
void exchange_tiles(MPI_Comm comm, Verdict& verdict, const CpuExchangePlan::Route& route,
                    const Shape& shape, const std::map<Key, RI::Tensor<T>>& source,
                    std::map<Key, RI::Tensor<T>>& target, bool sum) {
    for (const auto& round : route) {
        std::map<int, std::vector<T>> send, receive;
        verdict.run([&] {
            for (const auto& [peer, packet] : round.send) {
                auto& buf = send[peer];
                buf.reserve(packet.words);
                for (const auto& k : packet.keys) {
                    const auto& tile = (round.forward ? target : source).at(k);
                    buf.insert(buf.end(), tile.ptr(), tile.ptr() + count(tile.shape));
                }
                if (buf.size() != packet.words) throw std::logic_error("Inconsistent CPU exchange packet");
            }
            for (const auto& [peer, packet] : round.receive) receive[peer].resize(packet.words);
        });
        exchange_packed(comm, verdict, send, receive, sum ? 5 : 4);
        verdict.run([&] {
            for (const auto& [peer, packet] : round.receive) {
                const auto* src = receive.at(peer).data();
                for (const auto& k : packet.keys) {
                    auto [it, fresh] = target.try_emplace(k, shape(k));
                    auto* dst = it->second.ptr();
                    const int n = count(it->second.shape);
                    if (fresh) std::copy_n(src, n, dst);
                    else if (sum) for (int i = 0; i < n; ++i) dst[i] += src[i];
                    else throw std::logic_error("Duplicate CPU density delivery");
                    src += n;
                }
            }
        });
        verdict.agree();
    }
}

} // namespace gdla::contractions::periodic_detail
#endif
