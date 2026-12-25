#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <limits>
#include <numeric>
#include <utility>

namespace gdla::contractions::periodic_detail::gw_placement {

// Minimum-cost permutation. Row i is a physical rank, column j an independently
// movable bundle. Return the rank that will receive each bundle, indexed by j.
inline std::vector<int> assignment(const std::vector<std::vector<double>>& cost)
{
    const int n = static_cast<int>(cost.size());
    for (const auto& row : cost) {
        if (row.size() != cost.size()) throw std::invalid_argument("non-square cost");
        for (double entry : row)
            if (!std::isfinite(entry)) throw std::invalid_argument("non-finite cost");
    }
    std::vector<double> u(n+1), v(n+1);
    std::vector<int> match(n+1), prev(n+1);
    for (int i=1; i<=n; ++i) {
        match[0] = i;
        std::vector<double> slack(n+1,std::numeric_limits<double>::infinity());
        std::vector<bool> visited(n+1);
        int j=0;
        do {
            visited[j]=true;
            const int row=match[j];
            double d=std::numeric_limits<double>::infinity();
            int next=0;
            for (int k=1; k<=n; ++k) if (!visited[k]) {
                const double reduced=cost[row-1][k-1]-u[row]-v[k];
                if (reduced<slack[k]) { slack[k]=reduced; prev[k]=j; }
                if (slack[k]<d) { d=slack[k]; next=k; }
            }
            if (!next || !std::isfinite(d)) throw std::logic_error("invalid assignment path");
            for (int k=0; k<=n; ++k) {
                if (visited[k]) { u[match[k]]+=d; v[k]-=d; }
                else slack[k]-=d;
            }
            j=next;
        } while (match[j]);
        do {
            match[j]=match[prev[j]];
            j=prev[j];
        } while (j);
    }
    std::vector<int> result(n);
    for (int j=1; j<=n; ++j) result[j-1]=match[j]-1;
    return result;
}

// Approximate persistent memory from the union of the C, W and signed G
// keys consumed on each rank. Cost is just a heuristic. It cannot decide
// whether a device allocation will fit.
struct BundleCost {
    int ranks;
    std::vector<double> fixed_work,moving_work;
    std::vector<std::size_t> bytes;
    std::vector<std::vector<unsigned char>> fixed,moving;
    BundleCost(int n,const std::vector<std::size_t>& z)
        :ranks(n),fixed_work(n),moving_work(n),bytes(z),
         fixed(n,std::vector<unsigned char>(z.size())),moving(fixed) {}
    void consume(bool move,int rank,std::size_t key) {
        (move?moving:fixed).at(rank).at(key)=1;
    }
    std::vector<int> match() const {
        std::vector<std::vector<double>> memory(ranks,std::vector<double>(ranks));
        double norm=0;
        for (int i=0;i<ranks;++i) for (int j=0;j<ranks;++j) {
            for (std::size_t k=0;k<bytes.size();++k)
                if (fixed[i][k] || moving[j][k]) memory[i][j]+=double(bytes[k]);
            norm+=memory[i][j];
        }
        const double mean=std::max(1.0,norm/(double(ranks)*ranks));
        const double work=std::max(1.0,(std::accumulate(fixed_work.begin(),fixed_work.end(),0.)+
                 std::accumulate(moving_work.begin(),moving_work.end(),0.))/ranks);
        auto cost=memory;
        for (int i=0;i<ranks;++i) for (int j=0;j<ranks;++j) {
            const double a=memory[i][j]/mean;
            const double b=(fixed_work[i]+moving_work[j])/work;
            const double p=a*a, q=b*b;
            cost[i][j]=p*p*p*p+.6*q*q*q;
        }
        return assignment(cost);
    }
};
}
