// Distributed real-space atom-pair blocks. Only key directories are replicated.
#pragma once
#include <RI/global/Tensor.hpp>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <climits>
#include <complex>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gdla::contractions::periodic_detail {
using Cell = std::array<int, 3>;
using Key = std::array<int, 5>; // central atom, partner atom, three relative cell coordinates
using Basis = std::map<int, std::size_t>;
using Directory = std::map<Key, int>;
enum Field { C, W, G, X, H };
template<class T> using Native = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<T>>>;

inline Key key(int a, int b, Cell r) { return {a,b,r[0],r[1],r[2]}; }
inline Cell cell(const Key& k) { return {k[2],k[3],k[4]}; }
inline Cell displacement(Cell r, Cell plus, Cell minus, Cell period) {
    for (int d=0; d<3; ++d) {
        const std::int64_t n = period[d];
        auto t = (std::int64_t(r[d]) + plus[d] - minus[d] + n/2) % n;
        r[d] = static_cast<int>((t < 0 ? t+n : t) - n/2);
    }
    return r;
}
inline void require(MPI_Comm comm, bool valid, const char* message) {
    int ok = valid;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok) throw std::invalid_argument(message);
}
// A local failure, such as a device allocation, must not leave peers waiting
// in a point-to-point exchange. Local work runs through run(). agree() before
// each exchange makes every rank throw together.
class Verdict {
public:
    explicit Verdict(MPI_Comm comm) : comm_(comm) {}
    template<class F> void run(F&& f) {
        if (error_) return;
        try { f(); } catch (...) { error_ = std::current_exception(); }
    }
    void agree() {
        int failed = error_ ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm_);
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
        if (failed) throw std::runtime_error("Periodic contraction failed on another MPI rank");
    }
private:
    MPI_Comm comm_;
    std::exception_ptr error_;
};
template<class T> MPI_Datatype datatype() {
    static_assert(std::is_same_v<T,double> || std::is_same_v<T,std::complex<double>>);
    if constexpr (std::is_same_v<T,double>) return MPI_DOUBLE;
    else return MPI_CXX_DOUBLE_COMPLEX;
}
inline RI::Shape_Vector shape(Field f, const Key& k, const Basis& ao, const Basis& aux) {
    if (f == C || f == X) return {aux.at(k[0]), ao.at(k[0]), ao.at(k[1])};
    if (f == H) return {ao.at(k[0]), aux.at(k[1]), ao.at(k[1])};
    if (f == W) return {aux.at(k[0]), aux.at(k[1])};
    return {ao.at(k[0]), ao.at(k[1])};
}
// Each individual tile and each flattened BLAS dimension must fit an MPI/BLAS int.
inline int count(const RI::Shape_Vector& s) {
    int n = 1;
    for (size_t i=0; i<s.size(); ++i) {
        if (!s[i] || s[i] > std::size_t(INT_MAX/n)) throw std::length_error("Periodic GW tile too large");
        n *= int(s[i]);
    }
    return n;
}
// Cuts n items into `parts` > 0 consecutive ranges. Range b ends at
// floor(n*(b+1)/parts). The carry keeps (n%parts)*b mod parts and is compared
// by subtraction, so neither n*b nor carry+extra is formed, and nothing
// overflows over the `parts` advances.
class EvenSplit {
public:
    EvenSplit(std::size_t n, std::size_t parts) : base_(n/parts), extra_(n%parts), parts_(parts) {}
    std::size_t end() const { return end_; }
    // Moves to the next range and returns its end.
    std::size_t advance() {
        end_ += base_;
        if (carry_ >= parts_ - extra_) { carry_ -= parts_ - extra_; ++end_; }
        else carry_ += extra_;
        return end_;
    }
private:
    std::size_t base_, extra_, parts_, carry_ = 0, end_ = 0;
};

template<class Range, class Weight>
Directory place(const Range& keys, int ranks, Weight weight) {
    using Load = std::pair<std::uint64_t,int>;
    std::vector<std::pair<std::size_t, Key>> order;
    for (const auto& k : keys) order.emplace_back(weight(k),k);
    std::sort(order.begin(),order.end(),[](const auto& a,const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::priority_queue<Load,std::vector<Load>,std::greater<Load>> next;
    for (int r=0; r<ranks; ++r) next.emplace(0,r);
    Directory owners;
    for (const auto& [bytes,k] : order) {
        const auto [load,r] = next.top();
        next.pop();
        owners.emplace(k,r);
        next.emplace(load+bytes,r);
    }
    return owners;
}

template<class Range, class Weight>
Directory place_3d(const Range& keys, int ranks, Weight weight, double max_imbalance = 1.25) {
    if (ranks <= 1 || keys.empty()) return place(keys, ranks, weight);
    std::map<int, std::size_t> weight_a, weight_b;
    std::set<Cell> all_r_set;
    double total_bytes = 0.0;
    for (const Key& k : keys) {
        const std::size_t w = std::max<std::size_t>(1, weight(k));
        weight_a[k[0]] += w;
        weight_b[k[1]] += w;
        all_r_set.insert(cell(k));
        total_bytes += double(w);
    }
    const int na = int(weight_a.size());
    const int nb = int(weight_b.size());
    const int nr = int(all_r_set.size());
    const double avg_bytes = total_bytes / double(ranks);

    auto sort_atoms = [](const std::map<int, std::size_t>& wm) {
        std::vector<std::pair<std::size_t, int>> vec;
        vec.reserve(wm.size());
        for (const auto& [atom, w] : wm) vec.emplace_back(w, atom);
        std::sort(vec.begin(), vec.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
        });
        std::vector<int> out;
        out.reserve(vec.size());
        for (const auto& [w, atom] : vec) out.push_back(atom);
        return out;
    };
    const std::vector<int> atoms_a = sort_atoms(weight_a);
    const std::vector<int> atoms_b = sort_atoms(weight_b);

    std::map<Cell, int> r_index;
    int r_cnt = 0;
    for (const Cell& c : all_r_set) r_index.emplace(c, r_cnt++);

    struct Candidate {
        bool valid = false;
        int pr = 1, pc = 1, pR = 1;
        double imbalance = 1e30;
        Directory owners;
    };
    Candidate best_balanced, best_any;

    for (int pr = 1; pr <= ranks; ++pr) {
        if (ranks % pr != 0 || pr > na) continue;
        const int rem = ranks / pr;
        for (int pc = 1; pc <= rem; ++pc) {
            if (rem % pc != 0 || pc > nb) continue;
            const int pR = rem / pc;
            if (pR > nr) continue;

            std::map<int, int> row_of, col_of;
            for (int i = 0; i < na; ++i) {
                const int stripe = i / pr;
                const int pos = i % pr;
                row_of[atoms_a[i]] = (stripe % 2 == 0) ? pos : (pr - 1 - pos);
            }
            for (int j = 0; j < nb; ++j) {
                const int stripe = j / pc;
                const int pos = j % pc;
                col_of[atoms_b[j]] = (stripe % 2 == 0) ? pos : (pc - 1 - pos);
            }

            Directory owners;
            std::vector<double> rank_bytes(ranks, 0.0);
            for (const Key& k : keys) {
                const int rr = row_of[k[0]];
                const int cc = col_of[k[1]];
                const int kk = r_index[cell(k)] % pR;
                const int owner = (rr * pc + cc) * pR + kk;
                owners.emplace(k, owner);
                rank_bytes[owner] += double(std::max<std::size_t>(1, weight(k)));
            }
            double max_b = 0.0;
            for (double b : rank_bytes) max_b = std::max(max_b, b);
            const double imb = (avg_bytes > 0.0) ? (max_b / avg_bytes) : 1.0;

            auto better_balanced = [&](const Candidate& cur) {
                if (!cur.valid) return true;
                if (pr * pc != cur.pr * cur.pc) return pr * pc > cur.pr * cur.pc;
                if (std::abs(pr - pc) != std::abs(cur.pr - cur.pc))
                    return std::abs(pr - pc) < std::abs(cur.pr - cur.pc);
                return imb < cur.imbalance;
            };
            if (imb <= max_imbalance && better_balanced(best_balanced)) {
                best_balanced = {true, pr, pc, pR, imb, std::move(owners)};
            } else if (!best_any.valid || imb < best_any.imbalance ||
                       (imb == best_any.imbalance && pr * pc > best_any.pr * best_any.pc)) {
                best_any = {true, pr, pc, pR, imb, std::move(owners)};
            }
        }
    }

    if (best_balanced.valid) return best_balanced.owners;
    if (best_any.valid && best_any.imbalance <= 1.5) return best_any.owners;
    return place(keys, ranks, weight);
}
// Exchange keys only. Chunk broadcasts to avoid a global MPI int displacement limit.
template<class Visit>
void visit_keys(MPI_Comm comm, int rank, int ranks, const std::vector<Key>& local, Visit visit) {
    for (int root=0; root<ranks; ++root) {
        unsigned long long n = rank == root ? local.size() : 0;
        MPI_Bcast(&n,1,MPI_UNSIGNED_LONG_LONG,root,comm);
        std::array<Key,256> page;
        for (unsigned long long i=0; i<n; i+=page.size()) {
            auto len = std::min<unsigned long long>(n-i,page.size());
            if (rank==root) std::copy_n(local.begin()+i,len,page.begin());
            MPI_Bcast(page[0].data(),int(5*len),MPI_INT,root,comm);
            for (size_t j=0; j<len; ++j) visit(page[j],root);
        }
    }
}
template<class T>
struct Store {
    Directory owner;
    std::map<Key,RI::Tensor<T>> local;
};

template<class T, class ShapeFn>
Store<T> distribute_shaped(MPI_Comm comm,int rank,int ranks,Cell period,
                           ShapeFn shape_fn,const Native<T>& input,double threshold) {
    using Tile = RI::Tensor<T>;
    std::map<Key,std::vector<const Tile*>> aliases;
    bool valid = true;
    for (const auto& [a,row] : input) for (const auto& [br,t] : row) {
        if (t.empty()) continue;
        auto k = key(a,br.first,displacement(br.second,{},{},period));
        RI::Shape_Vector expected;
        try {
            expected = shape_fn(k);
        } catch (...) {
            valid = false;
            continue;
        }
        if (t.shape.size() != expected.size() ||
            !std::equal(t.shape.begin(),t.shape.end(),expected.begin(),expected.end())) valid=false;
        else aliases[k].push_back(&t);
    }
    require(comm,valid,"Invalid periodic input atom or shape");
    std::vector<Key> keys;
    for (const auto& it : aliases) keys.push_back(it.first);
    std::map<Key,std::vector<int>> senders;
    visit_keys(comm,rank,ranks,keys,[&](auto k,int r){ senders[k].push_back(r); });
    keys.clear();
    for (const auto& it : senders) keys.push_back(it.first);
    auto weight = [&](const Key& k){return sizeof(T)*std::size_t(count(shape_fn(k)));};
    auto first = place(keys,ranks,weight);
    auto post_coalesced=[&](std::map<int,std::vector<T>>& sends,std::map<int,std::vector<T>>& recvs,int tag) {
        std::vector<MPI_Request> reqs;
        auto chunks=[](std::size_t n){ return n/INT_MAX+(n%INT_MAX!=0); };
        std::size_t total_reqs=0;
        for (const auto& [peer,buf]:recvs) total_reqs+=chunks(buf.size());
        for (const auto& [peer,buf]:sends) total_reqs+=chunks(buf.size());
        reqs.reserve(total_reqs);
        auto post=[&](T* ptr,std::size_t n,int peer,bool is_recv) {
            while (n) {
                const int c=static_cast<int>(std::min<std::size_t>(n,INT_MAX));
                auto& req=reqs.emplace_back();
                if (is_recv) MPI_Irecv(ptr,c,datatype<T>(),peer,tag,comm,&req);
                else MPI_Isend(ptr,c,datatype<T>(),peer,tag,comm,&req);
                ptr+=c; n-=static_cast<std::size_t>(c);
            }
        };
        for (auto& [peer,buf]:recvs) post(buf.data(),buf.size(),peer,true);
        for (auto& [peer,buf]:sends) post(buf.data(),buf.size(),peer,false);
        for (std::size_t i=0; i<reqs.size();) {
            const int n=static_cast<int>(std::min<std::size_t>(reqs.size()-i,INT_MAX));
            MPI_Waitall(n,reqs.data()+i,MPI_STATUSES_IGNORE);
            i+=static_cast<std::size_t>(n);
        }
    };
    std::map<int,std::vector<T>> send_bufs,recv_bufs;
    std::map<int,std::size_t> recv_sizes;
    for (const auto& [k,contributors] : senders) {
        int owner = first.at(k);
        if (rank!=owner && !aliases.count(k)) continue;
        auto dims = shape_fn(k);
        int n = count(dims);
        for (int r : contributors) {
            if (rank==r) {
                if (rank!=owner) {
                    const auto& parts = aliases.at(k);
                    auto& buf = send_bufs[owner];
                    const auto off = buf.size();
                    buf.resize(off+static_cast<std::size_t>(n));
                    if (parts.size()==1) {
                        std::copy_n(parts.front()->ptr(),n,buf.data()+off);
                    } else {
                        Tile partial(dims);
                        for (auto part : parts) partial += *part;
                        std::copy_n(partial.ptr(),n,buf.data()+off);
                    }
                }
            } else if (rank==owner) {
                recv_sizes[r] += static_cast<std::size_t>(n);
            }
        }
    }
    for (const auto& [peer,tot] : recv_sizes) recv_bufs[peer].resize(tot);
    post_coalesced(send_bufs,recv_bufs,0);
    std::map<int,std::size_t> recv_pos;
    std::map<Key,Tile> combined;
    for (const auto& [k,contributors] : senders) {
        int owner = first.at(k);
        if (rank!=owner) continue;
        auto dims = shape_fn(k);
        int n = count(dims);
        Tile sum(dims);
        for (int r : contributors) {
            if (r==rank) {
                for (auto part : aliases.at(k)) sum += *part;
            } else {
                const auto& buf = recv_bufs.at(r);
                auto& off = recv_pos[r];
                T* dst = sum.ptr();
                const T* src = buf.data()+off;
                for (int i=0; i<n; ++i) dst[i] += src[i];
                off += static_cast<std::size_t>(n);
            }
        }
        if (sum.norm(std::numeric_limits<double>::max()) > threshold)
            combined.emplace(k,std::move(sum));
    }
    keys.clear();
    for (const auto& it : combined) keys.push_back(it.first);
    std::vector<Key> retained;
    visit_keys(comm,rank,ranks,keys,[&](auto k,int){retained.push_back(k);});
    Store<T> result;
    result.owner = place(retained,ranks,weight);
    send_bufs.clear(); recv_bufs.clear();
    std::map<int,std::vector<std::pair<Key,int>>> recv_items;
    for (const auto& [k,to] : result.owner) {
        int from = first.at(k);
        if (rank!=from && rank!=to) continue;
        if (from==to) {
            result.local.insert(combined.extract(k));
        } else if (rank==from) {
            auto node = combined.extract(k);
            const int n = count(node.mapped().shape);
            auto& buf = send_bufs[to];
            const auto off = buf.size();
            buf.resize(off+static_cast<std::size_t>(n));
            std::copy_n(node.mapped().ptr(),n,buf.data()+off);
        } else {
            recv_items[from].emplace_back(k,count(shape_fn(k)));
        }
    }
    for (const auto& [peer,items] : recv_items) {
        std::size_t tot=0;
        for (const auto& [k,n] : items) tot+=static_cast<std::size_t>(n);
        recv_bufs[peer].resize(tot);
    }
    post_coalesced(send_bufs,recv_bufs,1);
    for (const auto& [peer,items] : recv_items) {
        const auto& buf = recv_bufs.at(peer);
        std::size_t off=0;
        for (const auto& [k,n] : items) {
            Tile tile(shape_fn(k));
            std::copy_n(buf.data()+off,n,tile.ptr());
            result.local.emplace(k,std::move(tile));
            off += static_cast<std::size_t>(n);
        }
    }
    return result;
}

template<class T>
Store<T> distribute(MPI_Comm comm,int rank,int ranks,Cell period,const Basis& ao,const Basis& aux,
                    Field f,const Native<T>& input,double threshold) {
    return distribute_shaped(comm,rank,ranks,period,
        [&](const Key& k) { return shape(f,k,ao,aux); },input,threshold);
}
} // namespace gdla::contractions::periodic_detail
