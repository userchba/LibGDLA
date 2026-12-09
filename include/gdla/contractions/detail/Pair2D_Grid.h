// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
// Distributed, oriented atom-pair blocks for real Gamma-point contractions.
#pragma once

#include <RI/global/Tensor.h>
#include <mpi.h>
#include <ddla/ddla_config.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ddla { class DdlaStream; }

namespace gdla::contractions::detail {

using RI::Tensor;
using RI::Shape_Vector;

class Pair2D_Grid {
public:
    using Key = std::pair<int,int>;
    using Map = std::map<Key,Tensor<double>>;
    using Atoms = std::vector<int>;
    enum class Scope { Row, Column, RowShared, ColumnShared, Global, General };

    enum class AtomOrder { ById, AsGiven };

    // Each atom may have an arbitrary integer ID. Distribution is cyclic over its ordinal.
    Pair2D_Grid(MPI_Comm comm, const Atoms& atoms, AtomOrder order = AtomOrder::ById) : atoms_(atoms) {
        MPI_Comm_rank(comm, &rank_);
        MPI_Comm_size(comm, &size_);
        int dims[2]{};
        MPI_Dims_create(size_, 2, dims);
        nr_ = dims[0]; nc_ = dims[1];
        r_ = rank_ / nc_; c_ = rank_ % nc_;
        if (order == AtomOrder::ById) std::sort(atoms_.begin(), atoms_.end());
        check_collective(comm, atoms_.size() > INT_MAX, "Pair2D atom count exceeds the supported MPI count");
        int root_count = static_cast<int>(atoms_.size());
        MPI_Bcast(&root_count, 1, MPI_INT, 0, comm);
        Atoms root_atoms(root_count);
        if (rank_ == 0) root_atoms = atoms_;
        MPI_Bcast(root_atoms.data(), root_count, MPI_INT, 0, comm);
        for (std::size_t i = 0; i < atoms_.size(); ++i) {
            index_.emplace(atoms_[i], i);
            if (static_cast<int>(i % nr_) == r_) rows_.push_back(atoms_[i]);
            if (static_cast<int>(i % nc_) == c_) cols_.push_back(atoms_[i]);
        }
        check_collective(comm, atoms_ != root_atoms || index_.size() != atoms_.size(),
                         "Inconsistent or duplicate Pair2D atom identifiers");
        MPI_Comm_dup(comm, &comm_); // isolate the ring packet tags from the caller
        MPI_Comm_split(comm_, r_, c_, &row_);
        MPI_Comm_split(comm_, c_, r_, &col_);
    }
    Pair2D_Grid(const Pair2D_Grid&) = delete;
    Pair2D_Grid& operator=(const Pair2D_Grid&) = delete;
    ~Pair2D_Grid() {
        int finalized;
        MPI_Finalized(&finalized);
        device_transport_.reset();
        if (!finalized) { MPI_Comm_free(&row_); MPI_Comm_free(&col_); MPI_Comm_free(&comm_); }
    }
    std::shared_ptr<ddla::DdlaStream> &device_transport() const { return device_transport_; }
    MPI_Comm comm() const { return comm_; }
    int rank() const { return rank_; }
    int size() const { return size_; }
    int nrows() const { return nr_; }
    int ncols() const { return nc_; }
    int myrow() const { return r_; }
    int mycol() const { return c_; }
    const Atoms& atoms() const { return atoms_; }
    const Atoms& row_atoms() const { return rows_; }
    const Atoms& col_atoms() const { return cols_; }
    int owner(int i, int j) const {
        return static_cast<int>(index_.at(i) % nr_) * nc_ + static_cast<int>(index_.at(j) % nc_);
    }

    // Period one folds every translation into cell zero. Sum contributions before the
    // pinned LibRI max-norm screen. Tensor copy-on-add protects input buffers on aliases.
    template<class InputMap>
    Map distribute(const InputMap& input, double threshold) const {
        Map local;
        bool invalid = false;
        for (const auto& left : input) {
            for (const auto& pair : left.second) {
                // An empty tensor is an absent block, as in the input screen.
                if (pair.second.empty()) continue;
                Key key{left.first, pair.first.first};
                if (!index_.count(key.first) || !index_.count(key.second) || !valid(pair.second)) {
                    invalid = true;
                    continue;
                }
                add(local, key, pair.second, invalid);
            }
        }
        check_collective(comm_, invalid, "Invalid input atom, shape or duplicate in Pair2D redistribution");
        auto owned = to_owners(local);
        for (auto it = owned.begin(); it != owned.end();) {
            const auto& t = it->second;
            if (t.norm(std::numeric_limits<double>::max()) > threshold) ++it;
            else it = owned.erase(it);
        }
        return owned;
    }

    // Route physical keys without another screen or a caller-side tensor copy.
    Map to_owners(const Map& local) const {
        std::vector<Refs> outgoing(size_);
        for (const auto& e : local) outgoing[owner(e.first.first, e.first.second)].push_back(&e);
        return exchange(comm_, outgoing);
    }

    // Row: local first-axis ownership, identical requests on each row. Column: the dual.
    // *Shared: the same request within that group, but either index may use the opposite
    // ownership axis. Route the sparse tile along the other subgroup before sharing it.
    // All ranks call these methods in identical scope/order, even for an empty local tile.
    Map panel(const Map& source, const Atoms& first, const Atoms& second,
              Scope scope = Scope::General) const {
        if (size_ == 1) return subset(source, first, second);
        switch (scope) {
            case Scope::Row: return share(row_, subset(source, first, second));
            case Scope::Column: return share(col_, subset(source, first, second));
            case Scope::RowShared: return share(row_, pull(col_, source, first, second));
            case Scope::ColumnShared: return share(col_, pull(row_, source, first, second));
            case Scope::Global: return share(comm_, subset(source, first, second));
            case Scope::General: return pull(comm_, source, first, second);
        }
        throw std::logic_error("Unknown Pair2D panel scope");
    }

    // A one-atom strip in row_atoms()/col_atoms() order. Repeated offsets denote
    // screened-out tiles. Caller-owned buffers can be reused across inner atoms.
    struct PackedPanel {
        std::vector<unsigned long long> offsets;
        std::vector<double> values;
    };

    MPI_Comm panel_group(bool row) const { return row ? row_ : col_; }
    int panel_root(int atom, bool row) const { return static_cast<int>(index_.at(atom) % (row ? nc_ : nr_)); }

    void pack_local_map(const Map &field, int atom, bool row, bool aux_last, PackedPanel &out) const {
        pack_strip(field, row ? rows_ : cols_, atom, !row, false, aux_last, out);
    }

    // Natural strips have one owner on their process row or column. Allow the
    // owner to pack directly from either a sparse Map or a contiguous mirror.
    template<class Pack>
    void natural_panel(int k, Scope scope, PackedPanel& out, Pack pack_on_owner) const {
        const bool row = scope == Scope::Row;
        if (!row && scope != Scope::Column)
            throw std::invalid_argument("Expected a natural row or column panel");
        const int participants = row ? nc_ : nr_;
        const int root = static_cast<int>(index_.at(k) % participants);
        const int coord = row ? c_ : r_;
        const auto& axis = row ? rows_ : cols_;
        if (coord == root) pack_on_owner(axis);
        if (participants == 1) return;
        if (coord != root) out.offsets.resize(axis.size()+1);
        auto broadcast = [&](auto* p, int n, MPI_Datatype type) {
            MPI_Bcast(p,n,type,root,row ? row_ : col_);
        };
        transfer(out.offsets,MPI_UNSIGNED_LONG_LONG,broadcast);
        if (coord != root) out.values.resize(out.offsets.back());
        transfer(out.values,MPI_DOUBLE,broadcast);
    }

    void atom_panel(const Map& owned, int k, Scope scope, PackedPanel& out,
                    bool swap01 = false, bool aux_last = false) const {
        const bool row = scope == Scope::Row || scope == Scope::RowShared;
        const bool shared = scope == Scope::RowShared || scope == Scope::ColumnShared;
        if (!row && scope != Scope::Column && scope != Scope::ColumnShared)
            throw std::invalid_argument("Invalid scope for an atom strip");
        const auto& axis = row ? rows_ : cols_;
        const bool k_first = scope == Scope::Column || scope == Scope::RowShared;
        if (!shared) {
            natural_panel(k,scope,out,[&](const Atoms& atoms) {
                pack_strip(owned,atoms,k,k_first,swap01,aux_last,out);
            });
            return;
        }
        if (nr_ != nc_) {
            // Here a transposed strip can have several source owners.
            const auto got = k_first ? panel(owned, Atoms{k}, axis, scope)
                                     : panel(owned, axis, Atoms{k}, scope);
            pack_strip(got, axis, k, k_first, swap01, aux_last, out);
            return;
        }

        const int ord = static_cast<int>(index_.at(k));
        const MPI_Comm group = row ? row_ : col_;
        const int coord = row ? c_ : r_;
        // Natural strips have a single owner within each process row/column.
        // For transposed strips on square grids, forward each owner's *packed*
        // strip to its diagonal rank before broadcasting along the other axis.
        const int root = row ? r_ : c_;
        const MPI_Comm cross = row ? col_ : row_;
        const int cross_coord = row ? r_ : c_;
        const int src = ord % nr_, dst = coord;
        if (cross_coord == src)
            pack_strip(owned, row ? cols_ : rows_, k, k_first, swap01, aux_last, out);
        if (src != dst && (cross_coord == src || cross_coord == dst)) {
            const bool sending = cross_coord == src;
            if (!sending) out.offsets.resize(axis.size()+1);
            auto route = [&](auto* p, int n, MPI_Datatype type) {
                if (sending) MPI_Send(p,n,type,dst,2,cross);
                else MPI_Recv(p,n,type,src,2,cross,MPI_STATUS_IGNORE);
            };
            transfer(out.offsets, MPI_UNSIGNED_LONG_LONG, route);
            if (!sending) out.values.resize(out.offsets.back());
            transfer(out.values, MPI_DOUBLE, route);
        }
        if ((row ? nc_ : nr_) == 1) return;
        if (coord != root) out.offsets.resize(axis.size()+1);
        auto broadcast = [&](auto* p, int n, MPI_Datatype type) {
            MPI_Bcast(p,n,type,root,group);
        };
        transfer(out.offsets, MPI_UNSIGNED_LONG_LONG, broadcast);
        if (coord != root) out.values.resize(out.offsets.back());
        transfer(out.values, MPI_DOUBLE, broadcast);
    }

private:
    mutable std::shared_ptr<ddla::DdlaStream> device_transport_;
    using Bytes = std::vector<unsigned char>;
    using Refs = std::vector<const Map::value_type*>;
    struct Header { std::int32_t i, j; std::uint64_t extent[4]; };
    using Size = unsigned long long;
    MPI_Comm comm_, row_, col_;
    int rank_,size_,nr_,nc_,r_,c_;
    Atoms atoms_,rows_,cols_;
    std::map<int,std::size_t> index_;


    template<class T, class Operation>
    static void transfer(std::vector<T>& data, MPI_Datatype type, Operation op) {
        for (std::size_t i=0; i<data.size();) {
            const int count = static_cast<int>(std::min<std::size_t>(INT_MAX,data.size()-i));
            op(data.data()+i,count,type);
            i += count;
        }
    }

    static void pack_strip(const Map& source, const Atoms& axis, int k,
                           bool k_first, bool swap01, bool aux_last, PackedPanel& out) {
        std::vector<const Tensor<double>*> tiles(axis.size(),nullptr);
        out.offsets.resize(axis.size()+1);
        out.offsets[0] = 0;
        for (std::size_t i=0; i<axis.size(); ++i) {
            const auto it=source.find(k_first ? Key{k,axis[i]} : Key{axis[i],k});
            if (it!=source.end()) tiles[i]=&it->second;
            out.offsets[i+1]=out.offsets[i]+(tiles[i] ? tiles[i]->shape.get_shape_all() : 0);
        }
        out.values.resize(out.offsets.back());
        #pragma omp parallel for schedule(static) if(out.values.size()>65536)
        for (std::size_t i=0; i<axis.size(); ++i) {
            if (!tiles[i] || out.offsets[i]==out.offsets[i+1]) continue;
            const auto& t = *tiles[i];
            double* dest = out.values.data()+out.offsets[i];
            if (aux_last) {
                // Reorder C[u,p,q] to C[p,q,u] once on its source rank.
                const auto u=t.shape[0], pq=t.shape[1]*t.shape[2];
                for (std::size_t j=0; j<pq; ++j) for (std::size_t i=0; i<u; ++i)
                    dest[j*u+i]=t.ptr()[i*pq+j];
            } else if (swap01) {
                const auto n0=t.shape[0], n1=t.shape[1], n2=t.shape[2];
                for (std::size_t a=0; a<n0; ++a) for (std::size_t b=0; b<n1; ++b)
                    std::copy_n(t.ptr()+(a*n1+b)*n2,n2,dest+(b*n0+a)*n2);
            } else {
                std::copy_n(t.ptr(),out.offsets[i+1]-out.offsets[i],dest);
            }
        }
    }

    static bool valid(const Tensor<double>& block) {
        const auto& s = block.shape;
        return block.data && s.size() >= 1 && s.size() <= 4
            && std::find(s.begin(), s.end(), 0) == s.end()
            && s.get_shape_all() == block.data->size();
    }
    static void check_collective(MPI_Comm group, bool local_bad, const char* message) {
        int bad = local_bad, any = 0;
        MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, group);
        if (any) throw std::invalid_argument(message);
    }
    static void add(Map& target, const Key& key, const Tensor<double>& t, bool& invalid) {
        auto inserted = target.emplace(key,t);
        if (inserted.second) return;
        auto& current = inserted.first->second;
        if (current.shape.size() != t.shape.size()
            || !std::equal(t.shape.begin(), t.shape.end(), current.shape.begin())) {
            invalid = true;
            return;
        }
        if (current.data.use_count() != 1) current = current.copy();
        current += t;
    }

    static Map subset(const Map& source, const Atoms& first, const Atoms& second) {
        Map result;
        for (int i : first) for (int j : second) {
            auto it = source.find({i,j});
            if (it != source.end()) result.insert(*it);
        }
        return result;
    }

    static std::size_t wire_bytes(const Tensor<double>& t) {
        return sizeof(Header) + t.shape.get_shape_all() * sizeof(double);
    }
    static Bytes pack(const Refs& entries, std::size_t begin, std::size_t end) {
        std::size_t bytes = 0;
        for (auto i = begin; i < end; ++i) bytes += wire_bytes(entries[i]->second);
        Bytes out(bytes);
        auto* p = out.data();
        for (auto i = begin; i < end; ++i) {
            const auto& entry = *entries[i];
            Header h{};
            h.i = entry.first.first; h.j = entry.first.second;
            std::copy(entry.second.shape.begin(), entry.second.shape.end(), h.extent);
            std::memcpy(p, &h, sizeof(h)); p += sizeof(h);
            const auto n = entry.second.shape.get_shape_all() * sizeof(double);
            std::memcpy(p, entry.second.ptr(), n); p += n;
        }
        return out;
    }
    static void unpack(const unsigned char* p, std::size_t left, Map& result, bool& invalid) {
        while (left) {
            Header h{};
            if (left < sizeof(h)) throw std::logic_error("Truncated Pair2D header");
            std::memcpy(&h, p, sizeof(h)); p += sizeof(h); left -= sizeof(h);
            auto end = std::find(h.extent, h.extent+4, 0);
            std::vector<std::size_t> shape(h.extent,end);
            Tensor<double> t{Shape_Vector(shape)};
            const auto n = t.shape.get_shape_all() * sizeof(double);
            if (n > left) throw std::logic_error("Truncated Pair2D tensor");
            std::memcpy(t.ptr(), p, n); p += n; left -= n;
            add(result, {h.i,h.j}, t, invalid);
        }
    }
    static void sendrecv_bytes(MPI_Comm group, int dest, int src, const Bytes& send, Bytes& recv) {
        Size out = send.size(), in = 0;
        MPI_Sendrecv(&out,1,MPI_UNSIGNED_LONG_LONG,dest,0,&in,1,MPI_UNSIGNED_LONG_LONG,src,0,group,MPI_STATUS_IGNORE);
        recv.resize(in);
        // Separate chunk counts allow asymmetrically sized send/receive, including a
        // single tensor larger than MPI-3's int count limit, without extra collectives.
        std::vector<MPI_Request> req;
        for (std::size_t i=0; i<recv.size();) {
            int n = static_cast<int>(std::min<std::size_t>(INT_MAX, recv.size()-i));
            MPI_Request r; MPI_Irecv(recv.data()+i,n,MPI_BYTE,src,1,group,&r); req.push_back(r); i += n;
        }
        for (std::size_t i=0; i<send.size();) {
            int n = static_cast<int>(std::min<std::size_t>(INT_MAX, send.size()-i));
            MPI_Request r; MPI_Isend(send.data()+i,n,MPI_BYTE,dest,1,group,&r); req.push_back(r); i += n;
        }
        if (!req.empty()) MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    }
    static Map exchange(MPI_Comm group, const std::vector<Refs>& send) {
        int n, me;
        MPI_Comm_size(group,&n); MPI_Comm_rank(group,&me);
        Map result;
        bool invalid = false;
        for (const auto* e : send[me]) add(result, e->first, e->second, invalid);
        if (n == 1) return result;
        constexpr std::size_t cap = 4u * 1024u * 1024u;
        std::vector<std::vector<std::size_t>> ends(n);
        std::vector<int> rounds(n,0), maximum(n,0);
        for (int step=1; step<n; ++step) {
            const int dest = (me+step)%n;
            const auto& entries = send[dest];
            std::size_t bytes=0;
            for (std::size_t i=0; i<entries.size(); ++i) {
                const auto next = wire_bytes(entries[i]->second);
                if (bytes && (bytes >= cap || next > cap-bytes)) { ends[step].push_back(i); bytes=0; }
                bytes += next;
            }
            if (!entries.empty()) ends[step].push_back(entries.size());
            rounds[step] = static_cast<int>(ends[step].size());
        }
        MPI_Allreduce(rounds.data(),maximum.data(),n,MPI_INT,MPI_MAX,group);
        for (int step=1; step<n; ++step) {
            const int dest=(me+step)%n, src=(me-step+n)%n;
            std::size_t begin=0;
            for (int k=0; k<maximum[step]; ++k) {
                const auto end = k < rounds[step] ? ends[step][k] : begin;
                const auto packet=pack(send[dest], begin, end);
                Bytes recv;
                sendrecv_bytes(group,dest,src,packet,recv);
                unpack(recv.data(),recv.size(),result,invalid);
                begin=end;
            }
        }
        check_collective(group, invalid, "Inconsistent shapes for duplicate Pair2D atom pair");
        return result;
    }

    // Sparse packet exchange in precisely the tiles each peer requested. Only atom ID
    // vectors are allgathered. No request bitmap over the global pair space is retained.
    static Map pull(MPI_Comm group,const Map& source,const Atoms& first,const Atoms& second) {
        int n;
        MPI_Comm_size(group,&n);
        if (n == 1) return subset(source, first, second);
        Atoms lhs = first, rhs = second;
        for (auto* axis : {&lhs,&rhs}) {
            if (!std::is_sorted(axis->begin(),axis->end())) std::sort(axis->begin(),axis->end());
            axis->erase(std::unique(axis->begin(),axis->end()),axis->end());
        }
        Atoms request{static_cast<int>(lhs.size())};
        request.insert(request.end(),lhs.begin(),lhs.end());
        request.insert(request.end(),rhs.begin(),rhs.end());
        const int count=static_cast<int>(request.size());
        std::vector<int> counts(n),offsets(n);
        MPI_Allgather(&count,1,MPI_INT,counts.data(),1,MPI_INT,group);
        std::size_t total=0;
        for (int q=0;q<n;++q) {
            if (total + counts[q] > INT_MAX) throw std::length_error("Pair2D panel request exceeds MPI displacement limit");
            offsets[q]=static_cast<int>(total); total+=counts[q];
        }
        Atoms all(total);
        MPI_Allgatherv(request.data(),count,MPI_INT,all.data(),counts.data(),offsets.data(),MPI_INT,group);
        std::vector<Refs> send(n);
        for (int q=0;q<n;++q) {
            auto first_begin=all.begin()+offsets[q]+1;
            auto second_begin=first_begin+all[offsets[q]];
            auto end=all.begin()+offsets[q]+counts[q];
            for (auto i=first_begin;i!=second_begin;++i) for (auto j=second_begin;j!=end;++j) {
                auto it=source.find({*i,*j});
                if (it!=source.end()) send[q].push_back(&*it);
            }
        }
        return exchange(group,send);
    }

    // The subgroup contributes parts of one requested sparse tile. Use a single
    // Allgatherv in the normal case and bounded MPI counts for exceptionally large tiles.
    static Map share(MPI_Comm group, Map local) {
        int n,me;
        MPI_Comm_size(group,&n); MPI_Comm_rank(group,&me);
        if (n==1) return local;
        Refs refs;
        for (const auto& e : local) refs.push_back(&e);
        const Bytes packed=pack(refs,0,refs.size());
        Size mine=packed.size();
        std::vector<Size> sizes(n);
        MPI_Allgather(&mine,1,MPI_UNSIGNED_LONG_LONG,sizes.data(),1,MPI_UNSIGNED_LONG_LONG,group);
        Size total=0;
        for (auto s : sizes) total+=s;
        bool invalid=false;
        if (total <= INT_MAX) {
            std::vector<int> counts(n),offsets(n);
            int offset=0;
            for (int q=0;q<n;++q) { counts[q]=static_cast<int>(sizes[q]); offsets[q]=offset; offset+=counts[q]; }
            Bytes all(total);
            MPI_Allgatherv(packed.data(),static_cast<int>(mine),MPI_BYTE,all.data(),counts.data(),offsets.data(),MPI_BYTE,group);
            for (int q=0;q<n;++q) if (q!=me && counts[q])
                unpack(all.data()+offsets[q],counts[q],local,invalid);
        } else {
            for (int q=0;q<n;++q) {
                Bytes received(q==me ? 0 : sizes[q]);
                for (Size off=0; off<sizes[q];) {
                    const int chunk=static_cast<int>(std::min<Size>(INT_MAX,sizes[q]-off));
                    void* data=q==me ? const_cast<unsigned char*>(packed.data()+off) : received.data()+off;
                    MPI_Bcast(data,chunk,MPI_BYTE,q,group); off+=chunk;
                }
                if (q!=me) unpack(received.data(),received.size(),local,invalid);
            }
        }
        if (invalid) throw std::logic_error("Non-unique Pair2D panel contributions");
        return local;
    }
};
} // namespace gdla::contractions::detail
