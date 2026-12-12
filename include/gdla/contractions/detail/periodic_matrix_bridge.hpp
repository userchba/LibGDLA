// Direct bridge between PeriodicLoop3 (CPU/GPU) and gdla::Matrix<T>
// supporting all 4 (Storage::{Dense, Tiled} x Partition::{Fixed, AtomPair}) formats.
// GPU <-> GPU transfers execute Device-to-Device via copy_chi_tiles + PeriodicCCL
// without host round-trips.
#pragma once
#include "../../matrix.hpp"
#include "periodic_loop3_core.hpp"
#include <gdla/gdla_config.h>
#if DDLA_HAS_GPU
#include "periodic_loop3_gpu.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gdla::contractions::periodic_detail {

struct AxisSlice {
    int block;      // Matrix block ordinal
    int sub_start;  // Offset inside atomic tile [0, atom_width)
    int blk_start;  // Offset inside Matrix block [0, axis.width(block))
    int len;        // Overlap length
};

// Map each atom ID in basis to its intersecting Matrix::Axis block slices.
inline std::map<int, std::vector<AxisSlice>> build_axis_slices(
    const Basis& basis, const Axis& axis, Partition partition) {
    std::map<int, std::vector<AxisSlice>> result;
    if (partition == Partition::AtomPair) {
        if (axis.blocks() != int(basis.size()))
            throw std::invalid_argument("AtomPair Matrix axis block count does not match PeriodicLoop3 basis");
        for (int b = 0; b < axis.blocks(); ++b) {
            const int atom = axis.id(b);
            const auto it = basis.find(atom);
            if (it == basis.end() || int(it->second) != axis.width(b))
                throw std::invalid_argument("AtomPair Matrix axis IDs or widths do not match PeriodicLoop3 basis");
            result[atom].push_back({b, 0, 0, axis.width(b)});
        }
        return result;
    }

    // Partition::Fixed: atoms are laid out contiguously in ascending atom-ID order.
    std::size_t total = 0;
    for (const auto& [atom, w] : basis) total += w;
    if (total != std::size_t(axis.size()))
        throw std::invalid_argument("Fixed Matrix axis extent does not match PeriodicLoop3 basis total");

    int pos = 0;
    int blk = 0;
    const int nblk = axis.blocks();
    for (const auto& [atom, w_sz] : basis) {
        const int w = int(w_sz);
        const int end = pos + w;
        while (blk < nblk && axis.offset(blk) + axis.width(blk) <= pos) ++blk;
        int b = blk;
        auto& slices = result[atom];
        while (b < nblk && axis.offset(b) < end) {
            const int b_start = axis.offset(b);
            const int b_end = b_start + axis.width(b);
            const int lo = std::max(pos, b_start);
            const int hi = std::min(end, b_end);
            if (hi > lo)
                slices.push_back({b, lo - pos, lo - b_start, hi - lo});
            if (b_end <= end) ++b;
            else break;
        }
        pos = end;
    }
    return result;
}

// Translate rank indices from grid_comm to loop_comm.
inline std::vector<int> translate_grid_ranks(MPI_Comm loop_comm, MPI_Comm grid_comm, int ranks) {
    int grid_size = 0;
    MPI_Comm_size(grid_comm, &grid_size);
    if (grid_size != ranks)
        throw std::invalid_argument("Matrix Grid communicator size must match PeriodicLoop3 communicator size");
    MPI_Group loop_grp = MPI_GROUP_NULL, grid_grp = MPI_GROUP_NULL;
    MPI_Comm_group(loop_comm, &loop_grp);
    MPI_Comm_group(grid_comm, &grid_grp);
    std::vector<int> src(ranks), dst(ranks, MPI_UNDEFINED);
    for (int r = 0; r < ranks; ++r) src[r] = r;
    MPI_Group_translate_ranks(grid_grp, ranks, src.data(), loop_grp, dst.data());
    MPI_Group_free(&grid_grp);
    MPI_Group_free(&loop_grp);
    for (int r : dst) {
        if (r == MPI_UNDEFINED || r < 0 || r >= ranks)
            throw std::invalid_argument("Matrix Grid communicator must contain the same processes as PeriodicLoop3");
    }
    return dst;
}

template<class T>
inline T maybe_conj(const T& x, bool do_conj) {
    if constexpr (std::is_same_v<T, std::complex<double>>) {
        return do_conj ? std::conj(x) : x;
    } else {
        (void)do_conj;
        return x;
    }
}

template<class T>
inline void copy_rect_host(const T* src, std::size_t src_rs, std::size_t src_cs,
                           T* dst, std::size_t dst_rs, std::size_t dst_cs,
                           int len_r, int len_c, bool do_conj = false) {
    for (int i = 0; i < len_r; ++i) {
        const T* sr = src + std::size_t(i) * src_rs;
        T* dr = dst + std::size_t(i) * dst_rs;
        if (!do_conj && src_cs == 1 && dst_cs == 1) {
            std::copy_n(sr, len_c, dr);
        } else {
            for (int j = 0; j < len_c; ++j)
                dr[std::size_t(j) * dst_cs] = maybe_conj(sr[std::size_t(j) * src_cs], do_conj);
        }
    }
}

template<class T>
inline void zero_matrix_host(Matrix<T>& out) {
    if (out.storage() == Storage::Dense) {
        auto& d = out.local_dense();
        std::fill(d.begin(), d.end(), T{});
    } else {
        out.for_each_local_tile([&](int r, int c) {
            T* p = out.tile_data(r, c);
            if (p) std::fill_n(p, std::size_t(out.physical_rows(r)) * out.physical_cols(c), T{});
        });
    }
}

template<class T>
inline Store<T> import_matrix_cpu(MPI_Comm comm, int rank, int ranks,
                                  const Cell& period, const Cell& raw_cell,
                                  const Basis& row_basis, const Basis& col_basis,
                                  const Matrix<T>& matrix, double threshold,
                                  Verdict& verdict) {
    if (matrix.on_device())
        throw std::invalid_argument("CPU PeriodicLoop3 cannot directly import a GPU-resident Matrix");
    if (matrix.structure() == Structure::Triangular)
        throw std::invalid_argument("PeriodicLoop3 Matrix import requires General or Hermitian structure");

    const Cell cell = displacement(raw_cell, {0, 0, 0}, {0, 0, 0}, period);
    std::vector<int> grid_to_loop;
    std::map<int, std::vector<AxisSlice>> row_slices, col_slices;
    verdict.run([&] {
        grid_to_loop = translate_grid_ranks(comm, matrix.grid().comm(), ranks);
        row_slices = build_axis_slices(row_basis, matrix.rows(), matrix.partition());
        col_slices = build_axis_slices(col_basis, matrix.cols(), matrix.partition());
    });
    verdict.agree();

    const bool is_dense = (matrix.storage() == Storage::Dense);
    const bool is_herm = (matrix.structure() == Structure::Hermitian);

    // Determine globally present atomic pairs (a, b) without O(N_atom^2) metadata for sparse Tiled matrices.
    std::vector<Key> keys;
    if (is_dense) {
        verdict.run([&] {
            keys.reserve(row_basis.size() * col_basis.size());
            for (const auto& [a, _] : row_basis)
                for (const auto& [b, __] : col_basis)
                    keys.push_back(Key{a, b, cell[0], cell[1], cell[2]});
        });
        verdict.agree();
    } else {
        std::vector<Key> local_keys;
        verdict.run([&] {
            std::unordered_map<int, std::vector<int>> row_blk_atoms, col_blk_atoms;
            for (const auto& [a, slices] : row_slices)
                for (const auto& s : slices) row_blk_atoms[s.block].push_back(a);
            for (const auto& [b, slices] : col_slices)
                for (const auto& s : slices) col_blk_atoms[s.block].push_back(b);
            std::set<Key> local_set;
            matrix.for_each_local_tile([&](int r_blk, int c_blk) {
                if (matrix.stored_side(r_blk, c_blk)) {
                    auto rit = row_blk_atoms.find(r_blk);
                    auto cit = col_blk_atoms.find(c_blk);
                    if (rit != row_blk_atoms.end() && cit != col_blk_atoms.end()) {
                        for (int a : rit->second)
                            for (int b : cit->second)
                                local_set.insert(Key{a, b, cell[0], cell[1], cell[2]});
                    }
                }
                if (is_herm && !matrix.stored_side(c_blk, r_blk)) {
                    auto rit = row_blk_atoms.find(c_blk);
                    auto cit = col_blk_atoms.find(r_blk);
                    if (rit != row_blk_atoms.end() && cit != col_blk_atoms.end()) {
                        for (int a : rit->second)
                            for (int b : cit->second)
                                local_set.insert(Key{a, b, cell[0], cell[1], cell[2]});
                    }
                }
            });
            local_keys.assign(local_set.begin(), local_set.end());
        });
        verdict.agree();
        std::set<Key> global_set;
        visit_keys(comm, rank, ranks, local_keys, [&](const Key& k, int) {
            verdict.run([&] { global_set.insert(k); });
        });
        verdict.run([&] { keys.assign(global_set.begin(), global_set.end()); });
        verdict.agree();
    }

    Directory owner;
    verdict.run([&] {
        // CPU balances bytes; interleaved batches keep every owner busy.
        owner = place(keys, ranks, [&](const Key& k) {
            return sizeof(T) * row_basis.at(k[0]) * col_basis.at(k[1]);
        });
    });
    verdict.agree();

    struct RecvItem {
        Key key;
        int sub_r, sub_c, len_r, len_c;
    };
    Store<T> out;
    out.owner = owner;
    std::map<int, std::vector<T>> send_bufs, recv_bufs;
    std::map<int, std::vector<RecvItem>> recv_items;
    std::vector<MPI_Request> requests;

    verdict.run([&] {
        for (const auto& [k, dst_rank] : owner) {
            const int a = k[0], b = k[1];
            const std::size_t nr = row_basis.at(a), nc = col_basis.at(b);
            if (dst_rank == rank)
                out.local.try_emplace(k, RI::Shape_Vector{nr, nc});
            for (const auto& rs : row_slices.at(a)) {
                for (const auto& cs : col_slices.at(b)) {
                    const bool direct = matrix.stored_side(rs.block, cs.block);
                    if (!direct && !is_herm) continue;
                    const int mb_r = direct ? rs.block : cs.block;
                    const int mb_c = direct ? cs.block : rs.block;
                    const int src_rank = grid_to_loop[matrix.owner(mb_r, mb_c)];
                    const bool conj_t = !direct;
                    const std::size_t elems = std::size_t(rs.len) * cs.len;
                    if (src_rank == rank && dst_rank == rank) {
                        const T* sp = nullptr;
                        std::size_t s_rs = 0, s_cs = 0;
                        if (is_dense) {
                            const std::size_t lld = std::size_t(matrix.leading_dimension());
                            const T* base = matrix.dense_data() + matrix.local_dense_offset(mb_r, mb_c);
                            sp = base + (direct ? (rs.blk_start + std::size_t(cs.blk_start) * lld)
                                                : (cs.blk_start + std::size_t(rs.blk_start) * lld));
                            s_rs = direct ? 1 : lld;
                            s_cs = direct ? lld : 1;
                        } else {
                            const T* tile = matrix.tile_data(mb_r, mb_c);
                            if (!tile) continue;
                            const std::size_t pc = std::size_t(matrix.physical_cols(mb_c));
                            sp = tile + (direct ? (std::size_t(rs.blk_start) * pc + cs.blk_start)
                                                : (std::size_t(cs.blk_start) * pc + rs.blk_start));
                            s_rs = direct ? pc : 1;
                            s_cs = direct ? 1 : pc;
                        }
                        T* dp = out.local.at(k).ptr() + std::size_t(rs.sub_start) * nc + cs.sub_start;
                        copy_rect_host(sp, s_rs, s_cs, dp, nc, 1, rs.len, cs.len, conj_t);
                    } else if (src_rank == rank) {
                        auto& buf = send_bufs[dst_rank];
                        const std::size_t off = buf.size();
                        buf.resize(off + elems, T{});
                        if (is_dense) {
                            const std::size_t lld = std::size_t(matrix.leading_dimension());
                            const T* base = matrix.dense_data() + matrix.local_dense_offset(mb_r, mb_c);
                            const T* sp = base + (direct ? (rs.blk_start + std::size_t(cs.blk_start) * lld)
                                                         : (cs.blk_start + std::size_t(rs.blk_start) * lld));
                            copy_rect_host(sp, direct ? 1 : lld, direct ? lld : 1,
                                           buf.data() + off, std::size_t(cs.len), 1, rs.len, cs.len, conj_t);
                        } else if (const T* tile = matrix.tile_data(mb_r, mb_c)) {
                            const std::size_t pc = std::size_t(matrix.physical_cols(mb_c));
                            const T* sp = tile + (direct ? (std::size_t(rs.blk_start) * pc + cs.blk_start)
                                                         : (std::size_t(cs.blk_start) * pc + rs.blk_start));
                            copy_rect_host(sp, direct ? pc : 1, direct ? 1 : pc,
                                           buf.data() + off, std::size_t(cs.len), 1, rs.len, cs.len, conj_t);
                        }
                    } else if (dst_rank == rank) {
                        recv_items[src_rank].push_back({k, rs.sub_start, cs.sub_start, rs.len, cs.len});
                    }
                }
            }
        }
        auto chunks = [](std::size_t n) { return n / INT_MAX + (n % INT_MAX != 0); };
        std::size_t msgs = 0;
        for (const auto& [peer, items] : recv_items) {
            std::size_t tot = 0;
            for (const auto& it : items) tot += std::size_t(it.len_r) * it.len_c;
            recv_bufs[peer].resize(tot);
            msgs += chunks(tot);
        }
        for (const auto& [peer, buf] : send_bufs) msgs += chunks(buf.size());
        requests.reserve(msgs);
    });
    verdict.agree();

    auto post = [&](T* ptr, std::size_t n, int peer, bool recv) {
        while (n) {
            const int c = int(std::min<std::size_t>(n, INT_MAX));
            auto& req = requests.emplace_back();
            if (recv) MPI_Irecv(ptr, c, datatype<T>(), peer, 7, comm, &req);
            else MPI_Isend(ptr, c, datatype<T>(), peer, 7, comm, &req);
            ptr += c;
            n -= std::size_t(c);
        }
    };
    for (auto& [peer, buf] : recv_bufs) post(buf.data(), buf.size(), peer, true);
    for (auto& [peer, buf] : send_bufs) post(buf.data(), buf.size(), peer, false);
    for (std::size_t i = 0; i < requests.size();) {
        const int n = int(std::min<std::size_t>(requests.size() - i, INT_MAX));
        MPI_Waitall(n, requests.data() + i, MPI_STATUSES_IGNORE);
        i += std::size_t(n);
    }

    verdict.run([&] {
        for (const auto& [peer, items] : recv_items) {
            const auto& buf = recv_bufs.at(peer);
            std::size_t off = 0;
            for (const auto& it : items) {
                const std::size_t nc = col_basis.at(it.key[1]);
                T* dp = out.local.at(it.key).ptr() + std::size_t(it.sub_r) * nc + it.sub_c;
                copy_rect_host(buf.data() + off, std::size_t(it.len_c), 1, dp, nc, 1, it.len_r, it.len_c);
                off += std::size_t(it.len_r) * it.len_c;
            }
        }
    });
    verdict.agree();

    // Unified threshold screening matching distribute_shaped: max-norm > threshold (including zero blocks at threshold == 0).
    std::vector<Key> kept_local;
    verdict.run([&] {
        kept_local.reserve(out.local.size());
        for (auto it = out.local.begin(); it != out.local.end(); ) {
            if (it->second.norm(std::numeric_limits<double>::max()) > threshold) {
                kept_local.push_back(it->first);
                ++it;
            } else {
                it = out.local.erase(it);
            }
        }
    });
    verdict.agree();
    Directory kept_owner;
    visit_keys(comm, rank, ranks, kept_local, [&](const Key& k, int r) {
        verdict.run([&] { kept_owner[k] = r; });
    });
    verdict.agree();
    out.owner = std::move(kept_owner);
    return out;
}

template<class T>
inline void export_matrix_cpu(MPI_Comm comm, int rank, int ranks,
                              const Cell& period, const Cell& raw_cell,
                              const Basis& row_basis, const Basis& col_basis,
                              const Native<T>& result, Matrix<T>& out,
                              Verdict& verdict) {
    if (out.on_device())
        throw std::invalid_argument("CPU PeriodicLoop3 cannot directly export to a GPU-resident Matrix");
    const Cell cell = displacement(raw_cell, {0, 0, 0}, {0, 0, 0}, period);
    std::vector<int> grid_to_loop;
    std::map<int, std::vector<AxisSlice>> row_slices, col_slices;
    std::vector<Key> local_keys;
    verdict.run([&] {
        grid_to_loop = translate_grid_ranks(comm, out.grid().comm(), ranks);
        row_slices = build_axis_slices(row_basis, out.rows(), out.partition());
        col_slices = build_axis_slices(col_basis, out.cols(), out.partition());
        zero_matrix_host(out);
        for (const auto& [a, inner] : result) {
            if (!row_basis.count(a)) continue;
            for (const auto& [bc, tensor] : inner) {
                if (bc.second == cell && !tensor.empty() && col_basis.count(bc.first))
                    local_keys.push_back(Key{a, bc.first, cell[0], cell[1], cell[2]});
            }
        }
    });
    verdict.agree();

    // Gather sparse global owner directory for blocks present at target cell.
    Directory src_owners;
    visit_keys(comm, rank, ranks, local_keys, [&](const Key& k, int r) {
        verdict.run([&] { src_owners[k] = r; });
    });
    verdict.agree();

    struct RecvItem {
        int r_blk, c_blk, blk_r, blk_c, len_r, len_c;
    };
    const bool is_dense = (out.storage() == Storage::Dense);
    std::map<int, std::vector<T>> send_bufs, recv_bufs;
    std::map<int, std::vector<RecvItem>> recv_items;
    std::vector<MPI_Request> requests;

    verdict.run([&] {
        for (const auto& [k, src_rank] : src_owners) {
            const int a = k[0], b = k[1];
            const std::size_t nc = col_basis.at(b);
            const T* atom_ptr = (src_rank == rank)
                ? result.at(a).at(std::make_pair(b, cell)).ptr() : nullptr;
                for (const auto& rs : row_slices.at(a)) {
                    for (const auto& cs : col_slices.at(b)) {
                        if (!out.stored_side(rs.block, cs.block)) continue;
                        const int dst_rank = grid_to_loop[out.owner(rs.block, cs.block)];
                        const std::size_t elems = std::size_t(rs.len) * cs.len;
                        if (src_rank == rank && dst_rank == rank) {
                            const T* sp = atom_ptr + std::size_t(rs.sub_start) * nc + cs.sub_start;
                            if (is_dense) {
                                const std::size_t lld = std::size_t(out.leading_dimension());
                                T* dp = out.dense_data() + out.local_dense_offset(rs.block, cs.block)
                                      + rs.blk_start + std::size_t(cs.blk_start) * lld;
                                copy_rect_host(sp, nc, 1, dp, 1, lld, rs.len, cs.len);
                            } else {
                                T* tile = out.allocate_tile(rs.block, cs.block);
                                const std::size_t pc = std::size_t(out.physical_cols(cs.block));
                                T* dp = tile + std::size_t(rs.blk_start) * pc + cs.blk_start;
                                copy_rect_host(sp, nc, 1, dp, pc, 1, rs.len, cs.len);
                            }
                        } else if (src_rank == rank) {
                            auto& buf = send_bufs[dst_rank];
                            const std::size_t off = buf.size();
                            buf.resize(off + elems);
                            const T* sp = atom_ptr + std::size_t(rs.sub_start) * nc + cs.sub_start;
                            copy_rect_host(sp, nc, 1, buf.data() + off, std::size_t(cs.len), 1, rs.len, cs.len);
                        } else if (dst_rank == rank) {
                            recv_items[src_rank].push_back(
                                {rs.block, cs.block, rs.blk_start, cs.blk_start, rs.len, cs.len});
                        }
                }
            }
        }
        auto chunks = [](std::size_t n) { return n / INT_MAX + (n % INT_MAX != 0); };
        std::size_t msgs = 0;
        for (const auto& [peer, items] : recv_items) {
            std::size_t tot = 0;
            for (const auto& it : items) tot += std::size_t(it.len_r) * it.len_c;
            recv_bufs[peer].resize(tot);
            msgs += chunks(tot);
        }
        for (const auto& [peer, buf] : send_bufs) msgs += chunks(buf.size());
        requests.reserve(msgs);
    });
    verdict.agree();

    auto post = [&](T* ptr, std::size_t n, int peer, bool recv) {
        while (n) {
            const int c = int(std::min<std::size_t>(n, INT_MAX));
            auto& req = requests.emplace_back();
            if (recv) MPI_Irecv(ptr, c, datatype<T>(), peer, 8, comm, &req);
            else MPI_Isend(ptr, c, datatype<T>(), peer, 8, comm, &req);
            ptr += c;
            n -= std::size_t(c);
        }
    };
    for (auto& [peer, buf] : recv_bufs) post(buf.data(), buf.size(), peer, true);
    for (auto& [peer, buf] : send_bufs) post(buf.data(), buf.size(), peer, false);
    for (std::size_t i = 0; i < requests.size();) {
        const int n = int(std::min<std::size_t>(requests.size() - i, INT_MAX));
        MPI_Waitall(n, requests.data() + i, MPI_STATUSES_IGNORE);
        i += std::size_t(n);
    }

    verdict.run([&] {
        for (const auto& [peer, items] : recv_items) {
            const auto& buf = recv_bufs.at(peer);
            std::size_t off = 0;
            for (const auto& it : items) {
                if (is_dense) {
                    const std::size_t lld = std::size_t(out.leading_dimension());
                    T* dp = out.dense_data() + out.local_dense_offset(it.r_blk, it.c_blk)
                          + it.blk_r + std::size_t(it.blk_c) * lld;
                    copy_rect_host(buf.data() + off, std::size_t(it.len_c), 1, dp, 1, lld, it.len_r, it.len_c);
                } else {
                    T* tile = out.allocate_tile(it.r_blk, it.c_blk);
                    const std::size_t pc = std::size_t(out.physical_cols(it.c_blk));
                    T* dp = tile + std::size_t(it.blk_r) * pc + it.blk_c;
                    copy_rect_host(buf.data() + off, std::size_t(it.len_c), 1, dp, pc, 1, it.len_r, it.len_c);
                }
                off += std::size_t(it.len_r) * it.len_c;
            }
        }
    });
    verdict.agree();
}

#if DDLA_HAS_GPU
inline ChiCopy make_rect_copy(const void* src, std::size_t src_rs, std::size_t src_cs,
                              void* dst, std::size_t dst_rs, std::size_t dst_cs,
                              int len_r, int len_c) {
    ChiCopy c{};
    c.source = src;
    c.target = dst;
    c.source_stride[0] = src_rs;
    c.source_stride[1] = src_cs;
    c.source_stride[2] = 1;
    c.target_stride[0] = dst_rs;
    c.target_stride[1] = dst_cs;
    c.target_stride[2] = 1;
    c.extent[0] = len_r;
    c.extent[1] = len_c;
    c.extent[2] = 1;
    return c;
}

template<class T>
inline void launch_copies(gpu::Queue q, const std::vector<ChiCopy>& host_copies,
                          std::size_t largest, ddla::vector<ChiCopy>& copy_buf) {
    if (host_copies.empty()) return;
#if GDLA_HAS_CHI0_KERNELS
    copy_buf.resize(host_copies.size());
    gpu::upload(host_copies.size(), host_copies.data(), copy_buf.data(), q);
    copy_chi_tiles(ddla::ddlaGetStream(q), copy_buf.data(),
                   host_copies.size(), largest, sizeof(T));
    gpu::sync(q);
#else
    throw std::runtime_error("GPU Matrix bridge requires GDLA_HAS_CHI0_KERNELS");
#endif
}

// Device-to-Device import: GPU Matrix<T> -> Loop3Arena<T> (zero host round-trip).
template<class T>
inline std::pair<Directory, std::unique_ptr<Loop3Arena<T>>> import_matrix_gpu(
    MPI_Comm comm, int rank, int ranks,
    const Cell& period, const Cell& raw_cell,
    const Basis& row_basis, const Basis& col_basis,
    const Matrix<T>& matrix, double threshold,
    PeriodicLoop3Device<T>& device, PeriodicLoop3Transport<T>& transport,
    Verdict& verdict) {
    if (!matrix.on_device())
        throw std::invalid_argument("GPU Device-to-Device import requires a GPU-resident Matrix");
    if (matrix.structure() == Structure::Triangular)
        throw std::invalid_argument("PeriodicLoop3 Matrix import requires General or Hermitian structure");
    if constexpr (std::is_same_v<T, std::complex<double>>) {
        if (matrix.structure() == Structure::Hermitian)
            throw std::invalid_argument("Complex GPU Matrix import requires Structure::General");
    }

    const Cell cell = displacement(raw_cell, {0, 0, 0}, {0, 0, 0}, period);
    const gpu::Queue q = device.queue();
    std::vector<int> grid_to_loop;
    std::map<int, std::vector<AxisSlice>> row_slices, col_slices;
    verdict.run([&] {
        // Ensure any prior operations on matrix's stream are visible before reading on q.
        gpu::sync(matrix.grid().handle());
        grid_to_loop = translate_grid_ranks(comm, matrix.grid().comm(), ranks);
        row_slices = build_axis_slices(row_basis, matrix.rows(), matrix.partition());
        col_slices = build_axis_slices(col_basis, matrix.cols(), matrix.partition());
    });
    verdict.agree();

    const bool is_dense = (matrix.storage() == Storage::Dense);
    const bool is_herm = (matrix.structure() == Structure::Hermitian);

    std::vector<Key> keys;
    if (is_dense) {
        verdict.run([&] {
            keys.reserve(row_basis.size() * col_basis.size());
            for (const auto& [a, _] : row_basis)
                for (const auto& [b, __] : col_basis)
                    keys.push_back(Key{a, b, cell[0], cell[1], cell[2]});
        });
        verdict.agree();
    } else {
        std::vector<Key> local_keys;
        verdict.run([&] {
            std::unordered_map<int, std::vector<int>> row_blk_atoms, col_blk_atoms;
            for (const auto& [a, slices] : row_slices)
                for (const auto& s : slices) row_blk_atoms[s.block].push_back(a);
            for (const auto& [b, slices] : col_slices)
                for (const auto& s : slices) col_blk_atoms[s.block].push_back(b);
            std::set<Key> local_set;
            matrix.for_each_local_tile([&](int r_blk, int c_blk) {
                if (matrix.stored_side(r_blk, c_blk)) {
                    auto rit = row_blk_atoms.find(r_blk);
                    auto cit = col_blk_atoms.find(c_blk);
                    if (rit != row_blk_atoms.end() && cit != col_blk_atoms.end()) {
                        for (int a : rit->second)
                            for (int b : cit->second)
                                local_set.insert(Key{a, b, cell[0], cell[1], cell[2]});
                    }
                }
                if (is_herm && !matrix.stored_side(c_blk, r_blk)) {
                    auto rit = row_blk_atoms.find(c_blk);
                    auto cit = col_blk_atoms.find(r_blk);
                    if (rit != row_blk_atoms.end() && cit != col_blk_atoms.end()) {
                        for (int a : rit->second)
                            for (int b : cit->second)
                                local_set.insert(Key{a, b, cell[0], cell[1], cell[2]});
                    }
                }
            });
            local_keys.assign(local_set.begin(), local_set.end());
        });
        verdict.agree();
        std::set<Key> global_set;
        visit_keys(comm, rank, ranks, local_keys, [&](const Key& k, int) {
            verdict.run([&] { global_set.insert(k); });
        });
        verdict.run([&] { keys.assign(global_set.begin(), global_set.end()); });
        verdict.agree();
    }

    Directory owner;
    std::unique_ptr<Loop3Arena<T>> arena;
    struct PendingPack {
        int peer;
        const T* src;
        std::size_t src_rs, src_cs;
        int len_r, len_c;
    };
    struct PendingUnpack {
        int peer;
        T* dst;
        std::size_t dst_rs;
        int len_r, len_c;
    };
    std::vector<ChiCopy> local_copies;
    std::size_t local_largest = 0;
    std::vector<PendingPack> packs;
    std::vector<PendingUnpack> unpacks;
    std::vector<std::size_t> send_counts(ranks, 0), recv_counts(ranks, 0);

    verdict.run([&] {
        owner = place_3d(keys, ranks, [&](const Key& k) {
            return sizeof(T) * row_basis.at(k[0]) * col_basis.at(k[1]);
        });
        arena = std::make_unique<Loop3Arena<T>>(q);
        for (const auto& [k, r] : owner)
            if (r == rank) arena->add(k, RI::Shape_Vector{row_basis.at(k[0]), col_basis.at(k[1])});
        arena->values.resize(arena->length);
        if (arena->length)
            ddla::DDLA_CHECK(ddla::ddlaMemset(q, arena->values.data(), 0, gpu::bytes<T>(arena->length)));

        for (const auto& [k, dst_rank] : owner) {
            const int a = k[0], b = k[1];
            const std::size_t nc = col_basis.at(b);
            T* atom_ptr = (dst_rank == rank) ? arena->view(k).ptr : nullptr;
            for (const auto& rs : row_slices.at(a)) {
                for (const auto& cs : col_slices.at(b)) {
                    const bool direct = matrix.stored_side(rs.block, cs.block);
                    if (!direct && !is_herm) continue;
                    const int mb_r = direct ? rs.block : cs.block;
                    const int mb_c = direct ? cs.block : rs.block;
                    const int src_rank = grid_to_loop[matrix.owner(mb_r, mb_c)];
                    const std::size_t elems = std::size_t(rs.len) * cs.len;
                    auto get_src = [&]() -> std::tuple<const T*, std::size_t, std::size_t> {
                        if (is_dense) {
                            const std::size_t lld = std::size_t(matrix.leading_dimension());
                            const T* base = matrix.dense_data() + matrix.local_dense_offset(mb_r, mb_c);
                            const T* sp = base + (direct ? (rs.blk_start + std::size_t(cs.blk_start) * lld)
                                                         : (cs.blk_start + std::size_t(rs.blk_start) * lld));
                            return {sp, direct ? 1 : lld, direct ? lld : 1};
                        }
                        const T* tile = matrix.tile_data(mb_r, mb_c);
                        if (!tile) return {nullptr, 0, 0};
                        const std::size_t pc = std::size_t(matrix.physical_cols(mb_c));
                        const T* sp = tile + (direct ? (std::size_t(rs.blk_start) * pc + cs.blk_start)
                                                     : (std::size_t(cs.blk_start) * pc + rs.blk_start));
                        return {sp, direct ? pc : 1, direct ? 1 : pc};
                    };
                    if (src_rank == rank && dst_rank == rank) {
                        auto [sp, s_rs, s_cs] = get_src();
                        if (!sp) continue;
                        T* dp = atom_ptr + std::size_t(rs.sub_start) * nc + cs.sub_start;
                        local_copies.push_back(make_rect_copy(sp, s_rs, s_cs, dp, nc, 1, rs.len, cs.len));
                        local_largest = std::max(local_largest, elems);
                    } else if (src_rank == rank) {
                        auto [sp, s_rs, s_cs] = get_src();
                        packs.push_back({dst_rank, sp, s_rs, s_cs, rs.len, cs.len});
                        send_counts[dst_rank] += elems;
                    } else if (dst_rank == rank) {
                        T* dp = atom_ptr + std::size_t(rs.sub_start) * nc + cs.sub_start;
                        unpacks.push_back({src_rank, dp, nc, rs.len, cs.len});
                        recv_counts[src_rank] += elems;
                    }
                }
            }
        }
    });
    verdict.agree();

    ddla::vector<T> send_buf(q), recv_buf(q);
    std::vector<std::size_t> send_offsets(ranks, 0), recv_offsets(ranks, 0);
    verdict.run([&] {
        std::size_t tot_s = 0, tot_r = 0;
        for (int p = 0; p < ranks; ++p) {
            send_offsets[p] = tot_s; tot_s += send_counts[p];
            recv_offsets[p] = tot_r; tot_r += recv_counts[p];
        }
        send_buf.resize(tot_s);
        if (tot_s) ddla::DDLA_CHECK(ddla::ddlaMemset(q, send_buf.data(), 0, gpu::bytes<T>(tot_s)));
        recv_buf.resize(tot_r);

        std::vector<std::size_t> cur = send_offsets;
        std::vector<ChiCopy> all_pack = std::move(local_copies);
        std::size_t largest = local_largest;
        for (const auto& pk : packs) {
            const std::size_t elems = std::size_t(pk.len_r) * pk.len_c;
            if (pk.src) {
                all_pack.push_back(make_rect_copy(pk.src, pk.src_rs, pk.src_cs,
                                                  send_buf.data() + cur[pk.peer],
                                                  std::size_t(pk.len_c), 1, pk.len_r, pk.len_c));
                largest = std::max(largest, elems);
            }
            cur[pk.peer] += elems;
        }
        launch_copies<T>(q, all_pack, largest, device.copy_buffer());
    });
    verdict.agree();

    if (ranks > 1)
        transport.exchange_buffers(send_counts, send_offsets, send_buf,
                                   recv_counts, recv_offsets, recv_buf, verdict);

    verdict.run([&] {
        std::vector<std::size_t> cur = recv_offsets;
        std::vector<ChiCopy> all_unpack;
        all_unpack.reserve(unpacks.size());
        std::size_t largest = 0;
        for (const auto& up : unpacks) {
            const std::size_t elems = std::size_t(up.len_r) * up.len_c;
            all_unpack.push_back(make_rect_copy(recv_buf.data() + cur[up.peer],
                                                std::size_t(up.len_c), 1,
                                                up.dst, up.dst_rs, 1, up.len_r, up.len_c));
            largest = std::max(largest, elems);
            cur[up.peer] += elems;
        }
        launch_copies<T>(q, all_unpack, largest, device.copy_buffer());
    });
    verdict.agree();

    // Unified on-device threshold screening matching distribute_shaped: max-norm > threshold.
    std::vector<Key> kept_local;
    verdict.run([&] {
        std::vector<Key> local_keys;
        std::vector<BlockNormSpec> specs;
        for (const auto& [k, r] : owner) {
            if (r != rank) continue;
            local_keys.push_back(k);
            specs.push_back({arena->view(k).ptr, std::size_t(row_basis.at(k[0])) * col_basis.at(k[1])});
        }
        if (!specs.empty()) {
#if GDLA_HAS_CHI0_KERNELS
            ddla::vector<BlockNormSpec> d_specs(q);
            ddla::vector<double> d_norms(q);
            d_specs.resize(specs.size());
            d_norms.resize(specs.size());
            gpu::upload(specs.size(), specs.data(), d_specs.data(), q);
            compute_block_max_norms(ddla::ddlaGetStream(q), d_specs.data(),
                                    specs.size(), int(sizeof(T)), d_norms.data());
            std::vector<double> norms(specs.size(), 0.0);
            gpu::download(specs.size(), d_norms.data(), norms.data(), q);
            gpu::sync(q);
            kept_local.reserve(local_keys.size());
            for (std::size_t i = 0; i < local_keys.size(); ++i) {
                if (norms[i] > threshold) kept_local.push_back(local_keys[i]);
            }
#else
            throw std::runtime_error("GPU Matrix bridge requires GDLA_HAS_CHI0_KERNELS");
#endif
        }
    });
    verdict.agree();

    Directory kept_owner;
    visit_keys(comm, rank, ranks, kept_local, [&](const Key& k, int r) {
        verdict.run([&] { kept_owner[k] = r; });
    });
    verdict.agree();
    if (kept_owner.size() < owner.size()) {
        verdict.run([&] {
            auto compacted = std::make_unique<Loop3Arena<T>>(q);
            for (const auto& k : kept_local)
                compacted->add(k, RI::Shape_Vector{row_basis.at(k[0]), col_basis.at(k[1])});
            compacted->values.resize(compacted->length);
            std::vector<ChiCopy> compact_copies;
            compact_copies.reserve(kept_local.size());
            std::size_t largest = 0;
            for (const auto& k : kept_local) {
                const int nr = int(row_basis.at(k[0]));
                const int nc = int(col_basis.at(k[1]));
                compact_copies.push_back(make_rect_copy(
                    arena->view(k).ptr, std::size_t(nc), 1,
                    compacted->view(k).ptr, std::size_t(nc), 1, nr, nc));
                largest = std::max(largest, std::size_t(nr) * nc);
            }
            launch_copies<T>(q, compact_copies, largest, device.copy_buffer());
            arena = std::move(compacted);
            owner = std::move(kept_owner);
        });
        verdict.agree();
    }

    return {std::move(owner), std::move(arena)};
}

// Device-to-Device export: Loop3Arena<T> -> GPU Matrix<T> (zero host round-trip).
template<class T>
inline void export_matrix_gpu(MPI_Comm comm, int rank, int ranks,
                              const Cell& period, const Cell& raw_cell,
                              const Basis& row_basis, const Basis& col_basis,
                              const Directory& out_owner, const Loop3Arena<T>& result_arena,
                              Matrix<T>& out,
                              PeriodicLoop3Device<T>& device, PeriodicLoop3Transport<T>& transport,
                              Verdict& verdict) {
    if (!out.on_device())
        throw std::invalid_argument("GPU Device-to-Device export requires a GPU-resident Matrix");
    const Cell cell = displacement(raw_cell, {0, 0, 0}, {0, 0, 0}, period);
    const gpu::Queue q = device.queue();
    const bool is_dense = (out.storage() == Storage::Dense);

    std::vector<int> grid_to_loop;
    std::map<int, std::vector<AxisSlice>> row_slices, col_slices;
    struct PendingPack {
        int peer;
        const T* src;
        std::size_t src_rs;
        int len_r, len_c;
    };
    struct PendingUnpack {
        int peer;
        T* dst;
        std::size_t dst_rs, dst_cs;
        int len_r, len_c;
    };
    std::vector<ChiCopy> local_copies;
    std::size_t local_largest = 0;
    std::vector<PendingPack> packs;
    std::vector<PendingUnpack> unpacks;
    std::vector<std::size_t> send_counts(ranks, 0), recv_counts(ranks, 0);

    verdict.run([&] {
        gpu::sync(out.grid().handle());
        device.sync();
        grid_to_loop = translate_grid_ranks(comm, out.grid().comm(), ranks);
        row_slices = build_axis_slices(row_basis, out.rows(), out.partition());
        col_slices = build_axis_slices(col_basis, out.cols(), out.partition());

        // Zero destination matrix on device.
        if (is_dense) {
            ddla::DDLA_CHECK(ddla::ddlaMemset(q, out.dense_data(), 0, out.dense_size() * sizeof(T)));
        } else {
            out.for_each_local_tile([&](int r, int c) {
                T* p = out.tile_data(r, c);
                if (p) ddla::DDLA_CHECK(ddla::ddlaMemset(
                    q, p, 0, std::size_t(out.physical_rows(r)) * out.physical_cols(c) * sizeof(T)));
            });
        }

        for (const auto& [k, src_rank] : out_owner) {
            if (periodic_detail::cell(k) != cell) continue;
            const int a = k[0], b = k[1];
            const std::size_t nc = col_basis.at(b);
            const T* atom_ptr = (src_rank == rank) ? result_arena.view(k).ptr : nullptr;
            for (const auto& rs : row_slices.at(a)) {
                for (const auto& cs : col_slices.at(b)) {
                    if (!out.stored_side(rs.block, cs.block)) continue;
                    const int dst_rank = grid_to_loop[out.owner(rs.block, cs.block)];
                    const std::size_t elems = std::size_t(rs.len) * cs.len;
                    auto get_dst = [&]() -> std::tuple<T*, std::size_t, std::size_t> {
                        if (is_dense) {
                            const std::size_t lld = std::size_t(out.leading_dimension());
                            T* dp = out.dense_data() + out.local_dense_offset(rs.block, cs.block)
                                  + rs.blk_start + std::size_t(cs.blk_start) * lld;
                            return {dp, 1, lld};
                        }
                        T* tile = out.allocate_tile(rs.block, cs.block);
                        const std::size_t pc = std::size_t(out.physical_cols(cs.block));
                        return {tile + std::size_t(rs.blk_start) * pc + cs.blk_start, pc, 1};
                    };
                    if (src_rank == rank && dst_rank == rank) {
                        auto [dp, d_rs, d_cs] = get_dst();
                        const T* sp = atom_ptr + std::size_t(rs.sub_start) * nc + cs.sub_start;
                        local_copies.push_back(make_rect_copy(sp, nc, 1, dp, d_rs, d_cs, rs.len, cs.len));
                        local_largest = std::max(local_largest, elems);
                    } else if (src_rank == rank) {
                        const T* sp = atom_ptr + std::size_t(rs.sub_start) * nc + cs.sub_start;
                        packs.push_back({dst_rank, sp, nc, rs.len, cs.len});
                        send_counts[dst_rank] += elems;
                    } else if (dst_rank == rank) {
                        auto [dp, d_rs, d_cs] = get_dst();
                        unpacks.push_back({src_rank, dp, d_rs, d_cs, rs.len, cs.len});
                        recv_counts[src_rank] += elems;
                    }
                }
            }
        }
        // Ensure allocate_tile memsets on out.grid().handle() complete before writing on q.
        if (!is_dense) gpu::sync(out.grid().handle());
    });
    verdict.agree();

    ddla::vector<T> send_buf(q), recv_buf(q);
    std::vector<std::size_t> send_offsets(ranks, 0), recv_offsets(ranks, 0);
    verdict.run([&] {
        std::size_t tot_s = 0, tot_r = 0;
        for (int p = 0; p < ranks; ++p) {
            send_offsets[p] = tot_s; tot_s += send_counts[p];
            recv_offsets[p] = tot_r; tot_r += recv_counts[p];
        }
        send_buf.resize(tot_s);
        recv_buf.resize(tot_r);

        std::vector<std::size_t> cur = send_offsets;
        std::vector<ChiCopy> all_pack = std::move(local_copies);
        std::size_t largest = local_largest;
        for (const auto& pk : packs) {
            const std::size_t elems = std::size_t(pk.len_r) * pk.len_c;
            all_pack.push_back(make_rect_copy(pk.src, pk.src_rs, 1,
                                              send_buf.data() + cur[pk.peer],
                                              std::size_t(pk.len_c), 1, pk.len_r, pk.len_c));
            largest = std::max(largest, elems);
            cur[pk.peer] += elems;
        }
        launch_copies<T>(q, all_pack, largest, device.copy_buffer());
    });
    verdict.agree();

    if (ranks > 1)
        transport.exchange_buffers(send_counts, send_offsets, send_buf,
                                   recv_counts, recv_offsets, recv_buf, verdict);

    verdict.run([&] {
        std::vector<std::size_t> cur = recv_offsets;
        std::vector<ChiCopy> all_unpack;
        all_unpack.reserve(unpacks.size());
        std::size_t largest = 0;
        for (const auto& up : unpacks) {
            const std::size_t elems = std::size_t(up.len_r) * up.len_c;
            all_unpack.push_back(make_rect_copy(recv_buf.data() + cur[up.peer],
                                                std::size_t(up.len_c), 1,
                                                up.dst, up.dst_rs, up.dst_cs, up.len_r, up.len_c));
            largest = std::max(largest, elems);
            cur[up.peer] += elems;
        }
        launch_copies<T>(q, all_unpack, largest, device.copy_buffer());
        // Synchronize q so out's stream immediately observes the exported writes.
        gpu::sync(q);
    });
    verdict.agree();
}
#endif

} // namespace gdla::contractions::periodic_detail
