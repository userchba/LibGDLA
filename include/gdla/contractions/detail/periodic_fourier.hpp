// Common row-major FP64 products for k-space contractions. Real-space blocks
// keep their original translations, including images outside the BvK cell.
#pragma once
#include "periodic_products.hpp"
#include <ddla/ddla_config.h>
#if DDLA_HAS_GPU
#include "periodic_gpu_context.hpp"
#include <ddla/ddla_vector.h>
#endif
#include <cmath>

namespace gdla::contractions::periodic_detail {
class FourierMesh {
public:
    using Z = std::complex<double>;
    using Tile = RI::Tensor<Z>;
    using Point = std::array<double,3>;
    using Blocks = Native<Z>;

    FourierMesh(MPI_Comm comm, const Basis& ao, const Basis& aux,
                const std::vector<Point>& k, bool gpu, int occ = 0, int virt = 0)
        : comm(comm), ao(ao), aux(aux), k(k) {
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &ranks);
        Verdict v(comm);
        std::vector<int> config, root;
        std::vector<Point> grid;
        v.run([&] {
            if (ao.empty() || ao.size()!=aux.size() || ao.size()>INT_MAX/4 ||
                k.empty() || k.size()>INT_MAX/3)
                throw std::invalid_argument("Invalid k mesh or atom bases");
            config = {gpu, occ, virt};
            for (auto [i,n] : ao) {
                auto m = aux.at(i);
                if (!n || !m || n>std::size_t(INT_MAX-nao) || m>std::size_t(INT_MAX-naux))
                    throw std::invalid_argument("Invalid AO or auxiliary dimensions");
                config.insert(config.end(), {i,int(n),int(m)});
                a[i] = nao;
                u[i] = naux;
                nao += int(n);
                naux += int(m);
            }
            for (const auto& p : k) for (double x : p)
                if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite k point");
            root = config;
            grid = k;
        });
        v.agree();
        int sizes[] = {int(root.size()),int(k.size())};
        MPI_Bcast(sizes,2,MPI_INT,0,comm);
        require(comm, root.size()==std::size_t(sizes[0]) && k.size()==std::size_t(sizes[1]),
                "Inconsistent atom or k counts");
        MPI_Bcast(root.data(), sizes[0], MPI_INT, 0, comm);
        MPI_Bcast(grid[0].data(), 3*sizes[1], MPI_DOUBLE, 0, comm);
        require(comm, root==config && grid==k, "Inconsistent Fourier contraction inputs");
#if DDLA_HAS_GPU
        if (gpu) {
            auto ctx = make_gpu_context(comm,true);
            v.run([&]{ device.emplace(std::move(ctx)); });
            v.agree();
        }
#else
        if (gpu) throw std::runtime_error("GPU Fourier contractions require GPU-enabled DDLA");
#endif
    }

    // Each physical (I,J,R) occurs exactly once. No coefficient data is gathered.
    void validate(const Blocks& blocks, Field field, bool allow_empty=false) const {
        Verdict v(comm);
        std::vector<Key> keys;
        std::set<Key> seen;
        v.run([&] {
            for (auto& [i,row] : blocks) for (auto& [jr,t] : row) {
                const auto id = key(i,jr.first,jr.second);
                if (!has_valid_shape_and_storage(t,shape(field,id,ao,aux)))
                    throw std::invalid_argument("Invalid real-space block");
                keys.push_back(id);
            }
        });
        v.agree();
        visit_keys(comm,rank,ranks,keys,[&](const Key& id,int) {
            v.run([&] {
                if (!seen.insert(id).second)
                    throw std::invalid_argument("Fourier blocks must have unique MPI ownership");
            });
        });
        v.agree();
        if (!allow_empty && seen.empty()) throw std::invalid_argument("Missing Fourier blocks");
    }

    static Z phase(const Point& p, const Cell& r) {
        return std::polar(1., 2*std::acos(-1.)*(p[0]*r[0]+p[1]*r[1]+p[2]*r[2]));
    }
    void sum(Tile& t) const {
        sum_contiguous(t.ptr(), static_cast<std::size_t>(count(t.shape)));
    }
    void sum_contiguous(Z* ptr, std::size_t n) const {
        while (n) {
            const int chunk = static_cast<int>(std::min<std::size_t>(n, INT_MAX));
            MPI_Allreduce(MPI_IN_PLACE, ptr, chunk, datatype<Z>(), MPI_SUM, comm);
            ptr += chunk;
            n -= static_cast<std::size_t>(chunk);
        }
    }
    void product(bool ta, bool tb, int m, int n, int inner, const Z* left,
                 const Z* right, Z* out, bool add=false) {
#if DDLA_HAS_GPU
        if (device) {
            namespace backend = detail::GPU_Backend;
            auto& d = *device;
            const auto q = d.ctx->queue();
            const auto na=std::size_t(m)*inner, nb=std::size_t(n)*inner, nc=std::size_t(m)*n;
            d.l.resize(na);
            d.r.resize(nb);
            d.c.resize(nc);
            backend::upload(na,left,d.l.data(),q);
            backend::upload(nb,right,d.r.data(),q);
            if (add) backend::upload(nc,out,d.c.data(),q);
            ddla::gemm(q,tb?'T':'N',ta?'T':'N',n,m,inner,Z(1),d.r.data(),tb?inner:n,
                       d.l.data(),ta?m:inner,add?Z(1):Z(0),d.c.data(),n);
            backend::download(nc,d.c.data(),out,q);
            backend::sync(q);
            return;
        }
#endif
        gemm(ta,tb,m,n,inner,left,right,out,add);
    }
    MPI_Comm comm;
    const Basis &ao, &aux;
    const std::vector<Point>& k;
    std::map<int,int> a, u;
    int nao=0, naux=0, rank=0, ranks=1;
private:
#if DDLA_HAS_GPU
    struct Device {
        std::shared_ptr<detail::GPU_Backend::Context> ctx;
        ddla::vector<Z> l,r,c;
        explicit Device(std::shared_ptr<detail::GPU_Backend::Context> cxt)
            : ctx(std::move(cxt)), l(ctx->queue()), r(ctx->queue()), c(ctx->queue()) {}
    };
    std::optional<Device> device;
#endif
};
} // namespace gdla::contractions::periodic_detail
