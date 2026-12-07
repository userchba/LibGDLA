// Fixed-shape distributed Gamma contractions. Included inside the GPU backend's
// anonymous namespace so the CUDA and HIP implementations use the same kernels.
__global__ void pack_owned_k(const double *source, double *payload, int words, int outer,
                             int local_cols, int local_first, int count, bool row) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * outer * words) return;
    const int atom = i / words % outer, k = local_first + i / (words * outer);
    const int tile = row ? atom * local_cols + k : k * local_cols + atom;
    payload[i] = source[size_t(tile) * words + i % words];
}

__global__ void interleave_owned_k(const double *payload, double *strip, int stride,
                                   int count, int first, int owners) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * stride)
        strip[(size_t(first) + (i / stride) * owners) * stride + i % stride] = payload[i];
}

// A row shares [local row, k] and a column shares [k, local col]. Group all
// k values of the same owner into one message; consumers see the natural k order.
class MpiDenseStrip {
    Buffer<double> storage_, payload_;
    std::vector<double> host_;

public:
    const double *get(const Grid &grid, const double *field, int words, bool row, int begin, int count) {
        const int owners = row ? grid.ncols() : grid.nrows();
        const int coord = row ? grid.mycol() : grid.myrow();
        const int outer = static_cast<int>(row ? grid.row_atoms().size() : grid.col_atoms().size());
        const int stride = outer * words;
        storage_.reserve(size_t(count) * stride);
        for (int root = 0; root < owners; ++root) {
            const int first = (root - begin % owners + owners) % owners;
            if (first >= count) continue;
            const int total = 1 + (count - 1 - first) / owners, n = total * stride;
            payload_.reserve(n);
            if (root == coord) {
                pack_owned_k<<<(n+255)/256,256>>>(field, payload_.ptr(), words, outer,
                    static_cast<int>(grid.col_atoms().size()), (begin + first) / owners, total, row);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (owners > 1) {
#ifdef GDLA_ENABLE_RCCL
                if (const auto *transport = rccl_panels::Communicators::active()) {
                    transport->broadcast(payload_.ptr(), n, root, row);
                } else
#endif
                {
                    host_.resize(n);
                    if (root == coord)
                        check(GPU_RUNTIME(Memcpy)(host_.data(), payload_.ptr(), size_t(n)*sizeof(double), gpu::device_to_host));
                    if (MPI_Bcast(host_.data(), n, MPI_DOUBLE, root, grid.panel_group(row)) != MPI_SUCCESS)
                        throw std::runtime_error("MPI dense panel broadcast failed");
                    if (root != coord) payload_.upload(host_);
                }
            }
            interleave_owned_k<<<(n+255)/256,256>>>(payload_.ptr(), storage_.ptr(), stride, total, first, owners);
            check(GPU_RUNTIME(GetLastError)());
        }
        return storage_.ptr();
    }
};

// Upload one rank's block-cyclic slice in native tile order. Screened keys are
// implicit zeros. Stage one local atom row at a time to bound host memory.
void upload_fixed_owned(const Grid &grid, const Map &source, int words, Buffer<double> &out) {
    const auto &rows = grid.row_atoms(), &cols = grid.col_atoms();
    const size_t stride = cols.size() * words;
    out.reserve(rows.size() * stride);
    std::vector<double> row(stride);
    for (size_t a = 0; a < rows.size(); ++a) {
        for (size_t b = 0; b < cols.size(); ++b) {
            auto *dst = row.data() + b * words;
            auto it = source.find({rows[a],cols[b]});
            if (it == source.end()) std::fill_n(dst, words, 0.0);
            else std::copy_n(it->second.ptr(), words, dst);
        }
        check(GPU_RUNTIME(Memcpy)(out.ptr()+a*stride, row.data(), stride*sizeof(double), gpu::host_to_device));
    }
}

__global__ void pack_mpi_h11_c(const double *strip, double *packed, int nr, int count) {
    constexpr int ao=dense22::ao, aux=dense22::aux, tile=dense22::tile;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= nr*count*tile) return;
    const int orb=i%ao, partner=i/ao%nr, u=i/(ao*nr)%aux, p=i/(ao*nr*aux)%ao;
    const int a=i/(nr*tile);
    packed[i]=strip[(((a*nr+partner)*aux+u)*ao+p)*ao+orb];
}

template<bool transposed>
__global__ void pack_mpi_h11_g(const double *g0, const double *g1, double *packed, int nc, int count) {
    constexpr int ao=dense22::ao;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= nc*count*2*ao*ao) return;
    const int p=i%ao, a=i/ao%count, s=i/(ao*count)%ao, sign=i/(ao*count*ao)%2;
    const int b=i/(count*2*ao*ao);
    const int offset = transposed ? ((b*count+a)*ao+p)*2*ao+sign*ao+s : i;
    packed[offset]=(sign ? g1 : g0)[((a*nc+b)*ao+p)*ao+s];
}

void mpi_h11(const Grid &grid, const double *cr, const double *w, const double *g0,
             const double *g1, double *h0, double *h1, int width, bool transposed, Engine &engine) {
    constexpr int ao=dense22::ao, aux=dense22::aux, tile=dense22::tile;
    const int nr=grid.row_atoms().size(), nc=grid.col_atoms().size(), n=grid.atoms().size();
    const int rows=nr*ao, m=rows*aux;
    const double one=1.0, zero=0.0;
    MpiDenseStrip cstrip, wstrip, gplus, gminus;
    Buffer<double> c, wg, greens, result;
    c.reserve(size_t(width)*nr*tile); wg.reserve(size_t(width)*nr*tile);
    greens.reserve(size_t(width)*nc*2*ao*ao); result.reserve(2*nr*tile);
    for (int begin=0; begin<n; begin+=width) {
        const int count=std::min(width,n-begin), k=count*ao;
        const auto *cs=cstrip.get(grid,cr,tile,true,begin,count);
        const auto *ws=wstrip.get(grid,w,aux*aux,false,begin,count);
        const auto *gp=gplus.get(grid,g0,ao*ao,false,begin,count);
        const auto *gm=gminus.get(grid,g1,ao*ao,false,begin,count);
        const int cwords=count*nr*tile, gwords=count*nc*2*ao*ao;
        pack_mpi_h11_c<<<(cwords+255)/256,256>>>(cs,c.ptr(),nr,count);
        check(GPU_RUNTIME(GetLastError)());
        if (transposed)
            pack_mpi_h11_g<true><<<(gwords+255)/256,256>>>(gp,gm,greens.ptr(),nc,count);
        else
            pack_mpi_h11_g<false><<<(gwords+255)/256,256>>>(gp,gm,greens.ptr(),nc,count);
        check(GPU_RUNTIME(GetLastError)());
        for (int b=0; b<nc; ++b) {
            for (int p=0; p<ao; ++p) {
                blas(GPU_BLAS(DgemmStridedBatched)(engine.handle,gpu::no_transpose,gpu::transpose,
                    rows,aux,aux,&one,c.ptr()+p*m,rows,ao*m,ws+b*aux*aux,aux,nc*aux*aux,
                    &zero,wg.ptr()+p*m,rows,ao*m,count));
            }
            const auto *gb = greens.ptr() + size_t(b)*2*ao*k;
            const int blocks = (2*nr*tile+255)/256;
            if (transposed) {
                // Form G^T (C^T W)^T with the signed orbitals as rows.
                blas(GPU_BLAS(Dgemm)(engine.handle,gpu::no_transpose,gpu::transpose,2*ao,m,k,
                    &one,gb,2*ao,wg.ptr(),m,&zero,result.ptr(),2*ao));
                add_h11_panel<true><<<blocks,256>>>(result.ptr(),h0,h1,nc,b,0,nr);
            } else {
                blas(GPU_BLAS(Dgemm)(engine.handle,gpu::no_transpose,gpu::no_transpose,m,2*ao,k,
                    &one,wg.ptr(),m,gb,k,&zero,result.ptr(),m));
                add_h11_panel<false><<<blocks,256>>>(result.ptr(),h0,h1,nc,b,0,nr);
            }
            check(GPU_RUNTIME(GetLastError)());
        }
    }
}

// Rearrange a panel from [J,center,v,s,q] to [center,sign,s,J,q,v].
// C has one sign slot; the two X fields occupy neighboring columns in the closure.
__global__ void pack_mpi_term22(const double *strip, double *dest, int centers, int count, int sign, int signs) {
    constexpr int ao=dense22::ao, aux=dense22::aux, tile=dense22::tile;
    __shared__ double block[32][33];
    const int j=blockIdx.z/centers, center=blockIdx.z%centers;
    const int sq0=blockIdx.x*32, v0=blockIdx.y*32, sq=sq0+threadIdx.x;
    const double *src=strip+(j*centers+center)*tile;
    for (int r=threadIdx.y; r<32; r+=blockDim.y)
        if (v0+r<aux && sq<ao*ao) block[r][threadIdx.x]=src[(v0+r)*ao*ao+sq];
    __syncthreads();
    const int v=v0+threadIdx.x;
    for (int r=threadIdx.y; r<32; r+=blockDim.y) {
        const int pair=sq0+r, s=pair/ao, q=pair%ao;
        if (pair<ao*ao && v<aux)
            dest[(((((center*signs+sign)*ao+s)*count+j)*ao+q)*aux)+v]=block[threadIdx.x][r];
    }
}

void mpi_term22(const Grid &grid, const double *cr, const double *w, const double *x0, const double *x1,
                double *out0, double *out1, int width, bool triangular, Engine &engine) {
    constexpr int ao=dense22::ao, aux=dense22::aux, tile=dense22::tile;
    const int nr=grid.row_atoms().size(), nc=grid.col_atoms().size(), n=grid.atoms().size();
    const double one=1.0,zero=0.0;
    MpiDenseStrip xs,cs;
    Buffer<double> c,x,wc,result,transposed_x;
    c.reserve(size_t(width)*nc*tile); wc.reserve(size_t(width)*nc*tile);
    x.reserve(size_t(2)*width*nr*tile);
    constexpr int parts = 16;
    // Full C256 panels on a 2x2 grid give the same 1664x26x25376 closure as single-rank C128.
    const bool gfx906 = supports_ct_pretranspose();
    const bool split_k = n == 256 && grid.nrows() == 2 && grid.ncols() == 2 && width == 32 && gfx906;
    const bool allow_nn = gfx906 && !experiment_flag("GDLA_TERM22_DISABLE_NN");
    int nn_products = 0;
    const int reserved_parts = use_term22_nn(allow_nn,width,nc) ? term22_nn_parts : (split_k ? parts : 1);
    result.reserve(size_t(2) * nc * ao * ao * reserved_parts);
    const int lower_rank = grid.myrow() > grid.mycol();
    int computed_tiles = 0;
    const dim3 threads(32,8);
    for (int begin=0; begin<n; begin+=width) {
        const int count=std::min(width,n-begin), k=count*ao*aux;
        const dim3 cb((ao*ao+31)/32,(aux+31)/32,count*nc);
        const dim3 xb(cb.x,cb.y,count*nr);
        const auto *cp=cs.get(grid,cr,tile,false,begin,count);
        pack_mpi_term22<<<cb,threads>>>(cp,c.ptr(),nc,count,0,1);
        check(GPU_RUNTIME(GetLastError)());
        for (int z=0;z<2;++z) {
            const auto *xp=xs.get(grid,z ? x1 : x0,tile,true,begin,count);
            pack_mpi_term22<<<xb,threads>>>(xp,x.ptr(),nr,count,z,2);
            check(GPU_RUNTIME(GetLastError)());
        }
        for (int a=0; a<nr; ++a) {
            // Atom ordinals in each rank's 2x2 cyclic block are 2*a+row and 2*b+col.
            const int first = triangular ? a + lower_rank : 0;
            const int active_cols = nc - first;
            if (active_cols == 0) continue;
            const int m = active_cols * ao, outputs = 2 * active_cols * ao * ao;
            if (triangular) computed_tiles += active_cols;
            blas(GPU_BLAS(DgemmStridedBatched)(engine.handle,gpu::transpose,gpu::no_transpose,
                aux,ao*count*ao,aux,&one,w+(size_t(a)*nc+first)*aux*aux,aux,aux*aux,
                c.ptr()+size_t(first)*ao*k,aux,ao*k,&zero,wc.ptr(),aux,ao*k,active_cols));
            const double *signed_x = x.ptr() + size_t(a) * 2 * ao * k;
            const int output_first = a * nc + first;
            if (use_term22_nn(allow_nn,count,active_cols)) {
                term22_nn_product(engine,wc.ptr(),signed_x,m,k,0,transposed_x,result);
                add_term22_panel<term22_nn_parts,true><<<(outputs+255)/256,256>>>(result.ptr(),out0,out1,output_first,active_cols);
                ++nn_products;
            } else if (split_k) {
                const int chunk = k / parts;
                blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::transpose, gpu::no_transpose,
                    m, 2*ao, chunk, &one, wc.ptr(), k, chunk, signed_x, k, chunk,
                    &zero, result.ptr(), m, outputs, parts));
                add_term22_panel<parts><<<(outputs+255)/256,256>>>(
                    result.ptr(),out0,out1,output_first,active_cols);
            } else {
                blas(GPU_BLAS(Dgemm)(engine.handle,gpu::transpose,gpu::no_transpose,m,2*ao,k,
                    &one,wc.ptr(),k,signed_x,k,&zero,result.ptr(),m));
                add_term22_panel<1><<<(outputs+255)/256,256>>>(result.ptr(),out0,out1,output_first,active_cols);
            }
            check(GPU_RUNTIME(GetLastError)());
        }
    }
    if (experiment_flag("GDLA_DENSE22_AUDIT"))
        std::fprintf(stderr,"GDLA_MPI_TERM22_NN rank=%d products=%d\n",grid.rank(),nn_products);
    if (triangular && experiment_flag("GDLA_DENSE22_AUDIT"))
        std::fprintf(stderr,"GDLA_MPI_TERM22_TRIANGLE rank=%d panel_tiles=%d\n",grid.rank(),computed_tiles);
}

__global__ void orient_local_weighted(const double *tmp, double *out, int count, bool h21) {
    constexpr int ao=dense22::ao, aux=dense22::aux, tile=dense22::tile;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count*tile) return;
    const int pos=i%tile;
    const int input=h21 ? ((pos/ao%aux)*ao+pos/(ao*aux))*ao+pos%ao
                        : (pos/(ao*ao)*ao+pos%ao)*ao+pos/ao%ao;
    out[i]=tmp[i-pos+input];
}

// Both products use one native W tile per local output atom pair.
void mpi_local_weighted(int cells, const double *w, const double *field, double *out,
                        bool h21, Engine &engine) {
    constexpr int ao=dense22::ao, aux=dense22::aux, tile=dense22::tile;
    constexpr int block=256;
    const double one=1.0,zero=0.0;
    Buffer<double> tmp;
    tmp.reserve(size_t(std::min(cells,block))*tile);
    for (int first=0;first<cells;first+=block) {
        const int count=std::min(block,cells-first);
        blas(GPU_BLAS(DgemmStridedBatched)(engine.handle,gpu::no_transpose,
            h21 ? gpu::transpose : gpu::no_transpose,ao*ao,aux,aux,&one,
            field+size_t(first)*tile,ao*ao,tile,w+size_t(first)*aux*aux,aux,aux*aux,
            &zero,tmp.ptr(),ao*ao,tile,count));
        orient_local_weighted<<<(count*tile+255)/256,256>>>(tmp.ptr(),out+size_t(first)*tile,count,h21);
        check(GPU_RUNTIME(GetLastError)());
    }
}

int mpi_dense_width(const Grid &grid) {
    int width=32;
    if (const char *v=std::getenv("GDLA_MPI_DENSE_PANEL")) {
        char *end=nullptr;
        const long requested=std::strtol(v,&end,10);
        width=(end==v || *end || requested<1 || requested>128) ? 0 : int(requested);
    }
    int lo=0,hi=0;
    MPI_Allreduce(&width,&lo,1,MPI_INT,MPI_MIN,grid.comm());
    MPI_Allreduce(&width,&hi,1,MPI_INT,MPI_MAX,grid.comm());
    if (!lo || lo!=hi) throw std::invalid_argument("GDLA_MPI_DENSE_PANEL must match on all ranks and be in [1,128]");
    return std::min(width,int(grid.atoms().size()));
}
