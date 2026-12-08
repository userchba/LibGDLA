// Merge J into the contracted dimension of an atom-pair closure. Keep the
// selected J positions in their original order when sparse tiles are absent.
struct Chi0JCell {
    size_t id;
    unsigned mask;
};

struct Chi0JSelection {
    int center;
    unsigned char positions[8];
};

__global__ void gather_chi0_inner(const double *packed, double *selected, const Chi0JSelection *jobs,
                                  int span, int active, int count, int tile) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= span) return;
    const auto &op = jobs[blockIdx.y];
    const int chunk = i / tile;
    const int src = (op.center * (span / active) * count) +
                    (chunk / active * count + op.positions[chunk % active]) * tile + i % tile;
    selected[size_t(blockIdx.y) * span + i] = packed[src];
}

// Within one batch, gather each distinct (local center, active J set) once.
struct Chi0SelectedOperand {
    std::vector<int> slots;
    std::vector<Chi0JSelection> jobs;
    Buffer<Chi0JSelection> device_jobs;
    Buffer<double> data;

    void pack(const std::vector<Chi0JCell> &cells, size_t first, size_t end, bool left,
              int centers, int cols, int count, int active, int p, int u, const double *source) {
        const int masks = 1 << count;
        slots.assign(centers * masks, -1);
        jobs.clear();
        for (size_t i = first; i < end; ++i) {
            const auto &cell = cells[i];
            const int center = left ? cell.id / cols : cell.id % cols;
            int &slot = slots[center * masks + cell.mask];
            if (slot >= 0) continue;
            slot = static_cast<int>(jobs.size());
            Chi0JSelection op{center, {}};
            int n = 0;
            for (int j = 0; j < count; ++j)
                if (cell.mask & (1u << j)) op.positions[n++] = j;
            jobs.push_back(op);
        }
        const int span = u * active * p*p;
        device_jobs.upload(jobs);
        data.reserve(jobs.size()*span);
        dim3 blocks((span + 255)/256, static_cast<unsigned>(jobs.size()));
        gather_chi0_inner<<<blocks, 256>>>(source, data.ptr(), device_jobs.ptr(), span, active, count, p*p);
        check(GPU_RUNTIME(GetLastError)());
    }

    const double *at(size_t center, unsigned mask, int count, size_t span) const {
        return data.ptr() + size_t(slots[(center << count) + mask]) * span;
    }
};

void chi0_grouped_direct(const Grid &grid, int p, int u, int width, const Chi0Adjacency &x_rows,
                         const Chi0Adjacency &c_rows, const Chi0Adjacency &g_rows,
                         const double *x, const double *c, const double *g, Field &sum,
                         Engine &engine, bool upper_only, std::map<int, Buffer<double>> *panels) {
    const int atoms = static_cast<int>(grid.atoms().size()), tile = u*p*p;
    const int rows = static_cast<int>(grid.row_atoms().size()), cols = static_cast<int>(grid.col_atoms().size());
    MpiDenseStrip x_strip(engine.mpi_dense_payload), c_strip(engine.mpi_dense_payload);
    Buffer<double> packed_x, packed_c;
    Chi0SelectedOperand selected_x, selected_c;
    for (int begin = 0; begin < atoms; begin += width) {
        const int count = std::min(width, atoms - begin);
        const auto pack = [&](MpiDenseStrip &strip, const double *source, bool row, Buffer<double> &packed) {
            const int centers = row ? rows : cols;
            const int words = centers * count * tile;
            const double *input = strip.get(grid, source, tile, row, begin, count);
            packed.reserve(words);
            pack_chi0_direct<<<(words + 255) / 256, 256>>>(input, packed.ptr(), centers, count, p, u);
            check(GPU_RUNTIME(GetLastError)());
        };
        pack(x_strip, x, true, packed_x);
        auto &right = panels ? (*panels)[begin] : packed_c;
        if (!panels || !right.ptr()) pack(c_strip, c, false, right);
        const auto mask = [&](const Chi0Adjacency &pattern, int ordinal) {
            unsigned bits = 0;
            for (int j = 0; j < count; ++j)
                if (pattern[ordinal].test(begin+j)) bits |= 1u << j;
            return bits;
        };
        std::vector<unsigned> xs(rows), cs(cols);
        for (int r = 0; r < rows; ++r) xs[r] = mask(x_rows, grid.myrow() + r*grid.nrows());
        for (int b = 0; b < cols; ++b) cs[b] = mask(c_rows, grid.mycol() + b*grid.ncols());
        std::array<std::vector<Chi0JCell>, 9> by_count;
        cells(grid, [&](size_t id, size_t r, size_t b, int a_id, int b_id) {
            const unsigned bits = xs[r] & cs[b];
            if (bits && (!upper_only || a_id <= b_id) &&
                g_rows[grid.myrow() + r*grid.nrows()].test(grid.mycol() + b*grid.ncols()))
                by_count[__builtin_popcount(bits)].push_back({id, bits});
        });
        for (int active = 1; active <= count; ++active) {
            const auto &items = by_count[active];
            const int q = active * p, span = active * tile;
            const size_t capacity = std::min<size_t>(32768, std::max<size_t>(1, engine.scratch_words / span));
            for (size_t first = 0; first < items.size(); first += capacity) {
                const size_t end = std::min(items.size(), first + capacity);
                if (active != count) {
                    selected_x.pack(items, first, end, true, rows, cols, count, active, p, u, packed_x.ptr());
                    selected_c.pack(items, first, end, false, cols, cols, count, active, p, u, right.ptr());
                }
                WeightedBatch batch(engine, Weight::GroupedCenters);
                for (size_t i = first; i < end; ++i) {
                    const auto [id, bits] = items[i];
                    const size_t r = id / cols, b = id % cols;
                    const double *left = active == count ? packed_x.ptr() + r*span : selected_x.at(r, bits, count, span);
                    const double *coeff = active == count ? right.ptr() + b*span : selected_c.at(b, bits, count, span);
                    // [mu,J,j,p] G_AB[p,s] -> tmp[mu,J,j,s];
                    // tmp[mu,K] C_B[nu,K]^T accumulates the full group, K=J*j*s.
                    batch.push({p,p,u,u,q,left,coeff,g+id*p*p,sum.output(id),size_t(span)});
                }
                batch.flush();
            }
        }
    }
}
