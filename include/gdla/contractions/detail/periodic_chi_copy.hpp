#pragma once

#include <cstddef>

namespace gdla::contractions::periodic_detail {

// Both views use the same logical indices (auxiliary, partner AO, local AO).
// The strides are in scalar elements. A missing source represents a zero tile.
struct ChiCopy {
    const void* source;
    void* target;
    std::size_t source_stride[3];
    std::size_t target_stride[3];
    int extent[3];
};

void copy_chi_tiles(void* stream,const ChiCopy* device_copies,std::size_t count,
                    std::size_t largest_tile,int scalar_bytes);

struct BlockNormSpec {
    const void* data;
    std::size_t size;
};

void compute_block_max_norms(void* stream,const BlockNormSpec* device_specs,
                             std::size_t count,int scalar_bytes,
                             double* device_norms);

} // namespace gdla::contractions::periodic_detail
