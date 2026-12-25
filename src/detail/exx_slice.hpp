#pragma once
namespace gdla::contractions::exx_detail {
// Select rows and columns independently in a batch of row-major matrices.
// Null index arrays select the entire respective axis.
struct Slice {
    int batches, rows, cols, source_rows, source_cols;
    const int *r, *c;
    int size() const { return batches*rows*cols; }
    bool identity() const { return !r && !c; }
};
void device_slice(void* stream, double* dst, const double* src, Slice s, bool scatter);
} // namespace gdla::contractions::exx_detail
