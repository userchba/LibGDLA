#pragma once
namespace gdla::contractions::exx_detail {
// Convert F[aux, retained pairs] to a rectangular [p,aux,k] panel.
// The p x k map addresses compact columns and -1 marks a screened hole.
struct EXXPanel {
    int np, nv, nk, stride;
    const int* map;
    bool dense;
};
void device_exx_panel(void* stream, double* dst, const double* f, EXXPanel panel);
void device_exx_norms(void* stream, double* norms, const double* e, int m, int n);
} // namespace gdla::contractions::exx_detail
