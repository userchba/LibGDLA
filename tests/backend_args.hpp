#pragma once

#include <ddla/ddla_handle_t.h>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace gdla::test {

struct BackendArgs {
    ddla::DdlaBackend backend;
    std::optional<ddla::DdlaCommunication> communication;

    bool on_device() const { return backend == ddla::DdlaBackend::GPU; }
};

inline BackendArgs backend_args(int argc, char **argv) {
    using Backend = ddla::DdlaBackend;
    using Communication = ddla::DdlaCommunication;
    if (argc == 1) return {Backend::CPU, {}};
    if (argc == 2) {
        const std::string_view arg = argv[1];
        if (arg == "--gpu") return {Backend::GPU, {}};
        if (arg == "--mpi") return {Backend::GPU, Communication::MPI};
        if (arg == "--ccl") return {Backend::GPU, Communication::CCL};
    }
    throw std::invalid_argument("Expected no argument or one of --gpu, --mpi, --ccl");
}

} // namespace gdla::test
