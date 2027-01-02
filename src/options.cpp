#include <gdla/options.hpp>

#include <mutex>

namespace gdla {
namespace {

std::mutex g_default_options_mutex;
Options g_default_options{};
thread_local const Options* g_active_options = nullptr;

} // namespace

Options default_options() {
    std::lock_guard<std::mutex> lock(g_default_options_mutex);
    return g_default_options;
}

void set_default_options(const Options& opts) {
    std::lock_guard<std::mutex> lock(g_default_options_mutex);
    g_default_options = opts;
}

void reset_default_options() {
    std::lock_guard<std::mutex> lock(g_default_options_mutex);
    g_default_options = Options{};
}

ScopedDefaultOptions::ScopedDefaultOptions(const Options& opts)
    : previous_(default_options()) {
    set_default_options(opts);
}

ScopedDefaultOptions::~ScopedDefaultOptions() {
    set_default_options(previous_);
}

namespace detail {

Options active_options() {
    if (g_active_options) return *g_active_options;
    return default_options();
}

ScopedOptions::ScopedOptions(const Options& opts) noexcept
    : previous_(g_active_options) {
    g_active_options = &opts;
}

ScopedOptions::~ScopedOptions() noexcept {
    g_active_options = previous_;
}

} // namespace detail

} // namespace gdla
