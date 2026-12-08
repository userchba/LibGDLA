// One immutable set of coefficients per grid. The low-level chi0 entry also
// accepts mutable maps, so equality must include tile bytes and sparse keys.
struct Chi0Coefficients {
    Map reference, reversed_c;
    Buffer<double> forward, reverse;
    Chi0Adjacency adjacency;
    Chi0DirectPanels direct_panels;
    std::map<int, Buffer<double>> grouped_panels;
    int group_width = 1;
    std::optional<double> triangle_norm;
    int device = -1, ao = 0, aux = 0;

    bool matches(const Map &c, int p, int u, int current_device) const {
        if (device != current_device || ao != p || aux != u || c.size() != reference.size())
            return false;
        auto entry = reference.begin();
        for (const auto &[key, tile] : c) {
            const auto &saved = entry->second;
            if (entry->first != key || !std::equal(tile.shape.begin(), tile.shape.end(),
                                                  saved.shape.begin(), saved.shape.end()) ||
                std::memcmp(tile.ptr(), saved.ptr(), tile.shape.get_shape_all() * sizeof(double)))
                return false;
            ++entry;
        }
        return true;
    }
};

// The private grid communicator is a stable owner even for an existing
// consumer of the Map-based ABI. MPI does not copy this attribute on dup.
int delete_chi0_coefficients(MPI_Comm, int, void *value, void *) {
    auto *old = static_cast<Chi0Coefficients *>(value);
    int previous = -1;
    const bool switch_device = GPU_RUNTIME(GetDevice)(&previous) == gpu::success && previous != old->device;
    if (switch_device) (void)GPU_RUNTIME(SetDevice)(old->device);
    delete old;
    if (switch_device) (void)GPU_RUNTIME(SetDevice)(previous);
    return MPI_SUCCESS;
}

int chi0_cache_key() {
    static const int key = [] {
        int result = MPI_KEYVAL_INVALID;
        if (MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, delete_chi0_coefficients,
                                   &result, nullptr) != MPI_SUCCESS)
            throw std::runtime_error("Failed to create the chi0 grid cache key");
        return result;
    }();
    return key;
}

Chi0Coefficients *find_chi0_coefficients(const Grid &grid, const Map &c, int p, int u, int device, int group_width) {
    Chi0Coefficients *cached = nullptr;
    int present = 0;
    const int key = chi0_cache_key();
    if (MPI_Comm_get_attr(grid.comm(), key, &cached, &present) != MPI_SUCCESS)
        throw std::runtime_error("Failed to access the chi0 coefficient cache");
    int hit = present && cached->group_width == group_width && cached->matches(c, p, u, device);
    if (MPI_Allreduce(MPI_IN_PLACE, &hit, 1, MPI_INT, MPI_MIN, grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("Failed to agree the chi0 coefficient cache state");
    if (hit) return cached;
    if (present && MPI_Comm_delete_attr(grid.comm(), key) != MPI_SUCCESS)
        throw std::runtime_error("Failed to release the previous chi0 coefficients");
    return nullptr;
}
