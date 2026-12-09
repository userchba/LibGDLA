#pragma once

namespace gdla::contractions {

// The selected layout and its numerical transport for the last completed call.
struct Chi0Dispatch {
    const char* layout = "none";
    const char* transport = "none";
};

} // namespace gdla::contractions
