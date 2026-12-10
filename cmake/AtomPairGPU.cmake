# Select the device compiler from an explicit backend setting, an exported
# LibDDLA property/variable, or (fallback) LibDDLA's link interface.
set(GDLA_GPU_BACKEND "AUTO" CACHE STRING "GPU backend for atom-pair kernels: AUTO, HIP, CUDA, or OFF")
set_property(CACHE GDLA_GPU_BACKEND PROPERTY STRINGS AUTO HIP CUDA OFF)

set(gdla_device_language "")
if(GDLA_GPU_BACKEND STREQUAL "HIP")
    set(gdla_device_language HIP)
elseif(GDLA_GPU_BACKEND STREQUAL "CUDA")
    set(gdla_device_language CUDA)
elseif(GDLA_GPU_BACKEND STREQUAL "OFF")
    set(gdla_device_language "")
elseif(GDLA_GPU_BACKEND STREQUAL "AUTO")
    set(gdla_ddla_backend "")
    if(DEFINED DDLA_GPU_BACKEND AND NOT DDLA_GPU_BACKEND STREQUAL "")
        set(gdla_ddla_backend "${DDLA_GPU_BACKEND}")
    else()
        get_target_property(gdla_ddla_backend ddla::ddla INTERFACE_DDLA_GPU_BACKEND)
    endif()
    if(gdla_ddla_backend MATCHES "^(HIP|ROCM)$")
        set(gdla_device_language HIP)
    elseif(gdla_ddla_backend MATCHES "^CUDA$")
        set(gdla_device_language CUDA)
    else()
        get_target_property(gdla_ddla_links ddla::ddla INTERFACE_LINK_LIBRARIES)
        if(gdla_ddla_links MATCHES "hip::|hipblas|rocblas|amdhip64")
            set(gdla_device_language HIP)
        elseif(gdla_ddla_links MATCHES "CUDA::|cublas|cudart")
            set(gdla_device_language CUDA)
        endif()
    endif()
else()
    message(FATAL_ERROR "Invalid GDLA_GPU_BACKEND='${GDLA_GPU_BACKEND}'; expected AUTO, HIP, CUDA, or OFF")
endif()

# Capabilities written to the generated gdla/gdla_config.h, each 0 or 1.
foreach(flag ATOM_PAIR_KERNELS CHI0_KERNELS DDLA_BUFFER_COMMUNICATION PERIODIC_CCL PERIODIC_MPI SHARED_X)
    set(GDLA_HAS_${flag} 0)
endforeach()

option(GDLA_ENABLE_RCCL "Enable HIP RCCL transport for distributed Gamma GPU contractions" OFF)
option(GDLA_ENABLE_NCCL "Enable CUDA NCCL transport for distributed Gamma GPU contractions" OFF)
option(GDLA_ENABLE_GPU_AWARE_MPI "Enable LibDDLA MPI transport with a verified device-aware MPI runtime" OFF)
if(gdla_device_language)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES ddla::ddla MPI::MPI_CXX)
    check_cxx_source_compiles("
        #include <ddla/ddla_handle_t.h>
        int main() {
            using namespace ddla;
            ddlaBroadcast(nullptr, DdlaCommScope::Row, nullptr, 0, 0);
            ddlaExchange(nullptr, DdlaCommScope::Grid, nullptr, nullptr, 0, 0);
        }" GDLA_DDLA_HAS_BUFFER_COMMUNICATION)
    # GPU handles of a LibDDLA built with NCCL/RCCL default to CCL; otherwise
    # they pass device buffers to MPI. A LibDDLA older than DDLA_HAS_CCL counts
    # as one without CCL. Probe again on every configure, since LibDDLA_DIR may
    # change in an existing build directory.
    unset(GDLA_DDLA_HAS_CCL CACHE)
    check_cxx_source_compiles("
        #include <ddla/ddla_config.h>
        #if !DDLA_HAS_CCL
        #error LibDDLA GPU handles do not default to NCCL/RCCL
        #endif
        int main() { return 0; }" GDLA_DDLA_HAS_CCL)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(GDLA_DDLA_HAS_BUFFER_COMMUNICATION)
        set(GDLA_HAS_DDLA_BUFFER_COMMUNICATION 1)
    endif()
endif()
if(GDLA_ENABLE_GPU_AWARE_MPI)
    if(NOT gdla_device_language)
        message(FATAL_ERROR "GDLA_ENABLE_GPU_AWARE_MPI requires the HIP or CUDA backend")
    endif()
    if(NOT GDLA_DDLA_HAS_BUFFER_COMMUNICATION)
        message(FATAL_ERROR "GDLA_ENABLE_GPU_AWARE_MPI requires LibDDLA with ddlaBroadcast and ddlaExchange")
    endif()
    target_compile_definitions(gdla PRIVATE GDLA_HAS_PANEL_MPI=1)
    set(GDLA_HAS_PERIODIC_MPI 1)
endif()
if(GDLA_ENABLE_RCCL)
    if(NOT gdla_device_language STREQUAL "HIP")
        message(FATAL_ERROR "GDLA_ENABLE_RCCL requires the HIP backend")
    endif()
    find_path(GDLA_RCCL_INCLUDE_DIR rccl/rccl.h HINTS "$ENV{ROCM_PATH}/include" REQUIRED)
    find_library(GDLA_RCCL_LIBRARY rccl HINTS "$ENV{ROCM_PATH}/lib" "$ENV{ROCM_PATH}/lib64" REQUIRED)
    target_include_directories(gdla PRIVATE "${GDLA_RCCL_INCLUDE_DIR}")
    target_link_libraries(gdla PRIVATE "${GDLA_RCCL_LIBRARY}")
    target_compile_definitions(gdla PRIVATE GDLA_ENABLE_RCCL=1 GDLA_HAS_PANEL_CCL=1)
    set(GDLA_HAS_PERIODIC_CCL 1)
endif()
if(GDLA_ENABLE_NCCL)
    if(NOT gdla_device_language STREQUAL "CUDA")
        message(FATAL_ERROR "GDLA_ENABLE_NCCL requires the CUDA backend")
    endif()
    find_path(GDLA_NCCL_INCLUDE_DIR nccl.h HINTS "$ENV{NCCL_ROOT}/include" REQUIRED)
    find_library(GDLA_NCCL_LIBRARY nccl HINTS "$ENV{NCCL_ROOT}/lib" "$ENV{NCCL_ROOT}/lib64" REQUIRED)
    target_include_directories(gdla PRIVATE "${GDLA_NCCL_INCLUDE_DIR}")
    target_link_libraries(gdla PRIVATE "${GDLA_NCCL_LIBRARY}")
    target_compile_definitions(gdla PRIVATE GDLA_ENABLE_NCCL=1 GDLA_HAS_PANEL_CCL=1)
    set(GDLA_HAS_PERIODIC_CCL 1)
endif()

if(gdla_device_language STREQUAL "HIP")
    if(CMAKE_VERSION VERSION_LESS 3.21)
        message(FATAL_ERROR "Compiling HIP atom-pair kernels requires CMake 3.21 or later")
    endif()
    enable_language(HIP)
elseif(gdla_device_language STREQUAL "CUDA")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

target_sources(gdla PRIVATE src/periodic_ccl.cpp)
if(gdla_device_language)
    if(POLICY CMP0119)
        cmake_policy(SET CMP0119 NEW)
    endif()
    set(gdla_device_sources src/atom_pair_gpu.cpp src/periodic_chi_gpu.cpp)
    set_source_files_properties(${gdla_device_sources} src/periodic_ccl.cpp PROPERTIES LANGUAGE ${gdla_device_language})
    target_sources(gdla PRIVATE ${gdla_device_sources})
    set_target_properties(gdla PROPERTIES
        ${gdla_device_language}_STANDARD 17 ${gdla_device_language}_STANDARD_REQUIRED ON)
    set(GDLA_HAS_ATOM_PAIR_KERNELS 1)
    set(GDLA_HAS_CHI0_KERNELS 1)
    target_compile_definitions(gdla PRIVATE OMPI_SKIP_MPICXX=1)
    target_include_directories(gdla PRIVATE ${MPI_CXX_INCLUDE_DIRS})
    if(gdla_device_language STREQUAL "CUDA")
        target_link_libraries(gdla PRIVATE CUDA::cublas)
        if(OpenMP_CXX_FOUND)
            target_compile_options(gdla PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>")
        endif()
    elseif(OpenMP_CXX_FOUND)
        target_compile_options(gdla PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:-fopenmp>")
    endif()
endif()

# Periodic chi0 can share X between devices through GPU-aware MPI, or through
# CCL with LibDDLA device buffers when LibDDLA itself uses NCCL/RCCL.
if(GDLA_HAS_PERIODIC_MPI OR (GDLA_HAS_PERIODIC_CCL AND GDLA_HAS_DDLA_BUFFER_COMMUNICATION AND GDLA_DDLA_HAS_CCL))
    set(GDLA_HAS_SHARED_X 1)
elseif(GDLA_HAS_PERIODIC_CCL AND GDLA_HAS_DDLA_BUFFER_COMMUNICATION)
    message(STATUS "LibDDLA does not set DDLA_HAS_CCL: "
                   "periodic chi0 GPU runs default to the atom-pair layout")
endif()
