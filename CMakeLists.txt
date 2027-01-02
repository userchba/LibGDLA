cmake_minimum_required(VERSION 3.18)
project(LibGDLA VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(LibDDLA CONFIG REQUIRED)
find_package(BLAS REQUIRED)
find_path(LIBRI_INCLUDE_DIR RI/global/Tensor.hpp REQUIRED)
find_path(CEREAL_INCLUDE_DIR cereal/cereal.hpp REQUIRED)

add_library(gdla src/options.cpp src/pgemm.cpp src/factor.cpp src/periodic_exx_plan.cpp src/indexed_exx_plan.cpp src/periodic_gw_balance.cpp
    src/periodic_local_exchange.cpp)
set_target_properties(gdla PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(gdla::gdla ALIAS gdla)
target_compile_features(gdla PUBLIC cxx_std_17)
target_include_directories(gdla PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
    "$<BUILD_INTERFACE:${LIBRI_INCLUDE_DIR}>"
    "$<BUILD_INTERFACE:${CEREAL_INCLUDE_DIR}>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
# The host BLAS must precede GPU solver libraries that also export LAPACK
# names. In particular DTK's hipsolver exports a different Fortran POTRF ABI.
target_link_libraries(gdla PUBLIC BLAS::BLAS ddla::ddla MPI::MPI_CXX)
option(GDLA_TEST_GPU "Run the matrix and contraction tests on the LibDDLA GPU backend" OFF)
option(GDLA_ENABLE_LIBRI_BACKEND "Enable optional LibRI contraction backend in LibGDLA" OFF)

set(GDLA_HAS_LIBRI_BACKEND 0)
set(GDLA_HAS_LIBRI_FINE_GRAINED_LOCK 0)
if(GDLA_ENABLE_LIBRI_BACKEND)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    find_path(LIBCOMM_INCLUDE_DIR Comm/Comm_Tools.h REQUIRED)
    target_include_directories(gdla PUBLIC "$<BUILD_INTERFACE:${LIBCOMM_INCLUDE_DIR}>")
    set(GDLA_HAS_LIBRI_BACKEND 1)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES "${LIBRI_INCLUDE_DIR}" "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX OpenMP::OpenMP_CXX)
    unset(GDLA_LIBRI_FINE_GRAINED_LOCK_CHECK CACHE)
    check_cxx_source_compiles("
        #include <RI/ri/LRI.h>
        #include <complex>
        void f(RI::LRI<int, int, 3, double>& r, RI::LRI<int, int, 3, std::complex<double>>& c) {
            r.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
            c.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
        }
        int main() { return 0; }" GDLA_LIBRI_FINE_GRAINED_LOCK_CHECK)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(GDLA_LIBRI_FINE_GRAINED_LOCK_CHECK)
        set(GDLA_HAS_LIBRI_FINE_GRAINED_LOCK 1)
    endif()
else()
    find_package(OpenMP QUIET COMPONENTS CXX)
endif()
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(gdla PUBLIC OpenMP::OpenMP_CXX)
endif()

if(BUILD_TESTING)
    find_path(LIBCOMM_INCLUDE_DIR Comm/Comm_Tools.h)
    add_executable(gdla_panel_failure_test tests/panel_failure.cpp)
    target_include_directories(gdla_panel_failure_test PRIVATE src)
    target_link_libraries(gdla_panel_failure_test PRIVATE gdla)
    add_test(NAME panel_failure_cpu_2
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:gdla_panel_failure_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(panel_failure_cpu_2 PROPERTIES PROCESSORS 2 TIMEOUT 30)
    if(GDLA_TEST_GPU)
        add_test(NAME panel_failure_gpu_2
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:gdla_panel_failure_test> ${MPIEXEC_POSTFLAGS} --gpu)
        set_tests_properties(panel_failure_gpu_2 PROPERTIES PROCESSORS 2 TIMEOUT 60)
    endif()

    function(gdla_add_la_test suite backend np)
        set(args)
        if(backend STREQUAL "gpu")
            set(args --gpu)
        endif()
        add_test(NAME ${suite}_${backend}_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_${suite}_test> ${MPIEXEC_POSTFLAGS} ${args})
        set_tests_properties(${suite}_${backend}_${np} PROPERTIES PROCESSORS ${np} TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endfunction()
    foreach(suite IN ITEMS matrix factor uplo)
        add_executable(gdla_${suite}_test tests/${suite}.cpp)
        target_link_libraries(gdla_${suite}_test PRIVATE gdla)
        foreach(np IN ITEMS 1 4 6)
            gdla_add_la_test(${suite} cpu ${np})
        endforeach()
        if(GDLA_TEST_GPU)
            foreach(np IN ITEMS 1 4)
                gdla_add_la_test(${suite} gpu ${np})
            endforeach()
        endif()
    endforeach()
endif()
include(cmake/AtomPairGPU.cmake)
# Generated capability header; CMakeLists.txt and AtomPairGPU.cmake decide the values.
configure_file(include/gdla/gdla_config.h.in
    "${CMAKE_CURRENT_BINARY_DIR}/include/gdla/gdla_config.h" @ONLY)
include(cmake/Contractions.cmake)
set(GDLA_WITH_OPENMP "${OpenMP_CXX_FOUND}")

install(TARGETS gdla EXPORT LibGDLATargets)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" PATTERN "*.in" EXCLUDE)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/gdla/gdla_config.h"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gdla")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/LibGDLA/licenses")
install(DIRECTORY licenses/ DESTINATION "${CMAKE_INSTALL_DATADIR}/LibGDLA/licenses")
set(gdla_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/LibGDLA")
configure_package_config_file(cmake/LibGDLAConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/LibGDLAConfig.cmake" INSTALL_DESTINATION "${gdla_cmake_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/LibGDLAConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/LibGDLAConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/LibGDLAConfigVersion.cmake"
        DESTINATION "${gdla_cmake_dir}")
install(EXPORT LibGDLATargets NAMESPACE gdla:: DESTINATION "${gdla_cmake_dir}")
