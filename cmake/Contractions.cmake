if(BUILD_TESTING)
    set(gdla_test_gamma_gpu FALSE)
    set(gdla_test_gamma_multi_gpu FALSE)
    if(GDLA_TEST_GPU AND gdla_device_language)
        set(gdla_test_gamma_gpu TRUE)
        if(GDLA_ENABLE_RCCL OR GDLA_ENABLE_NCCL OR GDLA_ENABLE_GPU_AWARE_MPI)
            set(gdla_test_gamma_multi_gpu TRUE)
        endif()
    endif()
    add_executable(gdla_public_dense_fixed_test tests/public_dense_fixed.cpp)
    target_link_libraries(gdla_public_dense_fixed_test PRIVATE gdla)
    foreach(np IN ITEMS 1 2)
        gdla_add_la_test(public_dense_fixed cpu ${np})
        if((gdla_test_gamma_gpu AND np EQUAL 1) OR gdla_test_gamma_multi_gpu)
            gdla_add_la_test(public_dense_fixed gpu ${np})
        endif()
    endforeach()
    if(gdla_test_gamma_gpu)
        # Three atoms with two J entries per panel exercises accumulation of the last panel.
        add_test(NAME dense_pair_gemm_gpu_1
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                    ${MPIEXEC_POSTFLAGS} --gpu)
        set_tests_properties(dense_pair_gemm_gpu_1 PROPERTIES TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GDLA_H11_DENSE=1;GDLA_TERM22_DENSE=1;GDLA_TERM22_J_PANEL=2")
    endif()
    if(gdla_test_gamma_multi_gpu)
        add_test(NAME mpi_dense_pair_gpu_4
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                    ${MPIEXEC_POSTFLAGS} --gpu --mpi-dense-pair)
        set_tests_properties(mpi_dense_pair_gpu_4 PROPERTIES PROCESSORS 4 TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GDLA_MPI_DENSE_PAIR=1")
        add_executable(gdla_term22_3d_test tests/term22_3d.cpp)
        target_link_libraries(gdla_term22_3d_test PRIVATE gdla)
        add_test(NAME term22_3d_gpu_4
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_term22_3d_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(term22_3d_gpu_4 PROPERTIES PROCESSORS 4 TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GDLA_MPI_DENSE_PAIR=1")
        add_executable(gdla_term22_3d_bench tests/term22_3d_bench.cpp)
        target_link_libraries(gdla_term22_3d_bench PRIVATE gdla)
    elseif(gdla_test_gamma_gpu)
        add_test(NAME gamma_device_transport_required_gpu_2
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                    ${MPIEXEC_POSTFLAGS} --gpu --expect-no-device-transport)
        set_tests_properties(gamma_device_transport_required_gpu_2 PROPERTIES PROCESSORS 2 TIMEOUT 60
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endif()
    set(cache_test_backends cpu)
    if(gdla_test_gamma_gpu)
        list(APPEND cache_test_backends gpu)
    endif()
    foreach(backend IN LISTS cache_test_backends)
        set(device_arg)
        if(backend STREQUAL "gpu")
            set(device_arg --gpu)
        endif()
        add_test(NAME dense_fixed_cache_${backend}_1
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                    ${MPIEXEC_POSTFLAGS} ${device_arg} --cache-lifecycle)
        set_tests_properties(dense_fixed_cache_${backend}_1 PROPERTIES TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    # The independent legacy GW and RPA reference needs LibComm, cereal and OpenMP.
    if(NOT LIBCOMM_INCLUDE_DIR OR NOT CEREAL_INCLUDE_DIR)
        message(FATAL_ERROR "Contraction tests require LIBCOMM_INCLUDE_DIR and CEREAL_INCLUDE_DIR")
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    add_executable(gdla_contractions_test tests/contractions.cpp)
    target_include_directories(gdla_contractions_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_contractions_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4 6)
        add_test(NAME contractions_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_contractions_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(contractions_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    add_executable(gdla_periodic_gw_test tests/periodic_gw.cpp)
    target_include_directories(gdla_periodic_gw_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_periodic_gw_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4 8)
        add_test(NAME periodic_gw_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_gw_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    # The schedule test also runs with the whole OpenMP team, which takes the
    # threaded and unthreaded tile paths. Three threads per rank: reserve three
    # cores per rank and keep BLAS single-threaded. Open MPI and OpenMP leave
    # the threads unbound, so an OMP_PROC_BIND in the caller's environment
    # cannot pin both ranks' threads to the same cores (other launchers need
    # their own unbound option in MPIEXEC_PREFLAGS).
    add_test(NAME periodic_gw_cpu_threads_2
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(periodic_gw_cpu_threads_2 PROPERTIES
        PROCESSORS 6 TIMEOUT 300
        ENVIRONMENT "OMP_NUM_THREADS=3;OMP_PROC_BIND=false;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1;OMPI_MCA_hwloc_base_binding_policy=none")
    # One thread on rank 0 and three on rank 1, with single-thread BLAS.
    add_test(NAME periodic_gw_cpu_close22_owners_2
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS} --close22-owners)
    set_tests_properties(periodic_gw_cpu_close22_owners_2 PROPERTIES
        PROCESSORS 4 TIMEOUT 60
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=false;OMP_PROC_BIND=false;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1;OMPI_MCA_hwloc_base_binding_policy=none")
    add_executable(gdla_periodic_chi0_test tests/periodic_chi0.cpp)
    target_include_directories(gdla_periodic_chi0_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_periodic_chi0_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4)
        add_test(NAME periodic_chi0_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_chi0_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_chi0_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    add_executable(gdla_periodic_loop3_test tests/periodic_loop3.cpp)
    target_include_directories(gdla_periodic_loop3_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_periodic_loop3_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4)
        add_test(NAME periodic_loop3_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_loop3_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_loop3_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    add_executable(gdla_periodic_matrix_bridge_test tests/periodic_matrix_bridge.cpp)
    target_link_libraries(gdla_periodic_matrix_bridge_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4)
        add_test(NAME periodic_matrix_bridge_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_matrix_bridge_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_matrix_bridge_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    # A rank-local allocation failure must throw on every rank, never hang.
    add_executable(gdla_periodic_failure_test tests/periodic_failure.cpp)
    target_link_libraries(gdla_periodic_failure_test PRIVATE gdla)
    set(gdla_periodic_failure_modes cpu)
    if(GDLA_TEST_GPU)
        list(APPEND gdla_periodic_failure_modes gpu)
    endif()
    foreach(mode IN LISTS gdla_periodic_failure_modes)
        set(flag)
        if(NOT mode STREQUAL "cpu")
            set(flag --${mode})
        endif()
        add_test(NAME periodic_failure_${mode}_2
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_failure_test> ${MPIEXEC_POSTFLAGS} ${flag})
        set_tests_properties(periodic_failure_${mode}_2 PROPERTIES
            PROCESSORS 2 TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    if(GDLA_TEST_GPU)
        foreach(np IN ITEMS 1 4)
            add_test(NAME periodic_chi0_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_chi0_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(periodic_chi0_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            add_test(NAME periodic_gw_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(periodic_gw_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            add_test(NAME periodic_loop3_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_loop3_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(periodic_loop3_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            add_test(NAME periodic_matrix_bridge_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_matrix_bridge_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(periodic_matrix_bridge_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            if((gdla_test_gamma_gpu AND np EQUAL 1) OR gdla_test_gamma_multi_gpu)
                add_test(NAME contractions_gpu_${np}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_contractions_test> ${MPIEXEC_POSTFLAGS} --gpu)
                set_tests_properties(contractions_gpu_${np} PROPERTIES
                    PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            endif()
        endforeach()
    endif()
endif()
