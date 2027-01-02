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
    if(gdla_test_gamma_gpu AND gdla_device_language STREQUAL "CUDA")
        # The sparse 13/61 case uses ordinary atom pairs. Mixed shapes retain their default dispatch.
        add_test(NAME weight_algo0_gpu_1
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                    ${MPIEXEC_POSTFLAGS} --gpu)
        set_tests_properties(weight_algo0_gpu_1 PROPERTIES TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GDLA_EXPERIMENT_WEIGHT_ALGO0=1")
    endif()
    if(gdla_test_gamma_multi_gpu)
        add_test(NAME mpi_dense_pair_gpu_4
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                    ${MPIEXEC_POSTFLAGS} --gpu --mpi-dense-pair)
        set_tests_properties(mpi_dense_pair_gpu_4 PROPERTIES PROCESSORS 4 TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GDLA_MPI_DENSE_PAIR=1")
        foreach(mode IN ITEMS auto disabled)
            set(pair_setting)
            if(mode STREQUAL "disabled")
                set(pair_setting GDLA_MPI_DENSE_PAIR=0)
            endif()
            add_test(NAME mpi_dense_${mode}_gpu_4
                COMMAND ${CMAKE_COMMAND} -E env --unset=GDLA_MPI_DENSE_PAIR ${pair_setting}
                        "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 4
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_public_dense_fixed_test>
                        ${MPIEXEC_POSTFLAGS} --gpu --mpi-dense-${mode})
            set_tests_properties(mpi_dense_${mode}_gpu_4 PROPERTIES PROCESSORS 4 TIMEOUT 300
                ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        endforeach()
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
    add_test(NAME periodic_gw_cpu_pair_off_2
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(periodic_gw_cpu_pair_off_2 PROPERTIES
        PROCESSORS 2 TIMEOUT 300
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;LIBGDLA_PERIODIC_GW_PAIR=0")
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
    # 6 and 8 ranks leave right atoms that no species dealing balances.
    foreach(np IN ITEMS 1 4 6 8)
        add_test(NAME periodic_chi0_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_chi0_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_chi0_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    add_executable(gdla_periodic_exx_plan_test tests/periodic_exx_plan.cpp)
    target_link_libraries(gdla_periodic_exx_plan_test PRIVATE gdla)
    gdla_add_la_test(periodic_exx_plan cpu 1)
    if(gdla_test_gamma_gpu)
        gdla_add_la_test(periodic_exx_plan gpu 1)
    endif()
    add_executable(gdla_periodic_exx_test tests/periodic_exx.cpp)
    target_include_directories(gdla_periodic_exx_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_periodic_exx_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4)
        add_test(NAME periodic_exx_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_exx_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_exx_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    add_executable(gdla_periodic_exx_gradient_test tests/periodic_exx_gradient.cpp)
    target_include_directories(gdla_periodic_exx_gradient_test PRIVATE "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_periodic_exx_gradient_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4)
        gdla_add_la_test(periodic_exx_gradient cpu ${np})
        if(GDLA_TEST_GPU AND GDLA_HAS_CHI0_KERNELS)
            gdla_add_la_test(periodic_exx_gradient gpu ${np})
        endif()
    endforeach()
    add_executable(gdla_periodic_hartree_test tests/periodic_hartree.cpp)
    target_include_directories(gdla_periodic_hartree_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
    target_link_libraries(gdla_periodic_hartree_test PRIVATE gdla OpenMP::OpenMP_CXX)
    foreach(np IN ITEMS 1 4)
        add_test(NAME periodic_hartree_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_hartree_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(periodic_hartree_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    if(EXISTS "${LIBRI_INCLUDE_DIR}/RI/physics/LR.h")
        add_executable(gdla_periodic_lr_test tests/periodic_lr.cpp)
        target_include_directories(gdla_periodic_lr_test PRIVATE "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
        target_link_libraries(gdla_periodic_lr_test PRIVATE gdla OpenMP::OpenMP_CXX)
        foreach(np IN ITEMS 1 4)
            add_test(NAME periodic_lr_cpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_lr_test> ${MPIEXEC_POSTFLAGS})
            set_tests_properties(periodic_lr_cpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        endforeach()
    endif()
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
            PROCESSORS 2 TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    if(GDLA_TEST_GPU AND GDLA_HAS_CHI0_KERNELS)
        add_test(NAME periodic_failure_compact_gpu_2
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_failure_test> ${MPIEXEC_POSTFLAGS} --gpu)
        set_tests_properties(periodic_failure_compact_gpu_2 PROPERTIES
            PROCESSORS 2 TIMEOUT 300
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;LIBGDLA_PERIODIC_GW_COMPACT=1")
    endif()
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
            add_test(NAME periodic_exx_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_exx_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(periodic_exx_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            add_test(NAME periodic_hartree_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_hartree_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(periodic_hartree_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            if(TARGET gdla_periodic_lr_test)
                add_test(NAME periodic_lr_gpu_${np}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_lr_test> ${MPIEXEC_POSTFLAGS} --gpu)
                set_tests_properties(periodic_lr_gpu_${np} PROPERTIES
                    PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            endif()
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
            if(GDLA_HAS_CHI0_KERNELS)
                add_test(NAME periodic_gw_compact_gpu_${np}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS} --gpu)
                set_tests_properties(periodic_gw_compact_gpu_${np} PROPERTIES
                    PROCESSORS ${np} TIMEOUT 300
                    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;LIBGDLA_PERIODIC_GW_COMPACT=1")
                add_test(NAME periodic_exx_compact_gpu_${np}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_exx_test> ${MPIEXEC_POSTFLAGS} --gpu)
                set_tests_properties(periodic_exx_compact_gpu_${np} PROPERTIES
                    PROCESSORS ${np} TIMEOUT 300
                    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;LIBGDLA_PERIODIC_GW_COMPACT=1")
                if(np GREATER 1)
                    add_test(NAME periodic_gw_row_gpu_${np}
                        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_gw_test> ${MPIEXEC_POSTFLAGS} --gpu)
                    set_tests_properties(periodic_gw_row_gpu_${np} PROPERTIES
                        PROCESSORS ${np} TIMEOUT 300
                        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;LIBGDLA_PERIODIC_GW_COMPACT=1;LIBGDLA_PERIODIC_GW_LAYOUT=row")
                endif()
                add_test(NAME periodic_matrix_bridge_compact_gpu_${np}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_periodic_matrix_bridge_test> ${MPIEXEC_POSTFLAGS} --gpu)
                set_tests_properties(periodic_matrix_bridge_compact_gpu_${np} PROPERTIES
                    PROCESSORS ${np} TIMEOUT 300
                    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;LIBGDLA_PERIODIC_GW_COMPACT=1")
            endif()
            if((gdla_test_gamma_gpu AND np EQUAL 1) OR gdla_test_gamma_multi_gpu)
                add_test(NAME contractions_gpu_${np}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_contractions_test> ${MPIEXEC_POSTFLAGS} --gpu)
                set_tests_properties(contractions_gpu_${np} PROPERTIES
                    PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
            endif()
        endforeach()
    endif()

    add_executable(gdla_superatom_test tests/superatom_clusters.cpp)
    target_link_libraries(gdla_superatom_test PRIVATE gdla)
    foreach(np IN ITEMS 1 2 4)
        add_test(NAME superatom_clusters_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_superatom_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(superatom_clusters_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        if((gdla_test_gamma_gpu AND np EQUAL 1) OR gdla_test_gamma_multi_gpu)
            add_test(NAME superatom_clusters_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_superatom_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(superatom_clusters_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 600 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        endif()
    endforeach()

    add_executable(gdla_superatom_bench tests/superatom_bench.cpp)
    target_link_libraries(gdla_superatom_bench PRIVATE gdla)

    add_executable(gdla_libri_backend_test tests/libri_backend.cpp)
    target_link_libraries(gdla_libri_backend_test PRIVATE gdla)
    foreach(np IN ITEMS 1 4)
        add_test(NAME libri_backend_cpu_${np}
            COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_libri_backend_test> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(libri_backend_cpu_${np} PROPERTIES
            PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
endif()
