find_package(OpenMP QUIET COMPONENTS CXX)
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(gdla PUBLIC OpenMP::OpenMP_CXX)
endif()

if(BUILD_TESTING)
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
            add_test(NAME contractions_gpu_${np}
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${np}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:gdla_contractions_test> ${MPIEXEC_POSTFLAGS} --gpu)
            set_tests_properties(contractions_gpu_${np} PROPERTIES
                PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        endforeach()
    endif()
endif()
