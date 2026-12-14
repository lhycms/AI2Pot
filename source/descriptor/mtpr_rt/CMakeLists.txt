# 3. Set dirs
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/descriptor/mtpr_rt)
file(MAKE_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib/descriptor/mtpr_rt)
file(MAKE_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/obj/descriptor/mtpr_rt)
file(MAKE_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})


# 4. Add subdirectory
if (CUDAToolkit_FOUND AND USE_CUDA)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/gpu)
endif()


# 5. compile
if (TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_library(linearMtpRtOp_cuda SHARED ${CMAKE_CURRENT_SOURCE_DIR}/src/linearMtpRt_cuda.cc)
    target_include_directories(linearMtpRtOp_cuda PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(linearMtpRtOp_cuda
                          PRIVATE
                          ${TORCH_LIBRARIES}
                          linear_mtp_rt_torch_launcher)
    target_compile_definitions(linearMtpRtOp_cuda PRIVATE USE_CUDA)

    add_library(mtpr_rt_bind_cuda SHARED ${CMAKE_CURRENT_SOURCE_DIR}/bind/mtpr_rt_bind_cuda.cc)
    target_include_directories(mtpr_rt_bind_cuda PRIVATE ${Python_INCLUDE_DIRS} ${TORCH_INCLUDE_DIRS})
    target_link_libraries(mtpr_rt_bind_cuda
                          PRIVATE
                          linearMtpRtOp_cuda
                          ${TORCH_LIBRARIES}
                          ${PYTHON_LIBRARIES})

    # Torch/CUDA engine behind the LAMMPS pair_style ai2pot_rt/kk. It is
    # installed into the ai2pot package (_lib) by `pip install ai2pot`; the
    # LAMMPS interface only links against this shared library.
    add_library(ai2pot_rt_lammps SHARED
                ${CMAKE_CURRENT_SOURCE_DIR}/lammps/ai2pot_rt_lmp_engine.cc
                ${CMAKE_CURRENT_SOURCE_DIR}/lammps/ai2pot_rt_lmp_kernels.cu)
    set_target_properties(ai2pot_rt_lammps PROPERTIES
        CUDA_STANDARD ${CUDA_STANDARD}
        CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}")
    target_include_directories(ai2pot_rt_lammps PRIVATE
                               ${CMAKE_CURRENT_SOURCE_DIR}/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/lammps
                               ${CMAKE_SOURCE_DIR}/descriptor/nnmtp_rt/include
                               ${CMAKE_SOURCE_DIR}/descriptor/nep_rt/include
                               ${TORCH_INCLUDE_DIRS})
    target_link_libraries(ai2pot_rt_lammps
                          PRIVATE
                          linearMtpRtOp_cuda
                          nnMtpRtOp_cuda
                          nepRtOp_cuda
                          linear_mtp_rt_torch_launcher
                          ${TORCH_LIBRARIES})
    target_compile_definitions(ai2pot_rt_lammps PRIVATE USE_CUDA)

    install(
        TARGETS
            mtpr_rt_bind_cuda
            linearMtpRtOp_cuda
            linear_mtp_rt_torch_launcher
            ai2pot_rt_lammps
        LIBRARY DESTINATION ai2pot/_lib
    )
endif()


# 6. compile test
if (BUILD_TEST AND TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_executable(test_linearMtp_rt ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_linearMtp_rt.cc)
    set_target_properties(test_linearMtp_rt PROPERTIES
        CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}"
        CUDA_STANDARD ${CUDA_STANDARD})
    target_link_libraries(test_linearMtp_rt
                          PRIVATE
                          linearMtpRtOp_cuda
                          mtpParam
                          linearMtpOp_cpu
                          ${TORCH_LIBRARIES}
                          gtest
                          gtest_main)
    gtest_discover_tests(
        test_linearMtp_rt
        DISCOVERY_TIMEOUT ${CMAKE_GTEST_DISCOVERY_TIMEOUT}
        DISCOVERY_MODE PRE_TEST)
endif()
