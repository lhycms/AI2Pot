# 3. Set dirs
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/descriptor/nnmtp_rt)
file(MAKE_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib/descriptor/nnmtp_rt)
file(MAKE_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/obj/descriptor/nnmtp_rt)
file(MAKE_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})


# 4. Add subdirectory
if (CUDAToolkit_FOUND AND USE_CUDA)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/gpu)
endif()


# 5. compile
if (TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_library(nnMtpRtOp_cuda SHARED ${CMAKE_CURRENT_SOURCE_DIR}/src/nnMtpRt_cuda.cc)
    target_include_directories(nnMtpRtOp_cuda PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(nnMtpRtOp_cuda
                          PRIVATE
                          ${TORCH_LIBRARIES}
                          nnmtp_rt_torch_launcher)
    target_compile_definitions(nnMtpRtOp_cuda PRIVATE USE_CUDA)

    add_library(nnmtp_rt_bind_cuda SHARED ${CMAKE_CURRENT_SOURCE_DIR}/bind/nnmtp_rt_bind_cuda.cc)
    target_include_directories(nnmtp_rt_bind_cuda PRIVATE ${Python_INCLUDE_DIRS} ${TORCH_INCLUDE_DIRS})
    target_link_libraries(nnmtp_rt_bind_cuda
                          PRIVATE
                          nnMtpRtOp_cuda
                          ${TORCH_LIBRARIES}
                          ${PYTHON_LIBRARIES})

    install(
        TARGETS
            nnmtp_rt_bind_cuda
            nnMtpRtOp_cuda
            nnmtp_rt_torch_launcher
        LIBRARY DESTINATION ai2pot/_lib
    )
endif()


# 6. compile test
if (BUILD_TEST AND TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_executable(test_nnMtp_rt ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nnMtp_rt.cc)
    set_target_properties(test_nnMtp_rt PROPERTIES
        CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}"
        CUDA_STANDARD ${CUDA_STANDARD})
    target_link_libraries(test_nnMtp_rt
                          PRIVATE
                          nnMtpRtOp_cuda
                          mtpParam_nnMtp
                          nnMtpOp_cpu
                          ${TORCH_LIBRARIES}
                          gtest
                          gtest_main)
    if (USE_OPENMP)
        target_link_libraries(test_nnMtp_rt PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(
        test_nnMtp_rt
        DISCOVERY_TIMEOUT ${CMAKE_GTEST_DISCOVERY_TIMEOUT}
        DISCOVERY_MODE PRE_TEST)
endif()
