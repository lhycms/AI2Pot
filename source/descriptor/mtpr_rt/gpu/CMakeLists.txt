# 3. Set dirs
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/descriptor/mtpr_rt/gpu)
file(MAKE_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib/descriptor/mtpr_rt/gpu)
file(MAKE_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/obj/descriptor/mtpr_rt/gpu)
file(MAKE_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})


# 5. compile
add_library(linear_mtp_rt_torch_launcher SHARED ${CMAKE_CURRENT_SOURCE_DIR}/src/linearMtpRt_torch_launcher.cu)
set_target_properties(linear_mtp_rt_torch_launcher PROPERTIES
    CUDA_SEPARATE_COMPILATION on
    CUDA_STANDARD ${CUDA_STANDARD}
    CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}")
if (USE_CUDA AND CUDAToolkit_FOUND)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE USE_CUDA)
endif()

# Profiling-only phase switches (all disabled by default)
if (RT_DEBUG_SKIP_ENERGY)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_ENERGY=1)
endif()
if (RT_DEBUG_SKIP_CHAIN)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_CHAIN=1)
endif()
if (RT_DEBUG_SKIP_FORCE)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_FORCE=1)
endif()
if (RT_DEBUG_SKIP_CACHE)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_CACHE=1)
endif()
if (RT_DEBUG_SKIP_INIT)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_INIT=1)
endif()
if (RT_DEBUG_SKIP_SEED)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_SEED=1)
endif()
if (RT_DEBUG_SKIP_FLUSH)
    target_compile_definitions(linear_mtp_rt_torch_launcher PRIVATE RT_SKIP_FLUSH=1)
endif()
