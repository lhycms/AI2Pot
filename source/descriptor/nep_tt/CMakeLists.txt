if (TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_library(nep_tt_bind_cuda SHARED loss.cu)
    set_target_properties(nep_tt_bind_cuda PROPERTIES
        CUDA_STANDARD ${CUDA_STANDARD}
        CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/descriptor/nep_tt")
    target_include_directories(nep_tt_bind_cuda PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(nep_tt_bind_cuda PRIVATE ${TORCH_LIBRARIES})
    install(TARGETS nep_tt_bind_cuda LIBRARY DESTINATION ai2pot/_lib)
endif()
