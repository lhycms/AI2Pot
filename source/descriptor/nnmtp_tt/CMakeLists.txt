if (TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_library(nnmtp_tt_bind_cuda SHARED loss.cu)
    target_compile_definitions(nnmtp_tt_bind_cuda PRIVATE MAX_MTP_LEVEL=${MAX_MTP_LEVEL})
    set_target_properties(nnmtp_tt_bind_cuda PROPERTIES
        CUDA_STANDARD ${CUDA_STANDARD}
        CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/descriptor/nnmtp_tt")
    target_include_directories(nnmtp_tt_bind_cuda PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(nnmtp_tt_bind_cuda PRIVATE ${TORCH_LIBRARIES})
    install(TARGETS nnmtp_tt_bind_cuda LIBRARY DESTINATION ai2pot/_lib)
endif()
