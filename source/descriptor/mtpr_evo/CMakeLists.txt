if (TORCH_OP AND USE_CUDA AND CUDAToolkit_FOUND)
    add_library(mtpr_evo_bind_cuda SHARED frame.cu original.cu)
    target_compile_definitions(mtpr_evo_bind_cuda PRIVATE MAX_MTP_LEVEL=${MAX_MTP_LEVEL})
    set_target_properties(mtpr_evo_bind_cuda PROPERTIES
        CUDA_STANDARD ${CUDA_STANDARD}
        CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/descriptor/mtpr_evo")
    target_include_directories(mtpr_evo_bind_cuda PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(mtpr_evo_bind_cuda PRIVATE ${TORCH_LIBRARIES})
    install(TARGETS mtpr_evo_bind_cuda LIBRARY DESTINATION ai2pot/_lib)
endif()
