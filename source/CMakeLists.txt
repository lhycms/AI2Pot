# 1. Basic
cmake_minimum_required(VERSION 3.28 FATAL_ERROR)
project(ai2pot)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "CUDA architectures")
set(CUDA_STANDARD 17)
if (USE_CUDA)
    set(TORCH_CUDA_ARCH_LIST "8.0;8.6;8.9;9.0")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=0) # make googletest and torch2.x compitable.
set(CMAKE_GTEST_DISCOVERY_TIMEOUT 600)

# set LD_LIBRARY_PATH
if (APPLE)
    set(CMAKE_BUILD_RPATH "@loader_path")
    set(CMAKE_INSTALL_RPATH "@loader_path")
else()
    set(CMAKE_BUILD_RPATH "$ORIGIN")    # For developers
    set(CMAKE_INSTALL_RPATH
        "$ORIGIN"
        "$ORIGIN/../../torch/lib"
        "$ORIGIN/../../../.."
    )
endif()

# Debug
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer -g")
#set(CMAKE_LINKER_FLAGS "${CMAKE_LINKER_FLAGS} -fsanitize=address")
#LD_PRELOAD=/data/app/gcc/11.3.0/lib64/libasan.so python3 /data/home/liuhanyu/mycode/AI2Pot/test/test1.py
#set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g")


# 2. Include FetchContent
## 2.1. Way 1: Build gtest
#include(FetchContent)
#FetchContent_Declare(
#        googletest
#        GIT_REPOSITORY https://github.com/google/googletest.git
#        GIT_TAG v1.14.0
#)
#FetchContent_MakeAvailable(googletest)
#include(GoogleTest)

## 2.1. Way 2: Build gtest
if(BUILD_TEST)
    enable_testing()
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/ext/googletest-main")
    include(GoogleTest)
endif()


## 2.2. pybind11
find_package(
    Python
    COMPONENTS Interpreter Development
    REQUIRED)
set(PYBIND11_FINDPYTHON ON)

execute_process(COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.__path__[0])" OUTPUT_VARIABLE PYBIND11_PATH)
string(REPLACE "\n" "/share/cmake" PYBIND11_CMAKE_PREFIX_PATH "${PYBIND11_PATH}")
list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_PREFIX_PATH})
find_package(pybind11 CONFIG REQUIRED)

## 2.3. numpy
execute_process(COMMAND ${Python_EXECUTABLE} -c "import numpy as np;print(np.__path__[0])" OUTPUT_VARIABLE NUMPY_ROOT_PATH)
string(REPLACE "\n" "/_core/include" NUMPY_INCLUDE_PATH ${NUMPY_ROOT_PATH})

## 2.4. torch
execute_process(COMMAND ${Python_EXECUTABLE} -c "import torch;print(torch.__path__[0])" OUTPUT_VARIABLE TORCH_PATH)
string(REPLACE "\n" "/share/cmake" TORCH_CMAKE_PREFIX_PATH ${TORCH_PATH})
list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX_PATH})
find_package(Torch CONFIG REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(TORCH_LIBRARIES_CPU "$<TARGET_FILE:torch_cpu>" "$<TARGET_FILE:c10>")


## 2.5. FindOpenMP
find_package(OpenMP)
#if (OpenMP_CXX_FOUND)
#    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
#    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
#    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
#endif()

## 2.6. CUDA
if (USE_CUDA)
    set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})

    enable_language(CXX CUDA)
    find_package(CUDAToolkit REQUIRED)

    message(STATUS "CUDA found: ${CUDAToolkit_VERSION}")
    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
    set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
endif()

# 3. dirs
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
file(MAKE_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
file(MAKE_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/obj)
file(MAKE_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})


# 4. add_subdirectory
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/core)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/nblist)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/fitutils)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/correction)
#add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/deepmd)
#add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/mtp)
# Share the MTP default without changing the separate NNMTP default.
block()
    if (NOT DEFINED MAX_MTP_LEVEL)
        set(MAX_MTP_LEVEL 20)
    endif()
    message(STATUS "MTP MAX_MTP_LEVEL is set to ${MAX_MTP_LEVEL}")
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/mtpr)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/mtpr_rt)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/mtpr_tt)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/mtpr_evo)
endblock()
block()
    if (NOT DEFINED MAX_MTP_LEVEL)
        set(MAX_MTP_LEVEL 16)
    endif()
    message(STATUS "NNMTP MAX_MTP_LEVEL is set to ${MAX_MTP_LEVEL}")
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/nnmtp)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/nnmtp_rt)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/nnmtp_tt)
endblock()
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/nep)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/nep_rt)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/nep_tt)
#add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/descriptor/ace)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/gst)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/api)


# 7. Copy
install(DIRECTORY "${CMAKE_SOURCE_DIR}/descriptor/mtpr/MTP_templates"
        DESTINATION ai2pot/_data/)

install(
    TARGETS
        # nblist
        nblist
        
        # gst
        gst
    
    LIBRARY DESTINATION ai2pot/_lib
)

if (TORCH_OP)
    if (USE_CUDA AND CUDAToolkit_FOUND)
        install(
            TARGETS
                # fitutils
                target_statistics_op_cpu
                target_statistics_op_cuda
                descriptor_statistics_op_cpu
                descriptor_statistics_op_cuda
                fitutils_bind_cpu
                fitutils_bind_cuda
                #
                descriptor_statistics_torch_launcher
                efv_rmse_torch_launcher

                #correction
                #
                zbl_torch_launcher

                # deepmd
                #se4pw_op
                #envMatrixOp
                #envMatrixOp_bind

                # mtpr
                mtpParam
                schmidt_orth_op_cpu
                schmidt_orth_op_cuda
                linear_mtp_gram_and_cross_op_cpu
                linear_mtp_gram_and_cross_op_cuda
                mtpParamOp
                linearMtpOp_cpu
                linearMtpOp_cuda
                mtpr_bind_cpu
                mtpr_bind_cuda
                #
                linear_mtp_torch_launcher
                schmidt_orth_torch_launcher
                linear_mtp_loss_torch_launcher
                linear_mtp_gram_and_cross_torch_launcher

                # nnmtp
                mtpParam_nnMtp
                mtpParamOp_nnMtp
                nnMtpOp_cpu
                nnMtpOp_cuda
                nnmtp_bind_cpu
                nnmtp_bind_cuda
                #
                nnmtp_torch_launcher
                nnmtp_loss_torch_launcher

                # nep
                nepOp_cpu
                nepOp_cuda
                nep_bind_cpu
                nep_bind_cuda
                #
                nep_torch_launcher
                nep_loss_torch_launcher

                #
                node_calculator
                clmp_calculator
                #
            LIBRARY DESTINATION ai2pot/_lib
        )
    else()
        install(
            TARGETS
                # fitutils
                target_statistics_op_cpu
                descriptor_statistics_op_cpu
                fitutils_bind_cpu
                #

                #correction
                #
                
                # deepmd
                #se4pw_op
                #envMatrixOp
                #envMatrixOp_bind

                # mtpr
                mtpParam
                schmidt_orth_op_cpu
                linear_mtp_gram_and_cross_op_cpu
                mtpParamOp
                linearMtpOp_cpu
                mtpr_bind_cpu
                #

                # nnmtp
                mtpParam_nnMtp
                mtpParamOp_nnMtp
                nnMtpOp_cpu
                nnmtp_bind_cpu
                #

                # nep
                nepOp_cpu
                nep_bind_cpu
                #

                #
                node_calculator
                clmp_calculator
                #
            LIBRARY DESTINATION ai2pot/_lib
        )
    endif()
endif()
