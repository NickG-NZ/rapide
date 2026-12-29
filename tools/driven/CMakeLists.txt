cmake_minimum_required(VERSION 3.23)
project(driven LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(CUDAToolkit REQUIRED)

# Each executable sees only its own version of the solver headers.
foreach(engine maximal aba)
    set(root "${CMAKE_CURRENT_SOURCE_DIR}/../${engine}")
    if(NOT EXISTS "${root}/rapide/gpu/batch.cpp")
        continue()
    endif()
    add_library(${engine} STATIC
        ${root}/rapide/gpu/batch.cpp
        ${root}/rapide/gpu/contact_kernels.cu
        ${root}/rapide/gpu/kernels.cu
        ${root}/rapide/gpu/contact_kernels6.cu
        ${root}/rapide/gpu/kernels6.cu)
    if(engine STREQUAL "aba")
        target_sources(aba PRIVATE ${root}/rapide/gpu/articulated.cu
                                   ${root}/rapide/gpu/control.cu
                                   ${root}/rapide/gpu/matrix_free_kernels.cu
                                   ${root}/rapide/gpu/matrix_free_contact_kernels.cu)
    endif()
    target_include_directories(${engine} PUBLIC ${root})
    target_link_libraries(${engine} PUBLIC Eigen3::Eigen CUDA::cudart CUDA::cusolver)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/run.cpp")
        add_executable(run_${engine} run.cpp ../examples/foot_collision.cu)
        target_include_directories(run_${engine} PRIVATE ..)
        target_compile_definitions(run_${engine} PRIVATE ENGINE_${engine})
        target_link_libraries(run_${engine} PRIVATE ${engine})
    endif()
endforeach()
