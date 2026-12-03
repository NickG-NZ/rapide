find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, warp; print(pathlib.Path(warp.__file__).parent / 'native')"
    OUTPUT_VARIABLE WARP_NATIVE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
set(NEWTON_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(
    OUTPUT "${NEWTON_GENERATED}/newton_generated.cu"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" "${NEWTON_GENERATED}"
    DEPENDS generate.py
    VERBATIM)
add_library(rapide_newton_contacts STATIC bridge.cu "${NEWTON_GENERATED}/newton_generated.cu")
# Generated source is included once by bridge.cu, not compiled independently.
set_source_files_properties("${NEWTON_GENERATED}/newton_generated.cu" PROPERTIES HEADER_FILE_ONLY TRUE)
target_include_directories(rapide_newton_contacts PRIVATE "${NEWTON_GENERATED}")
target_include_directories(rapide_newton_contacts SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_include_directories(rapide_newton_contacts PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rapide_newton_contacts PUBLIC CUDA::cudart)
set_target_properties(rapide_newton_contacts PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
add_executable(test_newton_contacts test.cpp)
target_link_libraries(test_newton_contacts PRIVATE rapide_newton_contacts)

set(NEWTON_COMPLEX_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/complex_generated")
add_custom_command(
    OUTPUT "${NEWTON_COMPLEX_GENERATED}/newton_complex_generated.cu"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_complex.py" "${NEWTON_COMPLEX_GENERATED}"
    DEPENDS generate_complex.py
    VERBATIM)
find_library(WARP_NATIVE_LIBRARY NAMES warp warp.so
    PATHS "${WARP_NATIVE_DIR}/../bin" NO_DEFAULT_PATH REQUIRED)
add_library(rapide_warp_runtime UNKNOWN IMPORTED)
set_target_properties(rapide_warp_runtime PROPERTIES IMPORTED_LOCATION "${WARP_NATIVE_LIBRARY}")
add_library(rapide_newton_complex STATIC complex.cu pack.cu "${NEWTON_COMPLEX_GENERATED}/newton_complex_generated.cu")
set_source_files_properties("${NEWTON_COMPLEX_GENERATED}/newton_complex_generated.cu" PROPERTIES HEADER_FILE_ONLY TRUE)
target_include_directories(rapide_newton_complex PRIVATE "${NEWTON_COMPLEX_GENERATED}")
target_include_directories(rapide_newton_complex SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_include_directories(rapide_newton_complex PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rapide_newton_complex PUBLIC CUDA::cudart rapide PRIVATE rapide_warp_runtime)
target_compile_options(rapide_newton_complex PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=177,550>)
set_target_properties(rapide_newton_complex PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_executable(test_newton_complex test_complex.cpp)
target_link_libraries(test_newton_complex PRIVATE rapide_newton_complex rapide_cuda)
add_executable(test_newton_admm test_admm.cpp)
target_link_libraries(test_newton_admm PRIVATE rapide_newton_complex rapide_cuda)

add_executable(gpu_contact_benchmark benchmark.cpp)
target_link_libraries(gpu_contact_benchmark PRIVATE rapide_newton_complex rapide_cuda)
