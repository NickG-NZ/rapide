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
