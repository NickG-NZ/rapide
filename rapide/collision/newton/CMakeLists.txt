# Newton collision routines compiled to native CUDA through Warp's ahead-of-time
# code generation. Python, Warp and Newton are needed at build time only; the
# mesh and shape libraries also link Warp's native runtime for mesh/BVH setup.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, warp; print(pathlib.Path(warp.__file__).parent / 'native')"
    OUTPUT_VARIABLE WARP_NATIVE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
find_library(WARP_NATIVE_LIBRARY NAMES warp warp.so
    PATHS "${WARP_NATIVE_DIR}/../bin" NO_DEFAULT_PATH REQUIRED)
add_library(rapide_warp_runtime UNKNOWN IMPORTED)
set_target_properties(rapide_warp_runtime PROPERTIES IMPORTED_LOCATION "${WARP_NATIVE_LIBRARY}")

# Each generated source is included once by its wrapper, not compiled on its own.
function(rapide_newton_generate name script)
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/${name}")
    add_custom_command(
        OUTPUT "${directory}/${name}.cu"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/${script}" "${directory}"
        DEPENDS "${script}"
        VERBATIM)
    set_source_files_properties("${directory}/${name}.cu" PROPERTIES HEADER_FILE_ONLY TRUE)
endfunction()
rapide_newton_generate(newton_generated generate.py)
rapide_newton_generate(newton_complex_generated generate_complex.py)
rapide_newton_generate(newton_shapes_generated generate_shapes.py)

add_library(rapide_newton_contacts STATIC bridge.cu
    "${CMAKE_CURRENT_BINARY_DIR}/newton_generated/newton_generated.cu")
target_include_directories(rapide_newton_contacts PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/newton_generated")
target_include_directories(rapide_newton_contacts SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_link_libraries(rapide_newton_contacts PUBLIC rapide CUDA::cudart)
set_target_properties(rapide_newton_contacts PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)

add_library(rapide_newton_complex STATIC complex.cu pack.cu shapes.cpp shapes.cu shapes_pack.cu
    "${CMAKE_CURRENT_BINARY_DIR}/newton_complex_generated/newton_complex_generated.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/newton_shapes_generated/newton_shapes_generated.cu")
target_include_directories(rapide_newton_complex PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/newton_complex_generated"
    "${CMAKE_CURRENT_BINARY_DIR}/newton_shapes_generated")
target_include_directories(rapide_newton_complex SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_link_libraries(rapide_newton_complex PUBLIC CUDA::cudart rapide PRIVATE rapide_warp_runtime)
target_compile_options(rapide_newton_complex PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=177,550>)
set_target_properties(rapide_newton_complex PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
