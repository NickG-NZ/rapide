# Newton collision routines compiled to native CUDA through Warp's ahead-of-time
# code generation. Only mesh/BVH construction needs Warp's native runtime.
if(RAPIDE_WITH_PYTHON)
    # Use the wheel build environment containing Newton and Warp.
    find_package(Python REQUIRED COMPONENTS Interpreter)
    set(NEWTON_PYTHON "${Python_EXECUTABLE}")
else()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(NEWTON_PYTHON "${Python3_EXECUTABLE}")
endif()
execute_process(
    COMMAND "${NEWTON_PYTHON}" -c "import pathlib, warp; print(pathlib.Path(warp.__file__).parent / 'native')"
    OUTPUT_VARIABLE WARP_NATIVE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

# Each generated source is included once by its wrapper, not compiled on its own.
function(rapide_newton_generate name script)
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/${name}")
    add_custom_command(
        OUTPUT "${directory}/${name}.cu"
        COMMAND "${NEWTON_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/${script}" "${directory}"
        DEPENDS "${script}"
        VERBATIM)
    set_source_files_properties("${directory}/${name}.cu" PROPERTIES HEADER_FILE_ONLY TRUE)
endfunction()
rapide_newton_generate(newton_shapes_generated generate_shapes.py)
add_library(rapide_newton_shapes STATIC shapes.cpp shapes.cu shapes_pack.cu
    "${CMAKE_CURRENT_BINARY_DIR}/newton_shapes_generated/newton_shapes_generated.cu")
target_include_directories(rapide_newton_shapes PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/newton_shapes_generated")
target_include_directories(rapide_newton_shapes SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_link_libraries(rapide_newton_shapes PUBLIC rapide CUDA::cudart)
target_compile_options(rapide_newton_shapes PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=177,550>)
set_target_properties(rapide_newton_shapes PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
                      POSITION_INDEPENDENT_CODE ON)

if(NOT RAPIDE_WITH_NEWTON_CONTACTS)
    return()
endif()

find_library(WARP_NATIVE_LIBRARY NAMES warp warp.so
    PATHS "${WARP_NATIVE_DIR}/../bin" NO_DEFAULT_PATH REQUIRED)
add_library(rapide_warp_runtime UNKNOWN IMPORTED)
set_target_properties(rapide_warp_runtime PROPERTIES IMPORTED_LOCATION "${WARP_NATIVE_LIBRARY}")

rapide_newton_generate(newton_generated generate.py)
rapide_newton_generate(newton_complex_generated generate_complex.py)

add_library(rapide_newton_contacts STATIC bridge.cu
    "${CMAKE_CURRENT_BINARY_DIR}/newton_generated/newton_generated.cu")
target_include_directories(rapide_newton_contacts PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/newton_generated")
target_include_directories(rapide_newton_contacts SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_link_libraries(rapide_newton_contacts PUBLIC rapide CUDA::cudart)
set_target_properties(rapide_newton_contacts PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)

add_library(rapide_newton_complex STATIC complex.cu pack.cu
    "${CMAKE_CURRENT_BINARY_DIR}/newton_complex_generated/newton_complex_generated.cu")
target_include_directories(rapide_newton_complex PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/newton_complex_generated")
target_include_directories(rapide_newton_complex SYSTEM PRIVATE "${WARP_NATIVE_DIR}")
target_link_libraries(rapide_newton_complex PUBLIC rapide_newton_shapes PRIVATE rapide_warp_runtime)
target_compile_options(rapide_newton_complex PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=177,550>)
set_target_properties(rapide_newton_complex PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
