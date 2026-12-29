find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_rapide_cuda NO_EXTRAS bindings.cpp)
target_link_libraries(_rapide_cuda PRIVATE rapide_cuda rapide_newton_shapes)
configure_file(rapide_cuda.py rapide_cuda.py COPYONLY)
install(TARGETS _rapide_cuda LIBRARY DESTINATION .)
install(FILES rapide_cuda.py DESTINATION .)
install(FILES ../rapide/collision/newton/NOTICE ../rapide/collision/newton/LICENSE-THIRD-PARTY.txt
        DESTINATION rapide_assets/newton)
foreach(asset anymal_c.txt anymal_c.feet anybotics_anymal_c.LICENSE)
    configure_file(../examples/models/robots/${asset} rapide_assets/${asset} COPYONLY)
    install(FILES ../examples/models/robots/${asset} DESTINATION rapide_assets)
endforeach()
