add_executable(walk_aba walk.cpp ../examples/foot_collision.cu)
target_include_directories(walk_aba PRIVATE ..)
target_link_libraries(walk_aba PRIVATE aba)

# Build the exact same policy/observation code for both Newton solvers.
add_library(walk_policy SHARED walk.cpp)
target_compile_definitions(walk_policy PRIVATE NEWTON_ADAPTER)
target_include_directories(walk_policy PRIVATE .. ../aba)
target_link_libraries(walk_policy PRIVATE Eigen3::Eigen)
