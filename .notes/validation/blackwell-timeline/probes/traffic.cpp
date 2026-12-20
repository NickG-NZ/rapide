#include "examples/models/robots.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/gpu/sparse_plan.hpp"
#include <iostream>
using namespace rapide;
using namespace rapide::gpu::detail;

// Logical FP64 access volume for selected large arrays. Excludes shared
// memory and repeated plan reads. Caches and memory transactions determine
// how these accesses translate to traffic on the external memory interface.
int main() {
  std::cout << "model,rows,slots,terms_per_pass,axes,group_worlds,jacobian_bytes,"
               "matrix_bytes,write_read_bytes,residual_bytes,working_set_bytes\n";
  for (const auto &c : examples::robot_cases) {
    auto model = examples::robot_model(c.name);
    const auto joints = pack_joints(model);
    const auto bodies = pack_model(model);
    const int rows = int(joints.size());
    bool hinges = true;
    for (const auto &joint : model.joints)
      hinges &= joint.type == JointType::Revolute;
    std::vector<int> pairs;
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j <= i; ++j) {
        auto linked = [&](int id) {
          return bodies[id].inverse_mass > 0 &&
                 (id == joints[j].a || id == joints[j].b);
        };
        if (i == j || linked(joints[i].a) || linked(joints[i].b))
          pairs.push_back(i + j * rows);
      }
    }
    const auto plan = plan_sparse(rows, pairs);
    int terms = 0;
    for (const auto &r : plan.residual_rows)
      terms += (r.end - r.first) / residual_stride;
    int components = hinges ? 6 : 9;
    const auto jac = rows * components * sizeof(double);
    const auto matrix = plan.pairs.size() * sizeof(double);
    const auto size = jac + matrix + 3 * rows * sizeof(double);
    std::cout << c.name << ',' << rows << ',' << plan.pairs.size() << ','
              << terms << ',' << components << ",2048," << jac << ','
              << matrix << ',' << 2 * (jac + matrix) << ','
              << 2 * terms * sizeof(double) << ',' << 2048 * size << '\n';
  }
}
