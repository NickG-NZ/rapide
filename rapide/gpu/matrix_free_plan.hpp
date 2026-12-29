#pragma once
#include "rapide/gpu/matrix_free.hpp"
#include "rapide/gpu/packing.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace rapide::gpu::detail {

struct MatrixFreePlan {
  int body_count = 0;
  int joint_count = 0;
  int row_count = 0;
  int block_entries = 0;
  int color_count = 0;
  bool revolute_only = true;
  std::vector<MatrixFreeJointDesc> joints;
  // CSR mapping each body to its incident physical joints (explicit side ID).
  std::vector<int> body_offsets;
  std::vector<MatrixFreeEndpoint> body_endpoints;
  // CSR mapping each color to independent joints (disjoint dynamic bodies).
  std::vector<int> color_offsets;
  std::vector<int> color_joints;
};

inline MatrixFreePlan plan_matrix_free(const Model &model,
                                       const std::vector<BodyProperties> &bodies,
                                       const std::vector<JointRow> &rows) {
  MatrixFreePlan plan;
  plan.body_count = static_cast<int>(model.bodies.size());
  plan.joint_count = static_cast<int>(model.joints.size());
  plan.row_count = static_cast<int>(rows.size());
  plan.revolute_only = !model.joints.empty();
  plan.joints.reserve(model.joints.size());

  int first_row = 0;
  int block_offset = 0;
  for (std::size_t j = 0; j < model.joints.size(); ++j) {
    const auto &joint = model.joints[j];
    const maximal::JointConstraints layout(joint.type);
    const int n = layout.rows();
    plan.revolute_only &= (joint.type == JointType::Revolute);
    MatrixFreeJointDesc desc;
    desc.a = joint.a;
    desc.b = joint.b;
    desc.first_row = first_row;
    desc.row_count = n;
    desc.block_offset = block_offset;
    desc.angular = layout.angular_rows > 0;
    plan.joints.push_back(desc);
    first_row += n;
    block_offset += n * n;
  }
  plan.block_entries = block_offset;

  // Build body-to-joint CSR incidence list in O(B + J).
  std::vector<int> degrees(plan.body_count, 0);
  for (const auto &desc : plan.joints) {
    ++degrees[desc.a];
    ++degrees[desc.b];
  }
  plan.body_offsets.resize(static_cast<std::size_t>(plan.body_count) + 1, 0);
  for (int b = 0; b < plan.body_count; ++b) {
    plan.body_offsets[b + 1] = plan.body_offsets[b] + degrees[b];
  }
  plan.body_endpoints.resize(
      static_cast<std::size_t>(plan.body_offsets.back()));
  std::vector<int> cursor = plan.body_offsets;
  for (int j = 0; j < plan.joint_count; ++j) {
    const auto &desc = plan.joints[j];
    plan.body_endpoints[cursor[desc.a]++] = {j, 0};
    plan.body_endpoints[cursor[desc.b]++] = {j, 1};
  }

  // Greedy graph coloring on the joint conflict graph (two joints conflict iff
  // they share a dynamic body).
  std::vector<int> colors(plan.joint_count, -1);
  std::vector<int> used_stamp;
  int max_color = -1;
  for (int j = 0; j < plan.joint_count; ++j) {
    const auto &desc = plan.joints[j];
    const int endpoints[2] = {desc.a, desc.b};
    for (int side = 0; side < 2; ++side) {
      const int body = endpoints[side];
      if (bodies[body].inverse_mass <= 0) {
        continue;
      }
      for (int k = plan.body_offsets[body]; k < plan.body_offsets[body + 1];
           ++k) {
        const int neighbor = plan.body_endpoints[k].index;
        const int c = colors[neighbor];
        if (c >= 0) {
          if (c >= static_cast<int>(used_stamp.size())) {
            used_stamp.resize(static_cast<std::size_t>(c) + 1, -1);
          }
          used_stamp[c] = j;
        }
      }
    }
    int chosen = 0;
    while (chosen < static_cast<int>(used_stamp.size()) &&
           used_stamp[chosen] == j) {
      ++chosen;
    }
    colors[j] = chosen;
    plan.joints[j].color = chosen;
    max_color = std::max(max_color, chosen);
  }
  plan.color_count = max_color + 1;
  std::vector<int> color_counts(plan.color_count, 0);
  for (int c : colors) {
    ++color_counts[c];
  }
  plan.color_offsets.resize(static_cast<std::size_t>(plan.color_count) + 1, 0);
  for (int c = 0; c < plan.color_count; ++c) {
    plan.color_offsets[c + 1] = plan.color_offsets[c] + color_counts[c];
  }
  plan.color_joints.resize(plan.joint_count);
  std::vector<int> color_cursor = plan.color_offsets;
  for (int j = 0; j < plan.joint_count; ++j) {
    plan.color_joints[color_cursor[colors[j]]++] = j;
  }
  return plan;
}

// Host-side frozen bilateral system for CPU validation and preconditioner
// experiments before CUDA execution.
struct HostMatrixFreeSystem {
  MatrixFreePlan plan;
  std::vector<BodyProperties> bodies;
  std::vector<JointRow> rows;
  std::vector<Vector> jac_ang_a, jac_ang_b, jac_lin_b;
  std::vector<double> rhs, diag_inv, inv_blocks;

  static HostMatrixFreeSystem assemble(const Model &model, const State &state,
                                       const Forces &forces, const Vec3 &gravity,
                                       double dt, double baumgarte_factor,
                                       std::vector<PackedBodyState> &predicted) {
    HostMatrixFreeSystem sys;
    sys.bodies = pack_model(model);
    sys.rows = pack_joints(model, /*enforce_limit=*/false);
    sys.plan = plan_matrix_free(model, sys.bodies, sys.rows);
    const int B = sys.plan.body_count;
    const int R = sys.plan.row_count;
    predicted.resize(B);
    const Vector g = pack_vector(gravity);
    for (int b = 0; b < B; ++b) {
      const Wrench w{pack_vector(forces[b].force),
                     pack_vector(forces[b].torque)};
      predicted[b] =
          predict(sys.bodies[b], pack_body(state.bodies[b]), w, g, dt);
    }
    sys.jac_ang_a.resize(R);
    sys.jac_ang_b.resize(R);
    sys.jac_lin_b.resize(R);
    sys.rhs.resize(R);
    sys.diag_inv.resize(R);
    sys.inv_blocks.resize(sys.plan.block_entries);
    const double bias = baumgarte_factor / dt;
    for (int j = 0; j < sys.plan.joint_count; ++j) {
      const auto &desc = sys.plan.joints[j];
      const auto &first_row_desc = sys.rows[desc.first_row];
      const auto &pa = predicted[desc.a];
      const auto &pb = predicted[desc.b];
      const auto geom = joint_geometry(first_row_desc, pa, pb, desc.angular);
      for (int k = 0; k < desc.row_count; ++k) {
        const int r = desc.first_row + k;
        const auto rv = assemble_row(sys.rows[r], geom);
        sys.jac_ang_a[r] = rv.angular_a;
        sys.jac_ang_b[r] = rv.angular_b;
        sys.jac_lin_b[r] = rv.linear_b;
        sys.rhs[r] = -dot(rv.angular_a, pa.omega) -
                     dot(rv.linear_a, pa.velocity) -
                     dot(rv.angular_b, pb.omega) -
                     dot(rv.linear_b, pb.velocity) - bias * rv.residual;
        const double diag = delassus(sys.rows[r], rv, sys.rows[r], rv,
                                     sys.bodies.data());
        sys.diag_inv[r] = (diag > 0.) ? 1. / diag : 0.;
      }
      if (sys.plan.revolute_only) {
        compute_joint_inv_block<true>(
            desc, sys.bodies.data(), sys.jac_ang_a.data(), sys.jac_ang_b.data(),
            nullptr, sys.inv_blocks.data() + desc.block_offset);
      } else {
        compute_joint_inv_block<false>(
            desc, sys.bodies.data(), sys.jac_ang_a.data(), sys.jac_ang_b.data(),
            sys.jac_lin_b.data(), sys.inv_blocks.data() + desc.block_offset);
      }
    }
    return sys;
  }

  void apply_W(const double *p, double *q, std::vector<Vector> &dv_ang,
               std::vector<Vector> &dv_lin) const {
    const int B = plan.body_count;
    const int R = plan.row_count;
    dv_ang.resize(B);
    dv_lin.resize(B);
    for (int b = 0; b < B; ++b) {
      if (plan.revolute_only) {
        mf_body_gather<true>(b, bodies[b], plan.joints.data(),
                             plan.body_offsets.data(),
                             plan.body_endpoints.data(), jac_ang_a.data(),
                             jac_ang_b.data(), nullptr, p, dv_ang[b],
                             dv_lin[b]);
      } else {
        mf_body_gather<false>(b, bodies[b], plan.joints.data(),
                              plan.body_offsets.data(),
                              plan.body_endpoints.data(), jac_ang_a.data(),
                              jac_ang_b.data(), jac_lin_b.data(), p, dv_ang[b],
                              dv_lin[b]);
      }
    }
    for (int r = 0; r < R; ++r) {
      if (plan.revolute_only) {
        q[r] = mf_row_project<true>(r, rows[r], jac_ang_a.data(),
                                    jac_ang_b.data(), nullptr, dv_ang.data(),
                                    dv_lin.data());
      } else {
        q[r] = mf_row_project<false>(r, rows[r], jac_ang_a.data(),
                                     jac_ang_b.data(), jac_lin_b.data(),
                                     dv_ang.data(), dv_lin.data());
      }
    }
  }

  void apply_preconditioner(MatrixFreePreconditioner mode, const double *r,
                            double *z, std::vector<Vector> &dv_ang,
                            std::vector<Vector> &dv_lin,
                            double ssor_omega = 1.0) const {
    const int R = plan.row_count;
    if (mode == MatrixFreePreconditioner::Diagonal) {
      for (int i = 0; i < R; ++i) {
        z[i] = diag_inv[i] * r[i];
      }
      return;
    }
    if (mode == MatrixFreePreconditioner::BlockJacobi) {
      for (int j = 0; j < plan.joint_count; ++j) {
        const auto &desc = plan.joints[j];
        const int n = desc.row_count;
        const int first = desc.first_row;
        const double *inv = inv_blocks.data() + desc.block_offset;
        for (int i = 0; i < n; ++i) {
          double sum = 0.;
          for (int k = 0; k < n; ++k) {
            sum += inv[i * n + k] * r[first + k];
          }
          z[first + i] = sum;
        }
      }
      return;
    }
    std::fill(z, z + R, 0.);
    dv_ang.assign(plan.body_count, Vector{});
    dv_lin.assign(plan.body_count, Vector{});
    auto sweep_color = [&](int c) {
      for (int idx = plan.color_offsets[c]; idx < plan.color_offsets[c + 1];
           ++idx) {
        const auto &desc = plan.joints[plan.color_joints[idx]];
        if (plan.revolute_only) {
          mf_ssor_update_joint<true>(desc, bodies.data(), jac_ang_a.data(),
                                     jac_ang_b.data(), nullptr,
                                     inv_blocks.data(), r, ssor_omega, z,
                                     dv_ang.data(), dv_lin.data());
        } else {
          mf_ssor_update_joint<false>(desc, bodies.data(), jac_ang_a.data(),
                                      jac_ang_b.data(), jac_lin_b.data(),
                                      inv_blocks.data(), r, ssor_omega, z,
                                      dv_ang.data(), dv_lin.data());
        }
      }
    };
    for (int c = 0; c < plan.color_count; ++c) {
      sweep_color(c);
    }
    const int last_back =
        (ssor_omega == 1.0) ? plan.color_count - 2 : plan.color_count - 1;
    for (int c = last_back; c >= 0; --c) {
      sweep_color(c);
    }
  }

  struct SolveResult {
    bool converged = false;
    int iterations = 0;
    double residual = 0.;
    std::vector<double> impulses;
    std::vector<Vector> dv_ang, dv_lin;
  };

  SolveResult solve_pcg(MatrixFreePreconditioner mode, double tolerance,
                        int max_iterations, double ssor_omega = 1.0) const {
    const int R = plan.row_count;
    SolveResult out;
    out.impulses.assign(R, 0.);
    if (R == 0) {
      out.converged = true;
      return out;
    }
    std::vector<double> r = rhs;
    std::vector<double> z(R, 0.), p(R, 0.), q(R, 0.);
    std::vector<Vector> dv_ang(plan.body_count), dv_lin(plan.body_count);
    auto max_abs = [&](const std::vector<double> &v) {
      double m = 0.;
      for (double x : v) {
        if (!finite(x)) {
          return std::numeric_limits<double>::infinity();
        }
        m = std::max(m, std::abs(x));
      }
      return m;
    };
    auto check_exact = [&]() {
      apply_W(out.impulses.data(), q.data(), out.dv_ang, out.dv_lin);
      double err = 0.;
      for (int i = 0; i < R; ++i) {
        const double ri = rhs[i] - q[i];
        if (!finite(ri)) {
          return std::numeric_limits<double>::infinity();
        }
        err = std::max(err, std::abs(ri));
      }
      return err;
    };
    out.residual = max_abs(r);
    if (!finite(out.residual)) {
      return out;
    }
    if (out.residual <= tolerance) {
      out.dv_ang.assign(plan.body_count, Vector{});
      out.dv_lin.assign(plan.body_count, Vector{});
      out.converged = true;
      return out;
    }
    apply_preconditioner(mode, r.data(), z.data(), dv_ang, dv_lin, ssor_omega);
    p = z;
    double rho = 0.;
    for (int i = 0; i < R; ++i) {
      rho += r[i] * z[i];
    }
    if (!finite(rho) || rho <= 0.) {
      out.residual = check_exact();
      out.converged = out.residual <= tolerance;
      return out;
    }
    for (int iter = 1; iter <= max_iterations; ++iter) {
      apply_W(p.data(), q.data(), dv_ang, dv_lin);
      double gamma = 0.;
      for (int i = 0; i < R; ++i) {
        gamma += p[i] * q[i];
      }
      if (!finite(gamma) || gamma <= 0.) {
        out.iterations = iter - 1;
        out.residual = check_exact();
        out.converged = out.residual <= tolerance;
        return out;
      }
      const double alpha = rho / gamma;
      double r_inf = 0.;
      for (int i = 0; i < R; ++i) {
        out.impulses[i] += alpha * p[i];
        r[i] -= alpha * q[i];
        if (!finite(out.impulses[i]) || !finite(r[i])) {
          out.iterations = iter;
          out.residual = std::numeric_limits<double>::infinity();
          return out;
        }
        r_inf = std::max(r_inf, std::abs(r[i]));
      }
      out.iterations = iter;
      if (r_inf <= .5 * tolerance || iter == max_iterations) {
        out.residual = check_exact();
        if (out.residual <= tolerance) {
          out.converged = true;
          return out;
        }
        if (iter == max_iterations) {
          return out;
        }
        for (int i = 0; i < R; ++i) {
          r[i] = rhs[i] - q[i];
        }
        apply_preconditioner(mode, r.data(), z.data(), dv_ang, dv_lin,
                             ssor_omega);
        p = z;
        rho = 0.;
        for (int i = 0; i < R; ++i) {
          rho += r[i] * z[i];
        }
        if (!finite(rho) || rho <= 0.) {
          return out;
        }
        continue;
      }
      apply_preconditioner(mode, r.data(), z.data(), dv_ang, dv_lin,
                           ssor_omega);
      double next_rho = 0.;
      for (int i = 0; i < R; ++i) {
        next_rho += r[i] * z[i];
      }
      if (!finite(next_rho) || next_rho <= 0.) {
        out.residual = check_exact();
        out.converged = out.residual <= tolerance;
        return out;
      }
      const double beta = next_rho / rho;
      for (int i = 0; i < R; ++i) {
        p[i] = z[i] + beta * p[i];
      }
      rho = next_rho;
    }
    return out;
  }
};

} // namespace rapide::gpu::detail
