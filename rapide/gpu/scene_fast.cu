#include "rapide/gpu/scene_fast.hpp"
#include <algorithm>
#include <type_traits>
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
namespace {
using Vec = BasicVector<float>;
constexpr unsigned all_lanes = 0xffffffffu;
constexpr int warp = 32;
// FP32 rounding of a unit-diagonal joint matrix is a few times 1e-7. The
// shift keeps its factor positive and refinement removes its effect.
constexpr float shift = 3e-7f;
// Joints in a closed loop can repeat each other. Drop the repeated rows.
constexpr float redundant = 1e-5f;
extern __shared__ double pool[];

struct Owner {
  int type = -1, copy = 0, body = 0, robot = -1;
};

__device__ Owner owner(const FastScene &scene, int id) {
  for (int t = 0; id > 0 && t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    const int i = id - r.first_body;
    if (i >= 0 && i < r.copies * r.moving) {
      return {t, i / r.moving, 1 + i % r.moving, r.first_robot + i / r.moving};
    }
  }
  return {};
}

__device__ int type_of(const FastScene &scene, int robot) {
  int t = 0;
  while (robot >= scene.robot[t].first_robot + scene.robot[t].copies) {
    ++t;
  }
  return t;
}

__device__ PackedBodyState body_state(const FastRobot &r, const double *data,
                                      std::size_t entries, int body, std::size_t entry) {
  return load_state(data, entries * (r.moving + 1), body * entries + entry);
}

// Normal from A to B and the tangents that every contact solver here uses.
struct Frame {
  Vector n, s, t;
  __device__ explicit Frame(Vector normal) {
    n = normal * (1 / sqrt(normal.squared_norm()));
    s = (fabs(n.z) < .9 ? Vector{0, 0, 1} : Vector{0, 1, 0}).cross(n);
    s = s * (1 / sqrt(s.squared_norm()));
    t = n.cross(s);
  }
  __device__ Vector to_world(const double *p) const { return n * p[0] + s * p[1] + t * p[2]; }
};

__device__ double gap_rate(const DeviceContact &c, double dt, const ContactSolverOptions &o) {
  return (o.contact_baumgarte * fmin(c.gap + o.position_slop, 0.) +
          fmax(c.gap - o.position_slop, 0.)) / dt;
}

__device__ bool valid(const DeviceContact &c) {
  return finite(c.point) && finite(c.normal) && finite(c.gap) && finite(c.friction) &&
         c.friction >= 0 && c.normal.squared_norm() > 0;
}

// List the contacts and touched bodies of each robot.
__global__ void sort(FastScene scene) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= scene.worlds) {
    return;
  }
  for (int t = 0; t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    for (int k = 0; k < r.copies; ++k) {
      const auto i = std::size_t(k) * scene.worlds + w;
      r.side_count[i] = r.touched_count[i] = 0;
      r.changed[i] = 1;
      r.error[i] = 0;
    }
  }
  const int n = scene.input.counts[w];
  bool bad = scene.input.status[w] || n < 0 || n > scene.input.capacity, full = false;
  const auto base = std::size_t(w) * scene.capacity;
  const bool warm = scene.warm && !bad && scene.counts[w] == n;
  for (int i = 0; !bad && i < n; ++i) {
    const auto &c = scene.input.contacts[std::size_t(w) * scene.input.capacity + i];
    const Owner ends[] = {owner(scene, c.a), owner(scene, c.b)};
    bad = !valid(c) || (ends[0].type < 0 && c.a) || (ends[1].type < 0 && c.b) ||
          (ends[0].type < 0 && ends[1].type < 0) || c.a == c.b;
    auto &key = scene.keys[base + i];
    if (!warm || key.a != c.a || key.b != c.b) {
      for (int j = 0; j < 3; ++j) {
        scene.impulse[3 * (base + i) + j] = 0;
      }
    }
    key = {c.a, c.b};
    for (int e = 0; !bad && e < 2; ++e) {
      const auto &o = ends[e];
      auto &side = scene.sides[2 * (base + i) + e];
      side = {short(o.robot), -1};
      if (o.type < 0) {
        continue;
      }
      const auto &r = scene.robot[o.type];
      const auto entry = std::size_t(o.copy) * scene.worlds + w;
      int *bodies = r.touched + entry * r.touch, slot = 0;
      while (slot < r.touched_count[entry] && bodies[slot] != o.body) {
        ++slot;
      }
      if (slot == r.touch || r.side_count[entry] == r.capacity) {
        full = true;
        continue;
      }
      if (slot == r.touched_count[entry]) {
        bodies[r.touched_count[entry]++] = o.body;
      }
      side.slot = short(slot);
      r.sides[entry * r.capacity + r.side_count[entry]++] = 2 * i + e;
    }
  }
  scene.counts[w] = bad ? 0 : n;
  scene.sweeps[w] = 0;
  if (!bad) {
    const auto raise = [](int *most, int v) {
      if (v > *most) {
        atomicMax(most, v);
      }
    };
    auto &size = scene.status->size;
    for (int t = 0; t < scene.types; ++t) {
      const auto &r = scene.robot[t];
      int most = 0;
      for (int k = 0; k < r.copies; ++k) {
        most = max(most, r.touched_count[std::size_t(k) * scene.worlds + w]);
      }
      raise(size.touched + t, most);
    }
    // The solver splits groups of more than one warp.
    int pairs = n / warp;
    for (int i = 0; i < n; ++i) {
      int j = i - 1;
      while (j >= 0 && (scene.keys[base + j].a != scene.keys[base + i].a ||
                        scene.keys[base + j].b != scene.keys[base + i].b)) {
        --j;
      }
      pairs += j < 0;
    }
    raise(&size.contacts, n);
    raise(&size.pairs, pairs);
  }
  if (bad) {
    atomicMax(&scene.status->invalid, w + 1);
  }
  // A world that just failed here would most likely fail again.
  const int wait = scene.exact[w];
  scene.exact[w] = full ? max(wait, 1) : wait;
  if (!bad && scene.exact[w]) {
    atomicAdd(&scene.status->exact, 1);
  }
  scene.pending[w] = !bad && !scene.exact[w];
}

// Linearize the joints at the current poses.
__global__ void assemble(FastScene scene, int type, ContactSolverOptions options) {
  const auto &r = scene.robot[type];
  const auto &plan = r.plan;
  const std::size_t i = blockIdx.x, entries = std::size_t(r.copies) * scene.worlds;
  if (!scene.pending[i % scene.worlds] || !r.changed[i]) {
    return;
  }
  const int lane = threadIdx.x;
  double *free = r.free + i * 6 * (r.moving + 1);
  for (int b = lane; b <= r.moving; b += blockDim.x) {
    const auto s = predict(r.bodies[b], body_state(r, r.state, entries, b, i),
                           load_force(r.forces, entries * (r.moving + 1), b * entries + i),
                           scene.gravity, scene.dt);
    const double v[6]{s.velocity.x, s.velocity.y, s.velocity.z, s.omega.x, s.omega.y, s.omega.z};
    for (int k = 0; k < 6; ++k) {
      free[6 * b + k] = b ? v[k] : 0.;
    }
  }
  const auto first = i * plan.row_count;
  for (int j = lane; j < plan.joint_count; j += blockDim.x) {
    const auto &block = plan.joints[j];
    const auto &id = plan.rows[block.first];
    const auto a = body_state(r, r.state, entries, id.a, i);
    const auto b = body_state(r, r.state, entries, id.b, i);
    const auto g = joint_geometry(id, a, b, true);
    for (int k = block.first; k < block.first + block.width; ++k) {
      const auto &row = plan.rows[k];
      const auto v = assemble_row(row, g);
      double *out = r.jacobian + 9 * (first + k);
      const Vector parts[]{v.angular_a, v.angular_b, v.linear_b};
      for (int p = 0; p < 3; ++p) {
        out[3 * p] = parts[p].x;
        out[3 * p + 1] = parts[p].y;
        out[3 * p + 2] = parts[p].z;
      }
      double soft = 0, bias = -options.joint_baumgarte * v.residual / scene.dt;
      if (const int entry = plan.gain_of_row[k]; entry >= 0) {
        // See DriveInput. Armature resists the change of the joint rate.
        const auto &d = plan.gains[entry];
        const double rate = dot(v.angular_a, a.omega) + dot(v.angular_b, b.omega) +
                            dot(v.linear_a, a.velocity) + dot(v.linear_b, b.velocity);
        const int held = r.clamp ? r.clamp[i * plan.row_count + k] : 0;
        if (held) {
          const double stiff = fmax(d.armature, DriveInput::held_inertia);
          soft = 1 / stiff;
          bias = rate + held * scene.dt * d.limit / stiff;
        } else {
          const std::size_t drive = d.drive;
          const double error = d.error(v.residual, r.targets[drive * entries + i]);
          soft = 1 / (scene.dt * (scene.dt * d.stiffness + d.damping) + d.armature);
          bias = (d.armature * rate - scene.dt * d.stiffness * error) * soft;
        }
      }
      const double diagonal = delassus(row, v, row, v, r.bodies) + soft;
      r.softness[first + k] = soft;
      r.bias[first + k] = bias;
      r.scale[first + k] = diagonal > 0 ? float(1 / sqrt(diagonal)) : 1.f;
      if (!finite(diagonal) || !finite(bias)) {
        r.error[i] = HUGE_VAL;
      }
    }
  }
}

struct FloatRow {
  Vec side[2], linear;
  __device__ explicit FloatRow(const double *j)
      : side{{float(j[0]), float(j[1]), float(j[2])}, {float(j[3]), float(j[4]), float(j[5])}},
        linear{float(j[6]), float(j[7]), float(j[8])} {}
};

__device__ Vec apply(const Matrix &m, Vec v) {
  const double *a = m.values;
  return {float(a[0]) * v.x + float(a[1]) * v.y + float(a[2]) * v.z,
          float(a[3]) * v.x + float(a[4]) * v.y + float(a[5]) * v.z,
          float(a[6]) * v.x + float(a[7]) * v.y + float(a[8]) * v.z};
}

__device__ __forceinline__ void factor_row(const FactorRow &e, const FactorTerm *terms, float *f) {
  float v[block_rows];
  for (int c = 0; c < e.width; ++c) {
    v[c] = f[e.out + c];
  }
  for (int t = e.begin; t < e.end; ++t) {
    const auto q = terms[t];
    float left[block_rows];
    for (int k = 0; k < q.width; ++k) {
      left[k] = f[q.left + e.row * q.width + k];
    }
    for (int c = 0; c < e.width; ++c) {
      for (int k = 0; k < q.width; ++k) {
        v[c] -= left[k] * f[q.right + c * q.width + k];
      }
    }
  }
  for (int c = 0; c < e.width; ++c) {
    f[e.out + c] = v[c];
  }
}

// Replace a diagonal block with the inverse of its lower factor.
__device__ void invert_block(float *f, int n, bool loops) {
  float l[block_rows][block_rows]{}, d[block_rows];
  for (int c = 0; c < n; ++c) {
    float pivot = f[c * n + c];
    for (int k = 0; k < c; ++k) {
      pivot -= l[c][k] * l[c][k];
    }
    d[c] = loops && pivot < redundant ? 0.f : 1 / sqrtf(fmaxf(pivot, shift));
    for (int r = c + 1; r < n; ++r) {
      float v = f[r * n + c];
      for (int k = 0; k < c; ++k) {
        v -= l[r][k] * l[c][k];
      }
      l[r][c] = v * d[c];
    }
  }
  for (int c = 0; c < n; ++c) {
    float y[block_rows];
    for (int r = 0; r < n; ++r) {
      float v = r == c;
      for (int k = c; k < r; ++k) {
        v -= l[r][k] * y[k];
      }
      y[r] = r < c ? 0.f : v * d[r];
      f[r * n + c] = y[r];
    }
  }
}

__global__ void factor(FastScene scene, int type) {
  const auto &r = scene.robot[type];
  const auto &plan = r.plan;
  const std::size_t i = blockIdx.x;
  if (!scene.pending[i % scene.worlds] || !r.changed[i]) {
    return;
  }
  const int lane = threadIdx.x;
  float *f = reinterpret_cast<float *>(pool);
  for (int k = lane; k < plan.size; k += blockDim.x) {
    f[k] = 0;
  }
  __syncthreads();
  const double *jacobian = r.jacobian + 9 * i * plan.row_count;
  const float *scale = r.scale + i * plan.row_count;
  for (int k = lane; k < plan.matrix_count; k += blockDim.x) {
    const auto e = plan.matrix_rows[k];
    const auto &row = plan.rows[e.row], &other = plan.rows[e.first];
    const FloatRow x(jacobian + 9 * e.row);
    const int ends[]{row.a, row.b}, others[]{other.a, other.b};
    Vec turned[2];
    float light[2];
    for (int s = 0; s < 2; ++s) {
      const auto &body = r.bodies[ends[s]];
      turned[s] = apply(body.inverse_inertia, x.side[s]);
      light[s] = float(body.inverse_mass);
    }
    for (int c = 0; c < e.width; ++c) {
      const int q = e.first + c;
      const FloatRow y(jacobian + 9 * q);
      float v = 0;
      for (int s = 0; s < 2; ++s) {
        for (int o = 0; o < 2; ++o) {
          if (ends[s] == others[o] && light[s] > 0) {
            v += dot(turned[s], y.side[o]) + (s == o ? 1 : -1) * light[s] * dot(x.linear, y.linear);
          }
        }
      }
      if (q == e.row) {
        v += float(r.softness[i * plan.row_count + q]);
      }
      f[e.out + c] = v * scale[e.row] * scale[q] + (q == e.row ? shift : 0.f);
    }
  }
  __syncthreads();
  for (int l = 0; l < plan.level_count; ++l) {
    const auto level = plan.levels[l];
    for (int k = level.diagonal_begin + lane; k < level.diagonal_end; k += blockDim.x) {
      factor_row(plan.factor_rows[k], plan.factor_terms, f);
    }
    __syncthreads();
    for (int k = level.diagonal_begin + lane; k < level.diagonal_end; k += blockDim.x) {
      const auto &e = plan.factor_rows[k];
      if (!e.row) {
        invert_block(f + e.out, e.width, plan.loops);
      }
    }
    __syncthreads();
    for (int k = level.diagonal_end + lane; k < level.cross_end; k += blockDim.x) {
      const auto &e = plan.factor_rows[k];
      factor_row(e, plan.factor_terms, f);
      float y[block_rows];
      for (int c = 0; c < e.width; ++c) {
        y[c] = 0;
        for (int q = 0; q <= c; ++q) {
          y[c] += f[e.out + q] * f[e.diagonal + c * e.width + q];
        }
      }
      for (int c = 0; c < e.width; ++c) {
        f[e.out + c] = y[c];
      }
    }
    __syncthreads();
  }
  float *out = r.factor + i * plan.size;
  bool good = true;
  for (int k = lane; k < plan.size; k += blockDim.x) {
    out[k] = f[k];
    good &= finite(f[k]);
  }
  if (!good) {
    r.error[i] = HUGE_VAL;
  }
}

template <bool backward>
__device__ void solve_joints(const BlockView &plan, const float *f, float *x, float *y) {
  for (int n = 0; n < plan.level_count; ++n) {
    const auto level = plan.levels[backward ? plan.level_count - 1 - n : n];
    for (int k = level.rows_begin + threadIdx.x; k < level.rows_end; k += warp) {
      const int row = plan.row_order[k];
      const auto j = plan.joints[plan.joint_of_row[row]];
      const int local = row - j.first;
      float v = x[row];
      for (int t = backward ? j.after : j.before; t < (backward ? j.end : j.after); ++t) {
        const auto c = plan.couplings[t];
        const int first = plan.joints[c.joint].first, width = plan.joints[c.joint].width;
        for (int s = 0; s < width; ++s) {
          v -= f[c.block + (backward ? s * j.width + local : local * width + s)] * x[first + s];
        }
      }
      y[row] = v;
    }
    __syncwarp();
    for (int k = level.rows_begin + threadIdx.x; k < level.rows_end; k += warp) {
      const int row = plan.row_order[k];
      const auto j = plan.joints[plan.joint_of_row[row]];
      const int local = row - j.first;
      float v = 0;
      for (int s = backward ? local : 0; s < (backward ? j.width : local + 1); ++s) {
        v += f[j.diagonal + (backward ? s * j.width + local : local * j.width + s)] * y[j.first + s];
      }
      x[row] = v;
    }
    __syncwarp();
  }
}

__device__ double warp_most(double v) {
  for (int o = warp / 2; o; o /= 2) {
    v = fmax(v, __shfl_down_sync(all_lanes, v, o));
  }
  return __shfl_sync(all_lanes, v, 0);
}

// Joint impulses and body velocities under the current contact impulses.
__global__ void settle(FastScene scene, int type, ContactSolverOptions options, bool solved) {
  const auto &r = scene.robot[type];
  const auto &plan = r.plan;
  const std::size_t i = blockIdx.x, entries = std::size_t(r.copies) * scene.worlds;
  const int w = i % scene.worlds, lane = threadIdx.x, rows = plan.row_count;
  if (!scene.pending[w]) {
    return;
  }
  const int values = 6 * (r.moving + 1);
  double *u = pool, *base = u + values, *load = base + values, *gap = load + rows;
  float *x = reinterpret_cast<float *>(gap + rows), *y = x + rows;
  const double *free = r.free + i * values;
  const auto *contacts = scene.input.contacts + std::size_t(w) * scene.input.capacity;
  const double *pushes = scene.impulse + 3 * std::size_t(w) * scene.capacity;
  for (int b = lane; b <= r.moving; b += warp) {
    Vector force{}, torque{};
    const auto s = body_state(r, r.state, entries, b, i);
    for (int k = 0; b && k < r.side_count[i]; ++k) {
      const int side = r.sides[i * r.capacity + k];
      const auto &c = contacts[side / 2];
      if (owner(scene, side % 2 ? c.b : c.a).body == b) {
        const auto f = Frame(c.normal).to_world(pushes + side / 2 * 3) * (side % 2 ? 1. : -1.);
        force = force + f;
        torque = torque + (c.point - s.position).cross(f);
      }
    }
    const auto turn = r.bodies[b].inverse_inertia * s.orientation.conjugate().rotate(torque);
    const auto move = force * r.bodies[b].inverse_mass;
    const double v[6]{move.x, move.y, move.z, turn.x, turn.y, turn.z};
    for (int k = 0; k < 6; ++k) {
      base[6 * b + k] = free[6 * b + k] + (b ? v[k] : 0.);
    }
  }
  double *saved = r.impulse + i * rows;
  for (int k = lane; k < rows; k += warp) {
    load[k] = saved[k];
  }
  __syncwarp();
  const double *jacobian = r.jacobian + 9 * i * rows;
  const auto move = [&] {
    for (int b = lane; b <= r.moving; b += warp) {
      Vector force{}, torque{};
      for (int n = plan.incident_begin[b]; n < plan.incident_begin[b + 1]; ++n) {
        const int side = plan.incident[n] % 2;
        const auto j = plan.joints[plan.incident[n] / 2];
        for (int k = j.first; k < j.first + j.width; ++k) {
          const double *row = jacobian + 9 * k, p = load[k], q = side ? p : -p;
          torque = torque + Vector{row[3 * side], row[3 * side + 1], row[3 * side + 2]} * p;
          force = force + Vector{row[6], row[7], row[8]} * q;
        }
      }
      const auto turn = r.bodies[b].inverse_inertia * torque;
      const auto shove = force * r.bodies[b].inverse_mass;
      const double v[6]{shove.x, shove.y, shove.z, turn.x, turn.y, turn.z};
      for (int k = 0; k < 6; ++k) {
        u[6 * b + k] = base[6 * b + k] + v[k];
      }
    }
    __syncwarp();
  };
  double worst = 0;
  move();
  const float *f = r.factor + i * plan.size;
  const double goal = .2 * options.tolerance;
  for (int round = 0; rows; ++round) {
    double most = 0;
    for (int k = lane; k < rows; k += warp) {
      const auto &id = plan.rows[k];
      const double *j = jacobian + 9 * k, *a = u + 6 * id.a, *b = u + 6 * id.b;
      double v = r.bias[i * rows + k] - r.softness[i * rows + k] * load[k];
      for (int c = 0; c < 3; ++c) {
        v -= j[c] * a[3 + c] + j[3 + c] * b[3 + c] + j[6 + c] * (b[c] - a[c]);
      }
      most = finite(v) ? fmax(most, fabs(v)) : HUGE_VAL;
      x[k] = float(v) * r.scale[i * rows + k];
    }
    const double now = warp_most(most);
    // Stop as well once rounding or weak directions leave no progress.
    const bool stuck = round && now > .5 * worst;
    worst = round ? fmin(worst, now) : now;
    if (now <= goal || stuck || round == 6 || !(now < HUGE_VAL)) {
      worst = now;
      break;
    }
    __syncwarp();
    solve_joints<false>(plan, f, x, y);
    solve_joints<true>(plan, f, x, y);
    for (int k = lane; k < rows; k += warp) {
      load[k] += double(x[k]) * r.scale[i * rows + k];
    }
    __syncwarp();
    move();
  }
  for (int k = lane; k < rows; k += warp) {
    saved[k] = load[k];
  }
  double *twist = r.twist + i * values;
  for (int k = lane; k < values; k += warp) {
    twist[k] = u[k];
  }
  // Servos that ask for more than their limit hold the limit instead.
  bool changed = false;
  for (int k = lane; solved && r.clamp && k < rows; k += warp) {
    const int entry = plan.gain_of_row[k];
    if (entry < 0 || !finite(plan.gains[entry].limit)) {
      continue;
    }
    const auto &d = plan.gains[entry];
    const auto &id = plan.rows[k];
    const double *j = jacobian + 9 * k, *a = u + 6 * id.a, *b = u + 6 * id.b;
    double rate = 0;
    for (int c = 0; c < 3; ++c) {
      rate += j[c] * a[3 + c] + j[3 + c] * b[3 + c] + j[6 + c] * (b[c] - a[c]);
    }
    auto &clamp = r.clamp[i * rows + k];
    const auto sa = body_state(r, r.state, entries, id.a, i);
    const auto sb = body_state(r, r.state, entries, id.b, i);
    const std::size_t drive = d.drive;
    const double error =
        d.error(assemble_row(id, sa, sb).residual, r.targets[drive * entries + i]);
    const double asked = -scene.dt * (d.stiffness * error + (scene.dt * d.stiffness + d.damping) * rate);
    const double bound = scene.dt * d.limit, margin = 1e-5 * bound;
    const int side = asked > 0 ? 1 : -1;
    const int next = fabs(asked) > bound + (clamp == side ? -margin : margin) ? side : 0;
    changed |= next != clamp;
    clamp = static_cast<signed char>(next);
  }
  const bool any = __any_sync(all_lanes, changed);
  if (!lane) {
    r.changed[i] = any;
    r.error[i] = r.error[i] == HUGE_VAL ? HUGE_VAL : worst;
  }
}

// Velocity change of each touched body, in world axes, per unit impulse and
// angular impulse on each touched body of the same robot.
__global__ void respond(FastScene scene, int type, int space) {
  const auto &r = scene.robot[type];
  const auto &plan = r.plan;
  const std::size_t i = blockIdx.x, entries = std::size_t(r.copies) * scene.worlds;
  const int count = r.touched_count[i], lane = threadIdx.x, n = 6 * count;
  if (!scene.pending[i % scene.worlds] || !count) {
    return;
  }
  __shared__ int offset[max_touched + 1];
  __shared__ float mobility[max_touched][6]; // R I^-1 R', lower triangle
  const int *touched = r.touched + i * r.touch;
  float *columns = reinterpret_cast<float *>(pool);
  if (!lane) {
    offset[0] = 0;
    for (int k = 0; k < count; ++k) {
      offset[k + 1] = offset[k] + 6 * plan.path_rows[touched[k]];
    }
  }
  const auto world_axes = [&](const PackedBodyState &s, Vec v) {
    return s.orientation.rotate(v.cast<double>()).template cast<float>();
  };
  for (int k = lane; k < count; k += blockDim.x) {
    const auto s = body_state(r, r.state, entries, touched[k], i);
    const Vector axes[]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    Vector moved[3];
    for (int a = 0; a < 3; ++a) {
      moved[a] = s.orientation.rotate(r.bodies[touched[k]].inverse_inertia *
                                      s.orientation.conjugate().rotate(axes[a]));
    }
    const double v[6]{moved[0].x, moved[0].y, moved[1].y, moved[0].z, moved[1].z, moved[2].z};
    for (int a = 0; a < 6; ++a) {
      mobility[k][a] = float(v[a]);
    }
  }
  __syncthreads();
  if (offset[count] > space) {
    if (!lane) {
      r.error[i] = HUGE_VAL;
    }
    return;
  }
  const double *jacobian = r.jacobian + 9 * i * plan.row_count;
  const float *f = r.factor + i * plan.size, *scale = r.scale + i * plan.row_count;
  for (int c = lane; plan.row_count && c < n; c += blockDim.x) {
    const int t = c / 6, k = c % 6, body = touched[t];
    const int *place = plan.place + body * plan.joint_count;
    float *own = columns + offset[t] + k * plan.path_rows[body];
    const auto s = body_state(r, r.state, entries, body, i);
    const float light = float(r.bodies[body].inverse_mass);
    for (int p = plan.path_begin[body]; p < plan.path_begin[body + 1]; ++p) {
      const auto j = plan.joints[plan.path[p]];
      float v[block_rows];
      const int a = plan.rows[j.first].a, b = plan.rows[j.first].b;
      const int side = b == body;
      for (int q = 0; q < j.width; ++q) {
        v[q] = 0;
        if (a == body || b == body) {
          const FloatRow row(jacobian + 9 * (j.first + q));
          v[q] = scale[j.first + q] *
                 (k < 3 ? (side ? light : -light) * component(row.linear, k)
                        : component(world_axes(s, apply(r.bodies[body].inverse_inertia,
                                                        row.side[side])), k - 3));
        }
      }
      for (int e = j.before; e < j.after; ++e) {
        const auto link = plan.couplings[e];
        const int from = place[link.joint], width = plan.joints[link.joint].width;
        for (int q = 0; from >= 0 && q < j.width; ++q) {
          for (int o = 0; o < width; ++o) {
            v[q] -= f[link.block + q * width + o] * own[from + o];
          }
        }
      }
      float *to = own + place[plan.path[p]];
      for (int q = 0; q < j.width; ++q) {
        float sum = 0;
        for (int o = 0; o <= q; ++o) {
          sum += f[j.diagonal + q * j.width + o] * v[o];
        }
        to[q] = sum;
      }
    }
  }
  __syncthreads();
  float *out = r.response + i * 36 * r.touch * r.touch;
  bool good = true;
  for (int e = lane; e < n * (n + 1) / 2; e += blockDim.x) {
    int c = int((sqrtf(float(8 * e + 1)) - 1.f) * .5f);
    c -= c * (c + 1) / 2 > e;
    const int q = e - c * (c + 1) / 2; // q <= c
    const int s = c / 6, t = q / 6, a = touched[s], b = touched[t];
    float v = 0;
    if (s == t) {
      const int x = c % 6, y = q % 6;
      v = y >= 3 ? mobility[s][(x - 3) * (x - 2) / 2 + y - 3]
                 : x == y ? float(r.bodies[a].inverse_mass) : 0.f;
    }
    const int *other = plan.place + b * plan.joint_count;
    const float *left = columns + offset[s] + c % 6 * plan.path_rows[a];
    const float *right = columns + offset[t] + q % 6 * plan.path_rows[b];
    for (int p = plan.path_begin[a]; p < plan.path_begin[a + 1]; ++p) {
      const int j = plan.path[p], from = other[j];
      for (int k = 0; from >= 0 && k < plan.joints[j].width; ++k) {
        v -= left[plan.place[a * plan.joint_count + j] + k] * right[from + k];
      }
    }
    out[c * n + q] = out[q * n + c] = v;
    good &= finite(v);
  }
  if (!good) {
    r.error[i] = HUGE_VAL;
  }
}

// Shared memory of the sweep, in floats.
struct SweepLayout {
  int matrix; // room for response matrices
  int load, start, last, rate, arm, frame, friction, order, twist, twist_last;
  int begin, step, pair, total;

  __host__ __device__ SweepLayout(int contacts, int pairs, int touched, int room) : matrix(room) {
    int at = 0;
    const auto take = [&](int n) { const int first = at; at += n; return first; };
    load = take(3 * contacts);
    start = take(3 * contacts);
    last = take(3 * contacts);
    rate = take(3 * contacts);
    arm = take(6 * contacts);
    frame = take(6 * contacts);
    friction = take(contacts);
    order = take(contacts);
    twist = take(6 * touched);
    twist_last = take(6 * touched);
    begin = take(pairs + 1);
    step = take(pairs);
    pair = take(36 * pairs);
    total = at;
  }
};

__device__ Vec read(const float *v) { return {v[0], v[1], v[2]}; }
__device__ void write(float *out, Vec v) {
  out[0] = v.x;
  out[1] = v.y;
  out[2] = v.z;
}

__device__ bool same_bodies(const TouchSide *sides, int a, int b) {
  const auto *x = sides + 2 * a, *y = sides + 2 * b;
  return x[0].robot == y[0].robot && x[0].slot == y[0].slot && x[1].robot == y[1].robot &&
         x[1].slot == y[1].slot;
}

// A linear and an angular part: a twist, or a force and its torque.
struct Screw {
  Vec linear, angular;
};

// Sum over the first lanes, 8 or 32. The others get something else.
template <int lanes = warp> __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = lanes / 2; o; o /= 2) {
    v += __shfl_xor_sync(all_lanes, v, o);
  }
  return v;
}
template <int lanes> __device__ __forceinline__ Screw warp_sum(Vec a, Vec b) {
  return {{warp_sum<lanes>(a.x), warp_sum<lanes>(a.y), warp_sum<lanes>(a.z)},
          {warp_sum<lanes>(b.x), warp_sum<lanes>(b.y), warp_sum<lanes>(b.z)}};
}

struct Place {
  const float *response; // this robot's matrix
  int first, body, size; // rows before the robot, of this body, and in all
};

// Product with a symmetric 6x6 matrix. At least the first six lanes hold v.
// Every lane gets the result.
__device__ __forceinline__ Screw times(const float *m, const Screw &v) {
  float sum = 0;
  if (threadIdx.x < 6) {
    m += threadIdx.x;
    sum = m[0] * v.linear.x + m[6] * v.linear.y + m[12] * v.linear.z + m[18] * v.angular.x +
          m[24] * v.angular.y + m[30] * v.angular.z;
  }
  const auto from = [&](int lane) { return __shfl_sync(all_lanes, sum, lane); };
  return {{from(0), from(1), from(2)}, {from(3), from(4), from(5)}};
}

// Block Gauss-Seidel with momentum on the contact impulses. A block holds the
// contacts between two bodies. Those meet only through the relative motion of
// the bodies, so many projected gradient steps within a block cost little
// before the rest of the robots hear of it. Contacts of a block step
// together, which also spreads the load evenly over a flat patch.
//
// Friction can make full steps cycle forever, such as between a sliding load
// and loose legs. Each block then takes only the relax part of its step.
__global__ void sweep(FastScene scene, ContactSolverOptions options, int most, float relax,
                      SweepLayout at) {
  const int w = blockIdx.x, lane = threadIdx.x, n = scene.counts[w];
  if (!scene.pending[w] || !n) {
    return;
  }
  __shared__ const float *matrix[max_scene_robots];
  __shared__ int first[max_scene_robots + 1], size[max_scene_robots], blocks;
  float *mem = reinterpret_cast<float *>(pool);
  float *x = mem + at.load, *start = mem + at.start, *last = mem + at.last;
  float *u0 = mem + at.rate, *v = mem + at.twist, *v_last = mem + at.twist_last;
  int *order = reinterpret_cast<int *>(mem + at.order);
  int *begin = reinterpret_cast<int *>(mem + at.begin);
  const auto base = std::size_t(w) * scene.capacity;
  const auto *contacts = scene.input.contacts + std::size_t(w) * scene.input.capacity;
  const auto *sides = scene.sides + 2 * base;
  if (!lane) {
    int rows = 0, used = 0;
    for (int t = 0; t < scene.types; ++t) {
      const auto &r = scene.robot[t];
      for (int k = 0; k < r.copies; ++k) {
        const auto i = std::size_t(k) * scene.worlds + w;
        const int id = r.first_robot + k;
        first[id] = rows;
        size[id] = 6 * r.touched_count[i];
        matrix[id] = r.response + i * 36 * r.touch * r.touch;
        rows += size[id];
        // Keep the matrices of this world on chip while they fit.
        const int need = size[id] * size[id];
        if (used + need <= at.matrix) {
          matrix[id] = nullptr;
          used += need;
        }
      }
    }
    first[scene.robots] = rows;
  }
  __syncwarp();
  const int rows = first[scene.robots];
  {
    int used = 0;
    for (int id = 0; id < scene.robots; ++id) {
      if (!matrix[id]) {
        const int t = type_of(scene, id);
        const auto &r = scene.robot[t];
        const auto i = std::size_t(id - r.first_robot) * scene.worlds + w;
        const float *from = r.response + i * 36 * r.touch * r.touch;
        float *to = mem + at.total + used;
        const int need = size[id] * size[id];
        for (int e = lane; e < need; e += warp) {
          to[e] = from[e];
        }
        __syncwarp();
        if (!lane) {
          matrix[id] = to;
        }
        __syncwarp();
        used += need;
      }
    }
  }
  for (int k = lane; k < rows; k += warp) {
    v[k] = v_last[k] = 0;
  }
  const auto locate = [&](TouchSide s) {
    return s.robot < 0 ? Place{nullptr, 0, -1, 0}
                       : Place{matrix[s.robot], first[s.robot], 6 * s.slot, size[s.robot]};
  };
  // Put contacts between the same bodies next to each other.
  for (int k = lane; k < n; k += warp) {
    int lead = k;
    for (int j = k - 1; j >= 0; --j) {
      lead = same_bodies(sides, j, k) ? j : lead;
    }
    start[k] = float(lead);
  }
  __syncwarp();
  for (int k = lane; k < n; k += warp) {
    int before = 0;
    for (int j = 0; j < n; ++j) {
      before += start[j] < start[k] || (start[j] == start[k] && j < k);
    }
    order[before] = k;
  }
  __syncwarp();
  if (!lane) {
    blocks = 0;
    for (int k = 0; k < n; ++k) {
      if (!k || k - begin[blocks - 1] == warp || !same_bodies(sides, order[k - 1], order[k])) {
        begin[blocks++] = k;
      }
    }
    begin[blocks] = n;
  }
  for (int k = lane; k < n; k += warp) {
    const auto &c = contacts[k];
    const Frame f(c.normal);
    Vector rate{};
    for (int e = 0; e < 2; ++e) {
      const auto s = sides[2 * k + e];
      Vector arm{};
      if (s.robot >= 0) {
        const auto &r = scene.robot[type_of(scene, s.robot)];
        const auto entries = std::size_t(r.copies) * scene.worlds;
        const auto i = std::size_t(s.robot - r.first_robot) * scene.worlds + w;
        const int body = r.touched[i * r.touch + s.slot];
        const auto state = body_state(r, r.state, entries, body, i);
        const double *u = r.twist + i * 6 * (r.moving + 1) + 6 * body;
        arm = c.point - state.position;
        const auto at_point = Vector{u[0], u[1], u[2]} +
                              state.orientation.rotate({u[3], u[4], u[5]}).cross(arm);
        rate = rate + at_point * (e ? 1. : -1.);
      }
      write(mem + at.arm + 6 * k + 3 * e, arm.cast<float>());
    }
    write(mem + at.frame + 6 * k, f.n.cast<float>());
    write(mem + at.frame + 6 * k + 3, f.s.cast<float>());
    write(u0 + 3 * k, Vec{float(dot(f.n, rate) + gap_rate(c, scene.dt, options)),
                          float(dot(f.s, rate)), float(dot(f.t, rate))});
    mem[at.friction + k] = float(c.friction);
    for (int j = 0; j < 3; ++j) {
      x[3 * k + j] = last[3 * k + j] = float(scene.impulse[3 * (base + k) + j]);
    }
  }
  __syncwarp();
  // Relative motion of the two bodies of each block, at its first contact,
  // per unit force and torque there.
  for (int e = lane; e < 6 * blocks; e += warp) {
    const int block = e / 6, c = e % 6, head = order[begin[block]];
    const Place a = locate(sides[2 * head]), b = locate(sides[2 * head + 1]);
    const Vec arm_a = read(mem + at.arm + 6 * head), arm_b = read(mem + at.arm + 6 * head + 3);
    const Vec unit{float(c % 3 == 0), float(c % 3 == 1), float(c % 3 == 2)};
    const Vec force = c < 3 ? unit : Vec{}, torque = c < 3 ? Vec{} : unit;
    const Vec spin[]{torque + arm_a.cross(force), torque + arm_b.cross(force)};
    Screw move{};
    for (int to = 0; to < 2; ++to) {
      for (int from = 0; from < 2; ++from) {
        const Place &p = to ? b : a, &q = from ? b : a;
        if (p.body < 0 || q.body < 0 || p.response != q.response) {
          continue;
        }
        const float load[6]{force.x, force.y, force.z, spin[from].x, spin[from].y, spin[from].z};
        float got[6]{};
        for (int o = 0; o < 6; ++o) {
          const float *m = p.response + (q.body + o) * p.size + p.body;
          for (int r = 0; r < 6; ++r) {
            got[r] += m[r] * load[o];
          }
        }
        const Vec turn{got[3], got[4], got[5]};
        const float sign = to == from ? 1 : -1;
        move.linear = move.linear + (Vec{got[0], got[1], got[2]} + turn.cross(to ? arm_b : arm_a)) * sign;
        move.angular = move.angular + turn * sign;
      }
    }
    write(mem + at.pair + 36 * block + 6 * c, move.linear);
    write(mem + at.pair + 36 * block + 6 * c + 3, move.angular);
  }
  __syncwarp();
  // Contact of this lane in a block, and its offset from the first one.
  const auto mine = [&](int block) {
    const int k = begin[block] + lane;
    return k < begin[block + 1] ? order[k] : -1;
  };
  const auto offset = [&](int k, int head) {
    const int end = sides[2 * head + 1].robot >= 0 ? 3 : 0;
    return read(mem + at.arm + 6 * k + end) - read(mem + at.arm + 6 * head + end);
  };
  // Step length of each block. Steps beyond the inverse of its largest
  // eigenvalue may never settle, and power iteration can miss that one. The
  // trace of A^16 is at least its 16th power and at most six times that. A
  // maps the force and torque on a block to those of the same motion applied
  // at every contact, and has the eigenvalues of the block.
  for (int block = 0; block < blocks; ++block) {
    const int k = mine(block), head = order[begin[block]];
    const int size = begin[block + 1] - begin[block];
    const Vec r = k >= 0 ? offset(k, head) : Vec{};
    const Vec middle{warp_sum(r.x), warp_sum(r.y), warp_sum(r.z)};
    const Vec square{warp_sum(r.x * r.x), warp_sum(r.y * r.y), warp_sum(r.z * r.z)};
    const Vec cross{warp_sum(r.y * r.z), warp_sum(r.z * r.x), warp_sum(r.x * r.y)};
    // One column in each of the first six lanes.
    float column[6]{};
    if (lane < 6) {
      const float *m = mem + at.pair + 36 * block + 6 * lane;
      const Vec slide = read(m), turn = read(m + 3);
      const Vec force = slide * float(size) + turn.cross(middle);
      const Vec torque = middle.cross(slide) +
                         Vec{(square.y + square.z) * turn.x - cross.z * turn.y - cross.y * turn.z,
                             (square.z + square.x) * turn.y - cross.x * turn.z - cross.z * turn.x,
                             (square.x + square.y) * turn.z - cross.y * turn.x - cross.x * turn.y};
      for (int o = 0; o < 3; ++o) {
        column[o] = component(force, o);
        column[3 + o] = component(torque, o);
      }
    }
    float top = 0, share = 1;
    for (int power = 0;; ++power) {
      const float trace = warp_sum(lane < 6 ? column[lane] : 0.f);
      top += share * logf(trace);
      for (float &entry : column) {
        entry /= trace;
      }
      if (power == 4) {
        break;
      }
      share *= .5f;
      float next[6]{};
      for (int c = 0; c < 6; ++c) {
        const float weight = column[c];
        for (int row = 0; row < 6; ++row) {
          next[row] += __shfl_sync(all_lanes, column[row], c) * weight;
        }
      }
      for (int row = 0; row < 6; ++row) {
        column[row] = next[row];
      }
    }
    if (!lane) {
      const float step = expf(-top) / 1.01f;
      mem[at.step + block] = finite(step) ? step : 0.f;
    }
  }
  __syncwarp();
  // Relative motion of the two bodies at arms from their centers of mass.
  const auto motion = [&](const Place &a, const Place &b, Vec arm_a, Vec arm_b) {
    Screw move{};
    if (b.body >= 0) {
      const float *q = v + b.first + b.body;
      move = {read(q) + read(q + 3).cross(arm_b), read(q + 3)};
    }
    if (a.body >= 0) {
      const float *q = v + a.first + a.body;
      move = {move.linear - read(q) - read(q + 3).cross(arm_a), move.angular - read(q + 3)};
    }
    return move;
  };
  const auto warp_largest = [&](float value) {
    for (int o = warp / 2; o; o /= 2) {
      value = fmaxf(value, __shfl_down_sync(all_lanes, value, o));
    }
    return __shfl_sync(all_lanes, value, 0);
  };
  const auto error = [&] {
    float top = 0;
    for (int k = lane; k < n; k += warp) {
      const Vec n_ = read(mem + at.frame + 6 * k), s_ = read(mem + at.frame + 6 * k + 3);
      const Vec move = motion(locate(sides[2 * k]), locate(sides[2 * k + 1]),
                              read(mem + at.arm + 6 * k), read(mem + at.arm + 6 * k + 3)).linear;
      Vec u = read(u0 + 3 * k) + Vec{dot(n_, move), dot(s_, move), dot(n_.cross(s_), move)};
      const Vec f = read(x + 3 * k);
      const float mu = mem[at.friction + k];
      top = fmaxf(top, -u.x);
      u.x += mu * sqrtf(u.y * u.y + u.z * u.z);
      const Vec e = f - cone(f - u, mu);
      top = fmaxf(top, fmaxf(fabsf(dot(f, u)),
                             fmaxf(fabsf(e.x), fmaxf(fabsf(e.y), fabsf(e.z)))));
      top = finite(top) ? top : 1e30f;
    }
    return warp_largest(top);
  };
  const float target = float(.6 * options.tolerance);
  float momentum = 1;
  int done = 0;
  while (done < most && (done || error() > target)) {
    for (int k = lane; k < 3 * n; k += warp) {
      start[k] = x[k];
    }
    __syncwarp();
    ++done;
    for (int block = 0; block < blocks; ++block) {
      const int k = mine(block), head = order[begin[block]];
      const Place a = locate(sides[2 * head]), b = locate(sides[2 * head + 1]);
      const Vec arm_a = read(mem + at.arm + 6 * head), arm_b = read(mem + at.arm + 6 * head + 3);
      const float *m = mem + at.pair + 36 * block, step = mem[at.step + block];
      Vec n_{}, s_{}, t_{}, r{}, free{}, f{};
      float mu = 0;
      if (k >= 0) {
        n_ = read(mem + at.frame + 6 * k);
        s_ = read(mem + at.frame + 6 * k + 3);
        t_ = n_.cross(s_);
        r = offset(k, head);
        free = read(u0 + 3 * k);
        f = read(x + 3 * k);
        mu = mem[at.friction + k];
      }
      const Vec old = f;
      const int size = begin[block + 1] - begin[block];
      const Screw start_motion = motion(a, b, arm_a, arm_b);
      // Projected gradient steps with their own momentum. Most worlds settle
      // in a few sweeps of few steps. Tight fits such as a plug in its socket
      // need many more, and nothing else if alone.
      const int rounds = done <= 4 ? min(8, 4 * size) : blocks == 1 ? 64 : min(16, 4 * size);
      const auto descend = [&]<int lanes>(std::integral_constant<int, lanes>) {
        Screw move = start_motion, before{};
        Vec ahead = f;
        float weight = 1;
        for (int round = 1;; ++round) {
          Vec load{}, step_on{};
          float turn = 0;
          if (k >= 0) {
            const Vec go = move.linear + move.angular.cross(r);
            const Vec u = free + Vec{dot(n_, go), dot(s_, go), dot(t_, go)};
            const float normal = fmaxf(0.f, ahead.x - step * u.x);
            const float p = ahead.y - step * u.y, q = ahead.z - step * u.z;
            const float square = p * p + q * q, bound = mu * normal;
            const float shrink = square > bound * bound ? bound * rsqrtf(square) : 1.f;
            const Vec next{normal, p * shrink, q * shrink}, change = next - old;
            load = n_ * change.x + s_ * change.y + t_ * change.z;
            step_on = next - f;
            turn = dot(ahead - next, step_on);
            f = next;
          }
          const Screw sum = warp_sum<lanes>(load, r.cross(load));
          if (round == rounds) {
            return sum;
          }
          weight = warp_sum<lanes>(turn) > 0 ? 1.f : weight;
          const float next = .5f * (1 + sqrtf(1 + 4 * weight * weight));
          const float beta = (weight - 1) / next;
          weight = next;
          ahead = f + step_on * beta;
          const Screw add = times(m, {sum.linear + (sum.linear - before.linear) * beta,
                                      sum.angular + (sum.angular - before.angular) * beta});
          before = sum;
          move = {start_motion.linear + add.linear, start_motion.angular + add.angular};
        }
      };
      Screw push = size <= 8 ? descend(std::integral_constant<int, 8>{})
                             : descend(std::integral_constant<int, warp>{});
      if (k >= 0) {
        write(x + 3 * k, old + (f - old) * relax);
      }
      const auto shared = [&](float value) { return __shfl_sync(all_lanes, value, 0) * relax; };
      push = {{shared(push.linear.x), shared(push.linear.y), shared(push.linear.z)},
              {shared(push.angular.x), shared(push.angular.y), shared(push.angular.z)}};
      const Vec spin_a = push.angular + arm_a.cross(push.linear);
      const Vec spin_b = push.angular + arm_b.cross(push.linear);
      const bool joined = a.body >= 0 && b.body >= 0 && a.response == b.response;
      const auto spread = [&](const Place &to, bool on_a, bool on_b) {
        for (int row = lane; row < to.size; row += warp) {
          // The matrix is symmetric. Lanes read neighbors this way round.
          const float *q = to.response + row;
          float sum = 0;
          for (int o = 0; o < 3; ++o) {
            const float g = component(push.linear, o);
            if (on_b) {
              sum += q[(b.body + o) * to.size] * g +
                     q[(b.body + 3 + o) * to.size] * component(spin_b, o);
            }
            if (on_a) {
              sum -= q[(a.body + o) * to.size] * g +
                     q[(a.body + 3 + o) * to.size] * component(spin_a, o);
            }
          }
          v[to.first + row] += sum;
        }
      };
      if (a.body >= 0) {
        spread(a, true, joined);
      }
      if (b.body >= 0 && !joined) {
        spread(b, false, true);
      }
      __syncwarp();
    }
    // Step on along the last change, or start over when the sweep turns back.
    float turn = 0;
    for (int k = lane; k < 3 * n; k += warp) {
      turn += (start[k] - x[k]) * (x[k] - last[k]);
    }
    momentum = warp_sum(turn) > 0 ? 1.f : momentum;
    const float next = .5f * (1 + sqrtf(1 + 4 * momentum * momentum));
    const float beta = (momentum - 1) / next;
    momentum = next;
    // Leave the last iterate alone: only it is on the friction cones.
    if (done == most || error() <= target) {
      break;
    }
    for (int k = lane; k < 3 * n; k += warp) {
      const float d = x[k] - last[k];
      last[k] = x[k];
      x[k] += beta * d;
    }
    for (int k = lane; k < rows; k += warp) {
      const float d = v[k] - v_last[k];
      v_last[k] = v[k];
      v[k] += beta * d;
    }
    __syncwarp();
  }
  for (int k = lane; k < 3 * n; k += warp) {
    scene.impulse[3 * base + k] = x[k];
  }
  if (!lane) {
    scene.sweeps[w] += done;
  }
}

// The original equations at the final impulses, in FP64.
__global__ void judge(FastScene scene, ContactSolverOptions options, FastPass pass) {
  const int w = blockIdx.x, lane = threadIdx.x, n = scene.counts[w];
  if (!scene.pending[w]) {
    return;
  }
  const auto base = std::size_t(w) * scene.capacity;
  const auto *contacts = scene.input.contacts + std::size_t(w) * scene.input.capacity;
  double worst[3]{};
  for (int k = lane; k < n; k += warp) {
    const auto &c = contacts[k];
    const Frame f(c.normal);
    Vector move{};
    for (int e = 0; e < 2; ++e) {
      const auto s = scene.sides[2 * (base + k) + e];
      if (s.robot < 0) {
        continue;
      }
      const auto &r = scene.robot[type_of(scene, s.robot)];
      const auto i = std::size_t(s.robot - r.first_robot) * scene.worlds + w;
      const int body = r.touched[i * r.touch + s.slot];
      const auto state = body_state(r, r.state, std::size_t(r.copies) * scene.worlds, body, i);
      const double *u = r.twist + i * 6 * (r.moving + 1) + 6 * body;
      move = move + (Vector{u[0], u[1], u[2]} +
                     state.orientation.rotate({u[3], u[4], u[5]}).cross(c.point - state.position)) *
                        (e ? 1. : -1.);
    }
    const double *p = scene.impulse + 3 * (base + k);
    const Vector load{p[0], p[1], p[2]};
    Vector u{dot(f.n, move) + gap_rate(c, scene.dt, options), dot(f.s, move), dot(f.t, move)};
    worst[0] = fmax(worst[0], -u.x);
    u.x += c.friction * hypot(u.y, u.z);
    worst[1] = fmax(worst[1], fabs(dot(load, u)));
    const auto e = load - cone(load - u, c.friction);
    worst[2] = fmax(worst[2], fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z))));
    if (!finite(u) || !finite(load)) {
      worst[0] = HUGE_VAL;
    }
  }
  double joints = 0;
  bool changed = false;
  for (int id = lane; id < scene.robots; id += warp) {
    const auto &r = scene.robot[type_of(scene, id)];
    const auto i = std::size_t(id - r.first_robot) * scene.worlds + w;
    joints = fmax(joints, r.error[i]);
    changed |= r.changed[i] != 0;
  }
  joints = warp_most(joints);
  for (double &v : worst) {
    v = warp_most(v);
  }
  changed = __any_sync(all_lanes, changed);
  const double top = fmax(joints, fmax(worst[0], fmax(worst[1], worst[2])));
  const bool good = !changed && top <= options.tolerance;
  const bool loose = pass != FastPass::Retry && !changed && top <= options.fallback_tolerance;
  auto &report = scene.reports[w];
  if (good || loose) {
    for (int k = lane; k < max_constraint_rows; k += warp) {
      report.impulses[k] = k < 3 * n ? scene.impulse[3 * base + k] : 0.;
    }
  } else if (pass == FastPass::Settle) {
    // Impulses only grow when there is no solution. Hold starts afresh.
    for (int k = lane; k < 3 * n; k += warp) {
      scene.impulse[3 * base + k] = 0;
    }
  }
  if (lane) {
    return;
  }
  if (good || loose) {
    report.status = 0;
    report.rows = 3 * n;
    report.contacts = n;
    report.iterations = scene.sweeps[w];
    report.inner_iterations = 0;
    report.cones = report.eliminated_joints = report.used_mixed_precision = true;
    report.used_fallback = report.saturated_drives = false;
    report.accepted_fallback = !good || pass == FastPass::Hold;
    report.primal_error = report.dual_error = 0;
    report.feasibility_error = fmax(joints, worst[0]);
    report.complementarity_error = worst[1];
    report.friction_error = worst[2];
    report.penalty = report.inner_residual = 0;
    scene.pending[w] = 0;
    return;
  }
  const bool hopeless = !(top < HUGE_VAL);
  if (pass == FastPass::Hold || hopeless) {
    constexpr int wait = 16;
    scene.exact[w] = wait;
    scene.pending[w] = 0;
    atomicAdd(&scene.status->exact, 1);
  } else {
    atomicAdd(&scene.status->pending, 1);
    atomicAdd(&scene.status->changed, int(changed));
  }
}

// Move the robots of solved worlds and fill in their reports.
__global__ void finish(FastScene scene, int type) {
  const auto &r = scene.robot[type];
  const std::size_t i = blockIdx.x, entries = std::size_t(r.copies) * scene.worlds;
  const int w = i % scene.worlds, lane = threadIdx.x, rows = r.plan.row_count;
  if (scene.exact[w]) {
    return;
  }
  const double *twist = r.twist + i * 6 * (r.moving + 1);
  for (int b = lane; b <= r.moving; b += warp) {
    auto s = body_state(r, r.state, entries, b, i);
    if (b) {
      const double *u = twist + 6 * b;
      s.velocity = {u[0], u[1], u[2]};
      s.omega = {u[3], u[4], u[5]};
      s = retract(s, scene.dt);
    }
    store_state(r.next, entries * (r.moving + 1), b * entries + i, s);
  }
  auto &report = r.reports[i];
  const auto base = std::size_t(w) * scene.capacity;
  int contacts = 0;
  for (int k = 0; k < r.side_count[i]; ++k) {
    const int side = r.sides[i * r.capacity + k];
    // A contact within one robot is listed once per body.
    const bool again = k && r.sides[i * r.capacity + k - 1] / 2 == side / 2;
    if (again) {
      continue;
    }
    for (int j = 0; j < 3; ++j) {
      const int row = rows + 3 * contacts + j;
      if (row % warp == lane && row < max_constraint_rows) {
        report.impulses[row] = scene.impulse[3 * (base + side / 2) + j];
      }
    }
    ++contacts;
  }
  const double *impulse = r.impulse + i * rows;
  for (int k = lane; k < max_constraint_rows; k += warp) {
    if (k < rows) {
      report.impulses[k] = impulse[k];
    } else if (k >= rows + 3 * contacts) {
      report.impulses[k] = 0;
    }
  }
  bool held = false;
  for (int k = lane; r.clamp && k < rows; k += warp) {
    held |= r.clamp[i * rows + k] != 0;
  }
  held = __any_sync(all_lanes, held);
  if (lane) {
    return;
  }
  const auto &whole = scene.reports[w];
  report.status = 0;
  report.rows = rows + 3 * contacts;
  report.contacts = contacts;
  report.iterations = whole.iterations;
  report.inner_iterations = 0;
  report.cones = contacts > 0;
  report.eliminated_joints = rows > 0;
  report.used_mixed_precision = true;
  report.used_fallback = false;
  report.accepted_fallback = whole.accepted_fallback;
  report.saturated_drives = held;
  report.primal_error = report.dual_error = report.penalty = report.inner_residual = 0;
  report.feasibility_error = whole.feasibility_error;
  report.complementarity_error = whole.complementarity_error;
  report.friction_error = whole.friction_error;
}

// Same convention as copy_poses: the position of a body's center of mass.
__global__ void poses(FastScene scene, double *out, int body_count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(scene.worlds) * body_count) {
    return;
  }
  const int w = i / body_count;
  const auto o = owner(scene, i % body_count);
  PackedBodyState s{};
  if (o.type >= 0) {
    const auto &r = scene.robot[o.type];
    s = body_state(r, r.state, std::size_t(r.copies) * scene.worlds, o.body,
                   std::size_t(o.copy) * scene.worlds + w);
  }
  const double v[7]{s.position.x,    s.position.y,    s.position.z,   s.orientation.x,
                    s.orientation.y, s.orientation.z, s.orientation.w};
  for (int k = 0; k < 7; ++k) {
    out[7 * i + k] = v[k];
  }
}

// Copy listed worlds of one robot type to a scene of size worlds. Spare
// worlds there repeat the first one.
__global__ void export_robot(FastScene scene, int type, const int *list, int used, int size,
                             ExactPart to) {
  const auto &r = scene.robot[type];
  const std::size_t id = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  const std::size_t entries = std::size_t(r.copies) * size, bodies = r.moving + 1;
  if (id >= entries * bodies) {
    return;
  }
  const auto i = id % entries, body = id / entries;
  const int g = i % size;
  const auto from = i / size * scene.worlds + list[g < used ? g : 0];
  const auto source = std::size_t(r.copies) * scene.worlds;
  store_state(to.state, entries * bodies, id,
              load_state(r.state, source * bodies, body * source + from));
  for (std::size_t k = 0; k < force_fields; ++k) {
    to.forces[k * entries * bodies + id] = r.forces[k * source * bodies + body * source + from];
  }
  for (int k = 0; !body && k < r.plan.drive_count; ++k) {
    to.targets[k * entries + i] = r.targets[k * source + from];
  }
}

__global__ void export_contacts(FastScene scene, const int *list, int used, int size,
                                DeviceContact *contacts, int *counts, int *status) {
  const int g = blockIdx.x;
  const int w = g < used ? list[g] : -1;
  const int n = w < 0 ? 0 : scene.counts[w];
  for (int k = threadIdx.x; k < n; k += warp) {
    contacts[std::size_t(g) * scene.capacity + k] =
        scene.input.contacts[std::size_t(w) * scene.input.capacity + k];
  }
  if (!threadIdx.x) {
    counts[g] = n;
    status[g] = 0;
  }
}

// Take back the states and impulses of worlds solved exactly.
__global__ void import_robot(FastScene scene, int type, const int *list, int used, int size,
                             ExactPart from) {
  const auto &r = scene.robot[type];
  const int copy = blockIdx.x / used, g = blockIdx.x % used, lane = threadIdx.x;
  const int w = list[g], rows = r.plan.row_count;
  const auto i = std::size_t(copy) * scene.worlds + w, there = std::size_t(copy) * size + g;
  const auto entries = std::size_t(r.copies) * scene.worlds, source = std::size_t(r.copies) * size;
  const std::size_t bodies = r.moving + 1;
  for (std::size_t b = lane; b < bodies; b += warp) {
    store_state(r.next, entries * bodies, b * entries + i,
                load_state(from.state, source * bodies, b * source + there));
  }
  const auto &report = from.reports[there];
  auto &out = r.reports[i];
  for (int k = lane; k < max_constraint_rows; k += warp) {
    out.impulses[k] = report.impulses[k];
  }
  for (int k = lane; k < rows; k += warp) {
    r.impulse[i * rows + k] = report.impulses[k];
  }
  if (lane) {
    return;
  }
  out.status = report.status;
  out.rows = report.rows;
  out.contacts = report.contacts;
  out.iterations = report.iterations;
  out.inner_iterations = report.inner_iterations;
  out.cones = report.cones;
  out.eliminated_joints = report.eliminated_joints;
  out.used_mixed_precision = report.used_mixed_precision;
  out.used_fallback = true;
  out.accepted_fallback = report.accepted_fallback;
  out.saturated_drives = report.saturated_drives;
  out.primal_error = report.primal_error;
  out.dual_error = report.dual_error;
  out.feasibility_error = report.feasibility_error;
  out.complementarity_error = report.complementarity_error;
  out.friction_error = report.friction_error;
  out.penalty = report.penalty;
  out.inner_residual = report.inner_residual;
}

__global__ void import_world(FastScene scene, const int *list) {
  const int w = list[blockIdx.x * std::size_t(blockDim.x) + threadIdx.x];
  if (w < 0) {
    return;
  }
  auto &out = scene.reports[w];
  const int n = scene.counts[w];
  double *impulse = scene.impulse + 3 * std::size_t(w) * scene.capacity;
  for (int k = 0; k < 3 * n; ++k) {
    impulse[k] = 0;
  }
  out = {};
  out.rows = 3 * n;
  out.contacts = n;
  out.cones = out.eliminated_joints = out.used_fallback = true;
  for (int t = 0; t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    for (int copy = 0; copy < r.copies; ++copy) {
      const auto i = std::size_t(copy) * scene.worlds + w;
      const auto &report = r.reports[i];
      const int width = report.cones ? 3 : 1;
      int row = r.plan.row_count;
      for (int k = 0; k < r.side_count[i]; ++k) {
        const int side = r.sides[i * r.capacity + k];
        if (k && r.sides[i * r.capacity + k - 1] / 2 == side / 2) {
          continue;
        }
        for (int j = 0; j < width; ++j) {
          impulse[side / 2 * 3 + j] = report.impulses[row++];
        }
      }
      out.iterations = max(out.iterations, report.iterations);
      out.accepted_fallback |= report.accepted_fallback;
      out.feasibility_error = fmax(out.feasibility_error, report.feasibility_error);
      out.complementarity_error = fmax(out.complementarity_error, report.complementarity_error);
      out.friction_error = fmax(out.friction_error, report.friction_error);
    }
  }
  for (int k = 0; k < 3 * n && k < max_constraint_rows; ++k) {
    out.impulses[k] = impulse[k];
  }
  scene.exact[w] = max(0, scene.exact[w] - 1);
}

int shared_memory_limit() {
  int device = 0, limit = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  return limit - 4096; // kernels also have fixed shared arrays
}

template <class Kernel> void allow_shared(Kernel kernel, int bytes) {
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

unsigned entries(const FastScene &scene, int t) {
  return unsigned(scene.robot[t].copies) * scene.worlds;
}
} // namespace

void fast_sort(const FastScene &scene, cudaStream_t stream) {
  sort<<<(scene.worlds + 127) / 128, 128, 0, stream>>>(scene);
}

// Large robots take so much shared memory that few fit on a processor at
// once. More lanes for each keep it busy.
static int lanes(const FastRobot &r) {
  return r.plan.row_count > 192 ? 128 : r.plan.row_count > 64 ? 64 : 32;
}

void fast_joints(const FastScene &scene, ContactSolverOptions options, cudaStream_t stream) {
  for (int t = 0; t < scene.types; ++t) {
    assemble<<<entries(scene, t), lanes(scene.robot[t]), 0, stream>>>(scene, t, options);
    if (scene.robot[t].plan.row_count) {
      const int bytes = (scene.robot[t].plan.size + 1) / 2 * 8;
      allow_shared(factor, bytes);
      factor<<<entries(scene, t), lanes(scene.robot[t]), bytes, stream>>>(scene, t);
    }
  }
}

void fast_settle(const FastScene &scene, ContactSolverOptions options, bool solved,
                 cudaStream_t stream) {
  for (int t = 0; t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    const int bytes = 8 * (12 * (r.moving + 1) + 3 * r.plan.row_count);
    allow_shared(settle, bytes);
    settle<<<entries(scene, t), warp, bytes, stream>>>(scene, t, options, solved);
  }
}

void fast_respond(const FastScene &scene, const SceneSize &size, cudaStream_t stream) {
  for (int t = 0; t < scene.types; ++t) {
    if (!size.touched[t]) {
      continue;
    }
    const auto &r = scene.robot[t];
    const int bytes = std::min(shared_memory_limit(), 4 * (6 * size.touched[t] * r.plan.longest + 2)) / 8 * 8;
    allow_shared(respond, bytes);
    const int columns = 6 * size.touched[t], threads = columns > 64 ? 128 : columns > 32 ? 64 : 32;
    respond<<<entries(scene, t), threads, bytes, stream>>>(scene, t, bytes / 4);
  }
}

void fast_sweep(const FastScene &scene, ContactSolverOptions options, int most, float relax,
                const SceneSize &size, cudaStream_t stream) {
  int bodies = 0, entries = 0;
  for (int t = 0; t < scene.types; ++t) {
    bodies += scene.robot[t].copies * size.touched[t];
    entries += scene.robot[t].copies * 36 * size.touched[t] * size.touched[t];
  }
  SweepLayout layout(size.contacts, size.pairs, std::min(bodies, 2 * size.contacts), 0);
  // More room per world means fewer worlds at once on each processor.
  constexpr int room = 8 * 1024;
  layout.matrix = std::min(entries, room);
  const int bytes = std::min(shared_memory_limit(), 4 * (layout.total + layout.matrix) + 8) / 8 * 8;
  layout.matrix = std::max(0, bytes / 4 - layout.total);
  allow_shared(sweep, bytes);
  sweep<<<scene.worlds, warp, bytes, stream>>>(scene, options, most, relax, layout);
}

void fast_judge(const FastScene &scene, ContactSolverOptions options, FastPass pass,
                cudaStream_t stream) {
  judge<<<scene.worlds, warp, 0, stream>>>(scene, options, pass);
}

void fast_finish(const FastScene &scene, cudaStream_t stream) {
  for (int t = 0; t < scene.types; ++t) {
    finish<<<entries(scene, t), warp, 0, stream>>>(scene, t);
  }
}

void fast_poses(const FastScene &scene, double *out, int body_count, cudaStream_t stream) {
  poses<<<(std::size_t(scene.worlds) * body_count + 127) / 128, 128, 0, stream>>>(
      scene, out, body_count);
}

void fast_export(const FastScene &scene, const int *list, int used, int size,
                 const ExactPart *parts, DeviceContact *contacts, int *counts, int *status,
                 cudaStream_t stream) {
  for (int t = 0; t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    export_robot<<<(std::size_t(r.copies) * size * (r.moving + 1) + 127) / 128, 128, 0, stream>>>(
        scene, t, list, used, size, parts[t]);
  }
  export_contacts<<<size, warp, 0, stream>>>(scene, list, used, size, contacts, counts, status);
}

void fast_import(const FastScene &scene, const int *list, int used, int size,
                 const ExactPart *parts, cudaStream_t stream) {
  for (int t = 0; t < scene.types; ++t) {
    import_robot<<<unsigned(scene.robot[t].copies) * used, warp, 0, stream>>>(
        scene, t, list, used, size, parts[t]);
  }
  import_world<<<used, 1, 0, stream>>>(scene, list);
}
} // namespace rapide::gpu::detail
