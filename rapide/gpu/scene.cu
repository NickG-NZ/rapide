#include "rapide/gpu/scene_kernels.hpp"
#include "rapide/gpu/warp_cg.cuh"
#include <algorithm>
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
namespace {
constexpr int lanes = 128;

struct Owner {
  int type = -1, copy = 0, body = 0, robot = -1;
};

__device__ Owner owner(const SceneView &scene, int id) {
  for (int t = 0; id > 0 && t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    const int i = id - r.first_body;
    if (i >= 0 && i < r.copies * r.moving) {
      return {t, i / r.moving, 1 + i % r.moving, r.first_robot + i / r.moving};
    }
  }
  return {};
}

// Give each robot its own contacts. A contact between two robots goes to
// both, with the other one replaced by the fixed world. Keep the normal and
// the order of the endpoints, so both sides build the same tangents.
__global__ void split(SceneView scene, DeviceContactBatch input, int *failure,
                      int *coupled) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= scene.worlds) {
    return;
  }
  for (int t = 0; t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    for (int k = 0; k < r.copies; ++k) {
      const auto i = std::size_t(k) * scene.worlds + w;
      r.counts[i] = r.status[i] = r.coupled[i] = 0;
    }
  }
  scene.counts[w] = scene.status[w] = 0;
  const int n = input.counts[w];
  bool bad = input.status[w] || n < 0 || n > input.capacity;
  unsigned linked = 0;
  for (int i = 0; !bad && i < n; ++i) {
    const auto &c = input.contacts[std::size_t(w) * input.capacity + i];
    const auto a = owner(scene, c.a), b = owner(scene, c.b);
    bad |= (a.type < 0 && c.a) || (b.type < 0 && c.b) ||
           (a.type < 0 && b.type < 0);
    if (a.type >= 0 && b.type >= 0 && a.robot != b.robot) {
      linked |= (1u << a.robot) | (1u << b.robot);
    }
  }
  bool friction = false;
  for (int i = 0; !bad && linked && i < n; ++i) {
    const auto &c = input.contacts[std::size_t(w) * input.capacity + i];
    const auto a = owner(scene, c.a), b = owner(scene, c.b);
    const int robot = a.type >= 0 ? a.robot : b.robot;
    friction |= (linked >> robot & 1) && c.friction > 0;
  }
  int count = 0;
  for (int i = 0; !bad && i < n; ++i) {
    auto c = input.contacts[std::size_t(w) * input.capacity + i];
    const auto a = owner(scene, c.a), b = owner(scene, c.b);
    const bool joined = linked >> (a.type >= 0 ? a.robot : b.robot) & 1;
    if (joined) {
      if (count == scene.capacity) {
        bad = true;
        break;
      }
      // Every linked robot must use three rows per point or none may.
      if (friction && c.friction == 0) {
        c.friction = 1e-12;
      }
    }
    const bool same = a.robot == b.robot;
    const Owner ends[] = {a, b};
    int sides = 0;
    for (int e = 0; e < (same ? 1 : 2); ++e) {
      if (ends[e].type < 0) {
        continue;
      }
      ++sides;
      const auto &r = scene.robot[ends[e].type];
      const auto k = std::size_t(ends[e].copy) * scene.worlds + w;
      const int slot = r.counts[k];
      if (slot == r.capacity) {
        bad = true;
        break;
      }
      auto local = c;
      local.a = same || e == 0 ? a.body : 0;
      local.b = same || e == 1 ? b.body : 0;
      r.contacts[k * r.capacity + slot] = local;
      r.slots[k * r.capacity + slot] = joined ? count : -1;
      r.coupled[k] = joined;
      r.counts[k] = slot + 1;
    }
    if (joined && !bad) {
      const auto j = std::size_t(w) * scene.capacity + count++;
      scene.contacts[j] = c;
      scene.sides[j] = sides;
    }
  }
  scene.counts[w] = count;
  if (count) {
    atomicAdd(coupled, 1);
  }
  if (bad) {
    atomicExch(failure, w + 1);
  }
}

// The reduced contact system of one robot, in physical units.
struct Reduced {
  const double *h = nullptr, *b = nullptr, *scale = nullptr;
  int m = 0, pitch = 0, step = 1;

  __device__ double entry(int r, int c) const {
    return h[std::size_t(r) * pitch + c] / (scale[r] * scale[c]);
  }
  __device__ double rhs(int r) const {
    return b[std::size_t(r) * step] / scale[r];
  }
};

__device__ Reduced reduced(const RobotView &r, std::size_t i) {
  const auto &ws = r.ws;
  const auto &report = ws.reports[i];
  const auto base = i * ws.stride;
  Reduced out;
  out.m = report.rows - r.joint_rows;
  out.scale = ws.scale + base + r.joint_rows;
  if (!r.joint_rows) {
    out.h = ws.matrix + base * ws.stride;
    out.pitch = ws.stride;
    out.b = ws.rhs + base;
  } else if (out.m <= 32) {
    out.h = ws.factor + (base + r.joint_rows) * ws.stride;
    out.pitch = out.m;
    out.b = out.h + out.m * out.m;
  } else {
    out.h = ws.factor + (base + r.joint_rows) * ws.stride;
    out.pitch = ws.stride;
    out.b = out.h + out.m;
    out.step = ws.stride;
  }
  return out;
}

__device__ double bias(const DeviceContact &c, double dt,
                       const ContactSolverOptions &options) {
  return (options.contact_baumgarte * fmin(c.gap + options.position_slop, 0.) +
          fmax(c.gap - options.position_slop, 0.)) /
         dt;
}

// Add the reduced systems of the robots linked in each world. Eliminating
// one robot's joints never involves another's, so the sum is exact.
__global__ void gather(SceneView scene, ContactSolverOptions options,
                       int *failure) {
  const int w = blockIdx.x, lane = threadIdx.x;
  auto &report = scene.ws.reports[w];
  const int stride = scene.ws.stride, points = scene.counts[w];
  const auto base = std::size_t(w) * stride;
  const auto *contacts = scene.contacts + std::size_t(w) * scene.capacity;
  for (int r = lane; r < max_constraint_rows; r += lanes) {
    report.impulses[r] = 0;
  }
  const bool cones = points && contacts[0].friction > 0;
  const int width = cones ? 3 : 1, n = width * points;
  if (!lane) {
    report.status = points ? 0 : 1;
    report.rows = n;
    report.contacts = points;
    report.iterations = report.inner_iterations = 0;
    report.cones = cones;
    report.eliminated_joints = true;
    report.used_mixed_precision = report.used_fallback = false;
    report.accepted_fallback = report.saturated_drives = false;
    report.primal_error = report.dual_error = report.feasibility_error = 0;
    report.complementarity_error = report.friction_error = report.penalty = 0;
    report.inner_residual = 0;
  }
  if (!points) {
    return;
  }
  double *h = scene.ws.matrix + base * stride;
  for (int i = lane; i < n * n; i += lanes) {
    h[std::size_t(i / n) * stride + i % n] = 0;
  }
  // The gap correction is in the right hand side of each side. Keep one.
  for (int r = lane; r < n; r += lanes) {
    const int i = r / width;
    scene.ws.rhs[base + r] =
        r % width ? 0.
                  : (scene.sides[std::size_t(w) * scene.capacity + i] - 1) *
                        bias(contacts[i], scene.dt, options);
  }
  __syncthreads();
  bool valid = true;
  for (int t = 0; t < scene.types; ++t) {
    const auto &robot = scene.robot[t];
    for (int k = 0; k < robot.copies; ++k) {
      const auto i = std::size_t(k) * scene.worlds + w;
      if (!robot.coupled[i]) {
        continue;
      }
      const auto &local = robot.ws.reports[i];
      const int m = local.rows - robot.joint_rows;
      if (local.status || (robot.joint_rows && !local.eliminated_joints) ||
          m != width * robot.counts[i]) {
        valid = false;
        continue;
      }
      const auto part = reduced(robot, i);
      const int *slots = robot.slots + i * robot.capacity;
      const auto place = [&](int r) { return width * slots[r / width] + r % width; };
      for (int e = lane; e < part.m * part.m; e += lanes) {
        const int r = e / part.m, c = e % part.m;
        h[std::size_t(place(r)) * stride + place(c)] += part.entry(r, c);
      }
      for (int r = lane; r < part.m; r += lanes) {
        scene.ws.rhs[base + place(r)] += part.rhs(r);
      }
      __syncthreads();
    }
  }
  for (int r = lane; r < n; r += lanes) {
    const int first = r / width * width;
    double d = 0;
    for (int j = first; j < first + width; ++j) {
      d = fmax(d, h[std::size_t(j) * stride + j]);
    }
    scene.ws.scale[base + r] = d > 0 ? 1 / sqrt(d) : 1;
    valid &= finite(d);
  }
  __syncthreads();
  const double *s = scene.ws.scale + base;
  // The two triangles agree only to rounding. Use one for both.
  for (int e = lane; e < n * n; e += lanes) {
    const int r = e / n, c = e % n;
    if (r >= c) {
      const double v = h[std::size_t(r) * stride + c] * s[r] * s[c];
      h[std::size_t(r) * stride + c] = h[std::size_t(c) * stride + r] = v;
      valid &= finite(v);
    }
  }
  for (int r = lane; r < n; r += lanes) {
    scene.ws.rhs[base + r] *= s[r];
  }
  if (!__syncthreads_and(valid) && !lane) {
    report.status = 2;
    atomicExch(failure, w + 1);
  }
}

// Return each robot's share of the impulses. Its recovery then checks its
// own equations. Move the other robots' speed at each point into its right
// hand side so that the cone test there sees the complete relative motion.
__global__ void scatter(SceneView scene) {
  const int w = blockIdx.x, lane = threadIdx.x;
  const auto &report = scene.ws.reports[w];
  if (!scene.counts[w] || report.status) {
    return;
  }
  __shared__ double total[max_constraint_rows];
  const int stride = scene.ws.stride, n = report.rows;
  const int width = report.cones ? 3 : 1;
  const auto base = std::size_t(w) * stride;
  const double *h = scene.ws.matrix + base * stride;
  const double *s = scene.ws.scale + base, *x = report.impulses;
  for (int r = lane; r < n; r += lanes) {
    double v = -scene.ws.rhs[base + r];
    for (int c = 0; c < n; ++c) {
      v += h[std::size_t(r) * stride + c] * x[c] / s[c];
    }
    total[r] = v / s[r];
  }
  __syncthreads();
  for (int t = 0; t < scene.types; ++t) {
    const auto &robot = scene.robot[t];
    for (int k = 0; k < robot.copies; ++k) {
      const auto i = std::size_t(k) * scene.worlds + w;
      if (!robot.coupled[i]) {
        continue;
      }
      const auto part = reduced(robot, i);
      const int *slots = robot.slots + i * robot.capacity;
      const auto place = [&](int r) { return width * slots[r / width] + r % width; };
      auto &local = robot.ws.reports[i];
      const auto row = i * robot.ws.stride + robot.joint_rows;
      for (int r = lane; r < part.m; r += lanes) {
        const double impulse = x[place(r)];
        if (robot.joint_rows) {
          double own = -part.rhs(r);
          for (int c = 0; c < part.m; ++c) {
            own += part.entry(r, c) * x[place(c)];
          }
          robot.ws.rhs[row + r] -= (total[place(r)] - own) * part.scale[r];
        }
        robot.ws.impulses[row + r] = impulse;
        local.impulses[robot.joint_rows + r] = impulse;
      }
      if (!lane) {
        local.iterations = report.iterations;
        local.penalty = report.penalty;
        local.primal_error = report.primal_error;
        local.dual_error = report.dual_error;
        local.feasibility_error = report.feasibility_error;
        local.complementarity_error = report.complementarity_error;
        local.friction_error = report.friction_error;
        local.accepted_fallback = report.accepted_fallback;
      }
    }
  }
}

#include "rapide/gpu/scene_solve.cuh"

} // namespace

void split_contacts(const SceneView &scene, DeviceContactBatch input,
                    int *failure, int *coupled, cudaStream_t stream) {
  split<<<(scene.worlds + 127) / 128, 128, 0, stream>>>(scene, input, failure,
                                                        coupled);
}

void gather_scene(const SceneView &scene, ContactSolverOptions options,
                  int *failure, cudaStream_t stream) {
  gather<<<scene.worlds, lanes, 0, stream>>>(scene, options, failure);
}

cudaError_t solve_scene(const SceneView &scene, ContactSolverOptions options,
                        cudaStream_t stream) {
  if (options.friction_model != ContactFrictionModel::Coulomb) {
    return cudaSuccess;
  }
  LinkedBounds tight, full;
  int loose = 0;
  for (int t = 0; t < scene.types; ++t) {
    const auto &r = scene.robot[t];
    // Servo rows are compliant, so they take away no freedom.
    const int freedoms = 6 * r.moving - r.joint_rows + r.joints;
    const int rank = std::min({max_part_rank, 3 * r.capacity, freedoms});
    full.leaf = std::max(full.leaf, rank);
    loose += r.moving == 1 ? r.copies * std::min(6, rank) : 0;
  }
  const int typical = 20;
  // Robots on their feet use far fewer columns than they have freedoms.
  full.joint = max_part_rank;
  tight.leaf = std::min(full.leaf, typical);
  tight.joint = loose ? std::min(loose, max_part_rank) : full.leaf;
  int device = 0, limit = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  for (const auto &bound : {tight, full}) {
    const LinkedLayout layout(3 * scene.capacity, scene.robots, bound);
    if (layout.bytes + 1024 > limit) {
      break;
    }
    const auto launch = [&](auto kernel) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, layout.bytes);
      kernel<<<scene.worlds, 32 * scene.robots, layout.bytes, stream>>>(scene, options, layout);
    };
    const int threads = std::max(256, 32 * scene.robots);
    if (threads <= 256) {
      launch(solve_linked<256>);
    } else if (threads <= 512) {
      launch(solve_linked<512>);
    } else {
      launch(solve_linked<1024>);
    }
  }
  return cudaGetLastError();
}

void scatter_scene(const SceneView &scene, cudaStream_t stream) {
  scatter<<<scene.worlds, lanes, 0, stream>>>(scene);
}
} // namespace rapide::gpu::detail
