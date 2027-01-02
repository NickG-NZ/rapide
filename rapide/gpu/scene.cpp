#include "rapide/gpu/scene.hpp"
#include "rapide/gpu/scene_exact.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cuda_runtime_api.h>
#include <string>
#include <utility>

namespace rapide::gpu {
namespace {
void check(cudaError_t error, const char *operation) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
  }
}

class DeviceScope {
public:
  explicit DeviceScope(int device) {
    check(cudaGetDevice(&previous_), "cudaGetDevice");
    check(cudaSetDevice(device), "cudaSetDevice");
  }
  ~DeviceScope() { cudaSetDevice(previous_); }

private:
  int previous_ = 0;
};

// Device buffers that share one lifetime.
class Buffers {
public:
  Buffers() = default;
  Buffers(const Buffers &) = delete;
  Buffers &operator=(const Buffers &) = delete;
  ~Buffers() { clear(); }

  template <class T> T *zeros(std::size_t count) {
    const auto size = detail::checked_product(std::max<std::size_t>(count, 1), sizeof(T));
    void *out = nullptr;
    check(cudaMalloc(&out, size), "Allocate scene memory");
    blocks_.push_back(out);
    bytes_ += size;
    check(cudaMemset(out, 0, size), "Clear scene memory");
    return static_cast<T *>(out);
  }
  template <class T> T *copy(const std::vector<T> &host) {
    T *out = zeros<T>(host.size());
    if (!host.empty()) {
      check(cudaMemcpy(out, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
            "Upload scene plan");
    }
    return out;
  }
  void clear() noexcept {
    for (void *p : blocks_) {
      cudaFree(p);
    }
    blocks_.clear();
    bytes_ = 0;
  }
  std::size_t bytes() const { return bytes_; }

private:
  std::vector<void *> blocks_;
  std::size_t bytes_ = 0;
};
} // namespace

struct SceneSimulator::Impl {
  using Status = detail::SceneStatus;
  struct Type {
    SceneRobot robot;
    std::vector<JointDrive> drives;
    std::size_t entries = 0, bodies = 0;
    double *forces = nullptr, *targets = nullptr;
    std::unique_ptr<Buffers> fixed = std::make_unique<Buffers>(); // states and contacts
    std::unique_ptr<Buffers> joints = std::make_unique<Buffers>(); // depends on the drives
  };
  struct Exact {
    std::unique_ptr<ExactScene> scene;
    Buffers buffers;
    std::size_t worlds = 0;
    int capacity = 0;
    int *list = nullptr, *counts = nullptr, *status = nullptr;
    DeviceContact *contacts = nullptr;
  };

  int device, body_count = 1, exact_count = 0;
  std::size_t worlds;
  std::vector<Type> types;
  detail::FastScene fast;
  Buffers shared;
  std::unique_ptr<Buffers> contacts = std::make_unique<Buffers>();
  std::unique_ptr<Exact> exact;
  cudaStream_t stream = nullptr;
  bool history = false, continuous = false;

  Impl(std::vector<SceneRobot> robots, std::size_t count, int id) : device(id), worlds(count) {
    if (robots.empty() || robots.size() > detail::max_robot_types || !count ||
        count > INT_MAX / 32) {
      throw std::invalid_argument("A scene needs 1 to 8 robot types and at least one world");
    }
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (device < 0 || device >= devices) {
      throw std::invalid_argument("CUDA device index is unavailable");
    }
    fast.types = int(robots.size());
    fast.worlds = int(count);
    DeviceScope scope(device);
    for (auto &robot : robots) {
      const auto &m = robot.model;
      if (robot.copies < 1 || robot.contacts < 1 || m.bodies.size() < 2) {
        throw std::invalid_argument("Invalid scene robot");
      }
      for (std::size_t b = 0; b < m.bodies.size(); ++b) {
        if (m.bodies[b].dynamic() != (b > 0)) {
          throw std::invalid_argument("Scene robots need body 0 as their only fixed body");
        }
      }
      auto &r = fast.robot[types.size()];
      Type t;
      t.entries = detail::checked_product(count, robot.copies);
      t.bodies = m.bodies.size();
      r.copies = robot.copies;
      r.moving = int(t.bodies) - 1;
      r.first_body = body_count;
      r.first_robot = fast.robots;
      r.capacity = 2 * robot.contacts;
      r.touch = std::min({r.moving, r.capacity, detail::max_touched});
      body_count += r.copies * r.moving;
      fast.robots += r.copies;
      if (fast.robots > detail::max_scene_robots) {
        throw std::invalid_argument("A scene holds at most 32 robots and objects");
      }
      const auto states = detail::checked_product(t.entries, t.bodies);
      const std::vector<State> initial(t.entries, m.initial_state);
      auto &b = *t.fixed;
      r.bodies = b.copy(detail::pack_model(m));
      r.state = b.copy(detail::pack_states(m, initial));
      r.next = b.zeros<double>(states * detail::state_fields);
      r.forces = t.forces = b.zeros<double>(states * detail::force_fields);
      r.reports = b.zeros<ContactSolveReport>(t.entries);
      r.free = b.zeros<double>(6 * states);
      r.twist = b.zeros<double>(6 * states);
      r.error = b.zeros<double>(t.entries);
      r.changed = b.zeros<int>(t.entries);
      r.sides = b.zeros<int>(t.entries * r.capacity);
      r.side_count = b.zeros<int>(t.entries);
      r.touched = b.zeros<int>(t.entries * r.touch);
      r.touched_count = b.zeros<int>(t.entries);
      r.response = b.zeros<float>(t.entries * 36 * r.touch * r.touch);
      t.robot = std::move(robot);
      types.push_back(std::move(t));
      plan(int(types.size()) - 1);
    }
    fast.counts = shared.zeros<int>(count);
    fast.pending = shared.zeros<int>(count);
    fast.exact = shared.zeros<int>(count);
    fast.sweeps = shared.zeros<int>(count);
    fast.reports = shared.zeros<ContactSolveReport>(count);
    fast.status = shared.zeros<Status>(1);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Create scene stream");
  }

  ~Impl() {
    if (stream) {
      cudaStreamDestroy(stream);
    }
  }

  void plan(int type) {
    auto &t = types[type];
    auto &r = fast.robot[type];
    const auto p = detail::plan_blocks(t.robot.model, t.drives);
    auto next = std::make_unique<Buffers>();
    auto &b = *next;
    detail::BlockView v;
    v.rows = b.copy(p.rows);
    v.gains = b.copy(p.gains);
    v.gain_of_row = b.copy(p.gain_of_row);
    v.joint_of_row = b.copy(p.joint_of_row);
    v.joints = b.copy(p.joints);
    v.levels = b.copy(p.levels);
    v.row_order = b.copy(p.row_order);
    v.factor_rows = b.copy(p.factor_rows);
    v.factor_terms = b.copy(p.factor_terms);
    v.matrix_rows = b.copy(p.matrix_rows);
    v.couplings = b.copy(p.couplings);
    v.path_begin = b.copy(p.path_begin);
    v.path = b.copy(p.path);
    v.place = b.copy(p.place);
    v.path_rows = b.copy(p.path_rows);
    v.incident_begin = b.copy(p.incident_begin);
    v.incident = b.copy(p.incident);
    v.row_count = int(p.rows.size());
    v.joint_count = int(p.joints.size());
    v.level_count = int(p.levels.size());
    v.matrix_count = int(p.matrix_rows.size());
    v.size = p.size;
    v.longest = p.longest;
    v.loops = p.loops;
    v.drive_count = int(t.drives.size());
    for (const auto &g : p.gains) {
      v.bounded |= std::isfinite(g.limit);
    }
    const auto rows = detail::checked_product(t.entries, v.row_count);
    r.plan = v;
    r.jacobian = b.zeros<double>(9 * rows);
    r.bias = b.zeros<double>(rows);
    r.softness = b.zeros<double>(rows);
    r.impulse = b.zeros<double>(rows);
    r.scale = b.zeros<float>(rows);
    r.factor = b.zeros<float>(detail::checked_product(t.entries, v.size));
    r.clamp = v.bounded ? b.zeros<signed char>(rows) : nullptr;
    std::vector<double> targets;
    for (const auto &d : t.drives) {
      targets.insert(targets.end(), t.entries, d.target);
    }
    r.targets = t.targets = b.copy(targets);
    t.joints = std::move(next);
  }

  void reserve(int capacity) {
    if (fast.capacity >= std::max(1, capacity)) {
      return;
    }
    fast.capacity = std::max(1, capacity);
    auto next = std::make_unique<Buffers>();
    const auto points = detail::checked_product(worlds, fast.capacity);
    fast.impulse = next->zeros<double>(3 * points);
    fast.sides = next->zeros<detail::TouchSide>(2 * points);
    fast.keys = next->zeros<detail::ContactKey>(points);
    contacts = std::move(next);
    history = false;
  }

  Status status() {
    Status out{};
    check(cudaMemcpyAsync(&out, fast.status, sizeof(out), cudaMemcpyDeviceToHost, stream),
          "Read scene status");
    check(cudaStreamSynchronize(stream), "Finish scene solve");
    return out;
  }

  void prepare_exact(std::size_t size, int points) {
    if (exact && exact->worlds >= size && exact->capacity == fast.capacity) {
      return;
    }
    exact.reset();
    auto next = std::make_unique<Exact>();
    std::vector<SceneRobot> robots;
    for (const auto &t : types) {
      robots.push_back(t.robot);
    }
    next->scene = std::make_unique<ExactScene>(std::move(robots), size, points, device);
    for (int t = 0; t < fast.types; ++t) {
      if (!types[t].drives.empty()) {
        next->scene->set_drives(t, types[t].drives);
      }
    }
    next->worlds = size;
    next->capacity = fast.capacity;
    next->list = next->buffers.zeros<int>(size);
    next->counts = next->buffers.zeros<int>(size);
    next->status = next->buffers.zeros<int>(size);
    next->contacts = next->buffers.zeros<DeviceContact>(
        detail::checked_product(size, fast.capacity));
    exact = std::move(next);
  }

  void solve_exactly(const std::vector<int> &list, bool all, double dt,
                     ContactSolverOptions options) {
    // A group this small rarely needs more than one pass and keeps the
    // dense workspace out of the way of the fast one.
    const std::size_t group = all ? worlds : std::min<std::size_t>(worlds, 128);
    try {
      // The dense solver may stop at fewer linked contacts than there is
      // room for. Only the worlds in hand must fit.
      const int points = std::clamp(fast.capacity, 1, max_constraint_rows / 3);
      prepare_exact(group, points);
      if (!all || !continuous) {
        exact->scene->forget();
        options.warm_start = false;
      }
      const int size = int(exact->worlds);
      std::vector<detail::ExactPart> parts(fast.types);
      const auto locate = [&] {
        for (int t = 0; t < fast.types; ++t) {
          parts[t] = exact->scene->part(t);
        }
      };
      for (std::size_t first = 0; first < list.size(); first += size) {
        const int used = int(std::min<std::size_t>(size, list.size() - first));
        check(cudaMemcpyAsync(exact->list, list.data() + first, used * sizeof(int),
                              cudaMemcpyHostToDevice, stream), "Upload exact worlds");
        locate();
        detail::fast_export(fast, exact->list, used, size, parts.data(), exact->contacts,
                            exact->counts, exact->status, stream);
        check(cudaGetLastError(), "Copy worlds to the exact solver");
        check(cudaStreamSynchronize(stream), "Copy worlds to the exact solver");
        exact->scene->step(dt, {exact->contacts, exact->counts, exact->status, fast.capacity},
                           options, fast.gravity);
        locate();
        detail::fast_import(fast, exact->list, used, size, parts.data(), stream);
      }
    } catch (const std::exception &e) {
      throw std::runtime_error("Scene step was not committed: world " +
                               std::to_string(list.front()) + (list.size() > 1 ? " or later" : "") +
                               " needs the exact solver: " + e.what());
    }
  }

  void step(double dt, DeviceContactBatch input, const ContactSolverOptions &options,
            const Vec3 &gravity, bool again = false) {
    if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite() || input.capacity < 0 ||
        !(options.tolerance > 0) || !std::isfinite(options.tolerance)) {
      throw std::invalid_argument("Invalid scene step");
    }
    DeviceScope scope(device);
    const auto on_device = [&](const void *p) {
      cudaPointerAttributes a{};
      if (!p || cudaPointerGetAttributes(&a, p) != cudaSuccess ||
          a.type != cudaMemoryTypeDevice || a.device != device) {
        throw std::invalid_argument("Scene contacts must be on the simulator's CUDA device");
      }
    };
    on_device(input.counts);
    on_device(input.status);
    if (input.capacity) {
      on_device(input.contacts);
    }
    reserve(input.capacity);
    fast.input = input;
    fast.gravity = detail::pack_vector(gravity);
    fast.dt = dt;
    fast.warm = history && options.warm_start;
    const bool all = options.precision == ContactPrecision::FP64 || options.tolerance < 1e-6 ||
                     options.friction_model != ContactFrictionModel::Coulomb;
    check(cudaMemsetAsync(fast.status, 0, sizeof(Status), stream), "Clear scene status");
    detail::fast_sort(fast, stream);
    auto result = status();
    // Short first, since most worlds are done long before. Smaller steps
    // are slower but settle worlds in which friction makes full ones cycle.
    struct Pass {
      int sweeps;
      float relax;
      detail::FastPass judge;
    };
    using enum detail::FastPass;
    constexpr Pass plan[]{{64, 1, Retry}, {128, .3f, Retry}, {256, .15f, Settle}, {256, .3f, Hold}};
    constexpr int passes = std::size(plan);
    for (int pass = 0; !all && !result.invalid && pass < passes; ++pass) {
      if (!pass || result.changed || plan[pass].judge == Hold) {
        detail::fast_joints(fast, options, stream);
        detail::fast_settle(fast, options, false, stream);
        detail::fast_respond(fast, result.size, stream);
      }
      check(cudaMemsetAsync(&fast.status->pending, 0, 2 * sizeof(int), stream), "Clear pass");
      // A body wedged between surfaces it penetrates can't leave all of them
      // at the requested rate. No impulses solve that. Squeeze it a little,
      // so that friction can grip, then hold it in place.
      auto wanted = options;
      if (plan[pass].judge == Hold) {
        constexpr int squeeze = 4;
        detail::fast_sweep(fast, options, squeeze, 1, result.size, stream);
        detail::fast_settle(fast, options, true, stream);
        wanted.contact_baumgarte = 0;
      }
      detail::fast_sweep(fast, wanted, plan[pass].sweeps, plan[pass].relax, result.size,
                         stream);
      detail::fast_settle(fast, options, true, stream);
      detail::fast_judge(fast, wanted, plan[pass].judge, stream);
      check(cudaGetLastError(), "Launch scene solve");
      result = status();
      if (!result.pending || result.invalid) {
        break;
      }
    }
    if (result.invalid) {
      throw std::runtime_error("Invalid scene contacts: world=" + std::to_string(result.invalid - 1));
    }
    std::vector<int> list;
    if (all) {
      list.resize(worlds);
      for (std::size_t w = 0; w < worlds; ++w) {
        list[w] = int(w);
      }
    } else {
      detail::fast_finish(fast, stream);
      if (result.exact) {
        std::vector<int> wait(worlds);
        check(cudaMemcpyAsync(wait.data(), fast.exact, worlds * sizeof(int),
                              cudaMemcpyDeviceToHost, stream), "Read exact worlds");
        check(cudaStreamSynchronize(stream), "Read exact worlds");
        for (std::size_t w = 0; w < worlds; ++w) {
          if (wait[w]) {
            list.push_back(int(w));
          }
        }
      }
    }
    if (!list.empty()) {
      try {
        solve_exactly(list, all, dt, options);
      } catch (const std::runtime_error &) {
        if (all || again) {
          throw;
        }
        // Worlds stay with the exact solver for a while. The fast one may
        // do better by now.
        check(cudaMemset(fast.exact, 0, worlds * sizeof(int)), "Clear exact worlds");
        return step(dt, input, options, gravity, true);
      }
    }
    check(cudaGetLastError(), "Launch scene step");
    check(cudaStreamSynchronize(stream), "Finish scene step");
    for (int t = 0; t < fast.types; ++t) {
      auto &r = fast.robot[t];
      auto *last = const_cast<double *>(r.state);
      r.state = r.next;
      r.next = last;
    }
    exact_count = int(list.size());
    history = true;
    continuous = all;
  }

  Type &type(int t) { return types.at(t); }

  void upload(double *to, const std::vector<double> &from) {
    DeviceScope scope(device);
    if (!from.empty()) {
      check(cudaMemcpy(to, from.data(), from.size() * sizeof(double), cudaMemcpyHostToDevice),
            "Upload scene data");
    }
  }
};

SceneSimulator::SceneSimulator(std::vector<SceneRobot> robots, std::size_t worlds, int device)
    : impl_(std::make_unique<Impl>(std::move(robots), worlds, device)) {}

SceneSimulator::~SceneSimulator() = default;

ContactSolverOptions SceneSimulator::default_options() {
  ContactSolverOptions options;
  options.tolerance = options.impulse_tolerance = 1e-4;
  return options;
}

std::size_t SceneSimulator::world_count() const { return impl_->worlds; }

int SceneSimulator::body_count() const { return impl_->body_count; }

int SceneSimulator::body(int type, int copy, int body) const {
  const auto &t = impl_->type(type);
  const auto &r = impl_->fast.robot[type];
  if (copy < 0 || copy >= r.copies || body < 0 || body >= int(t.bodies)) {
    throw std::out_of_range("Invalid scene body");
  }
  return body ? r.first_body + copy * r.moving + body - 1 : 0;
}

std::vector<State> SceneSimulator::states(int type) const {
  const auto &t = impl_->type(type);
  DeviceScope scope(impl_->device);
  std::vector<double> data(t.entries * t.bodies * detail::state_fields);
  check(cudaMemcpy(data.data(), impl_->fast.robot[type].state, data.size() * sizeof(double),
                   cudaMemcpyDeviceToHost), "Download scene states");
  return detail::unpack_states(t.robot.model, t.entries, data);
}

void SceneSimulator::set_states(int type, std::span<const State> states) {
  const auto &t = impl_->type(type);
  if (states.size() != t.entries) {
    throw std::invalid_argument("Expected one state per copy and world");
  }
  impl_->upload(const_cast<double *>(impl_->fast.robot[type].state),
                detail::pack_states(t.robot.model, states));
  impl_->history = impl_->continuous = false;
  DeviceScope scope(impl_->device);
  const auto &r = impl_->fast.robot[type];
  check(cudaMemset(r.impulse, 0, t.entries * r.plan.row_count * sizeof(double)),
        "Clear joint impulses");
  check(cudaMemset(impl_->fast.exact, 0, impl_->worlds * sizeof(int)), "Clear exact worlds");
}

void SceneSimulator::set_forces(int type, std::span<const Forces> forces) {
  const auto &t = impl_->type(type);
  if (forces.size() != t.entries) {
    throw std::invalid_argument("Expected one set of forces per copy and world");
  }
  impl_->upload(t.forces, detail::pack_forces(t.robot.model, forces));
}

void SceneSimulator::set_joint_drives(int type, std::span<const JointDrive> drives) {
  auto &t = impl_->type(type);
  DeviceScope scope(impl_->device);
  auto last = std::exchange(t.drives, {drives.begin(), drives.end()});
  try {
    impl_->plan(type);
  } catch (...) {
    t.drives = std::move(last);
    throw;
  }
  impl_->exact.reset();
}

void SceneSimulator::set_joint_targets(int type, std::span<const double> targets) {
  const auto &t = impl_->type(type);
  const auto count = t.drives.size();
  if (!count || targets.size() != count * t.entries) {
    throw std::invalid_argument("Expected one target per drive, copy and world");
  }
  std::vector<double> packed(targets.size());
  for (std::size_t i = 0; i < t.entries; ++i) {
    for (std::size_t d = 0; d < count; ++d) {
      const double v = targets[i * count + d];
      if (!std::isfinite(v)) {
        throw std::invalid_argument("Nonfinite drive target");
      }
      packed[d * t.entries + i] = v;
    }
  }
  impl_->upload(t.targets, packed);
}

void SceneSimulator::copy_poses_to_device(double *destination, std::size_t entries) const {
  auto &p = *impl_;
  if (!destination || entries != 7 * p.worlds * p.body_count) {
    throw std::invalid_argument("Invalid scene pose buffer size");
  }
  DeviceScope scope(p.device);
  detail::fast_poses(p.fast, destination, p.body_count, p.stream);
  check(cudaGetLastError(), "Export scene poses");
  check(cudaStreamSynchronize(p.stream), "Finish scene poses");
}

void SceneSimulator::step(double dt, DeviceContactBatch contacts, ContactSolverOptions options,
                          const Vec3 &gravity) {
  impl_->step(dt, contacts, options, gravity);
}

int SceneSimulator::exact_worlds() const { return impl_->exact_count; }

std::vector<ContactSolveReport> SceneSimulator::contact_reports(int type) const {
  std::vector<ContactSolveReport> out(impl_->type(type).entries);
  DeviceScope scope(impl_->device);
  check(cudaMemcpy(out.data(), impl_->fast.robot[type].reports,
                   out.size() * sizeof(ContactSolveReport), cudaMemcpyDeviceToHost),
        "Download robot reports");
  return out;
}

std::vector<ContactSolveReport> SceneSimulator::world_reports() const {
  std::vector<ContactSolveReport> out(impl_->worlds);
  DeviceScope scope(impl_->device);
  check(cudaMemcpy(out.data(), impl_->fast.reports, out.size() * sizeof(ContactSolveReport),
                   cudaMemcpyDeviceToHost), "Download world reports");
  return out;
}

std::size_t SceneSimulator::workspace_bytes() const {
  const auto &p = *impl_;
  auto total = p.shared.bytes() + p.contacts->bytes();
  for (const auto &t : p.types) {
    total += t.fixed->bytes() + t.joints->bytes();
  }
  if (p.exact) {
    total += p.exact->buffers.bytes() + p.exact->scene->workspace_bytes();
  }
  return total;
}
} // namespace rapide::gpu
