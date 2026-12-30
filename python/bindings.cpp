// The Python wrapper owns CUDA tensors. No libtorch dependency or borrowed
// pointers survive a call. BatchSimulator synchronizes each public operation.
#include "examples/models/feet.hpp"
#include "examples/models/policy.hpp"
#include "rapide/collision/newton/batch.hpp"
#include "rapide/collision/sphere.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace rapide;
using collision::Sphere;
namespace newton = rapide::collision::newton;

namespace {
// Keep Python's reusable robot description separate from the solver's dynamics.
struct PythonModel {
  Model dynamics;
  std::vector<JointDrive> drives;
  std::vector<Sphere> spheres;
};

gpu::JointSolverOptions solver_options(bool maximal, bool fp32, double tolerance) {
  gpu::JointSolverOptions config;
  if (!maximal) {
    config.solver = fp32 ? gpu::JointSolver::ArticulatedFP32 : gpu::JointSolver::Articulated;
  }
  config.velocity_tolerance = tolerance;
  config.baumgarte_factor = .2;
  return config;
}

std::span<float> buffer(const py::object &tensor) {
  if (!tensor.attr("is_contiguous")().cast<bool>() ||
      tensor.attr("element_size")().cast<int>() != sizeof(float)) {
    throw std::invalid_argument("Expected a contiguous FP32 buffer");
  }
  const auto ptr = tensor.attr("data_ptr")().cast<std::uintptr_t>();
  return {reinterpret_cast<float *>(ptr), tensor.attr("numel")().cast<std::size_t>()};
}

struct Batch {
  gpu::BatchSimulator sim;
  std::unique_ptr<newton::BatchContacts> ground;
  std::vector<JointDrive> drives;
  double dt, tolerance;
  int device_id;
  bool maximal;
  bool use_cuda_graphs;
  gpu::ContactPrecision contact_precision;
  // Maximal drive rows use the contact solve even in a scene with no geometry.
  // Counts and status are read-only, so one zero buffer suffices for both.
  std::unique_ptr<int, decltype(&cudaFree)> empty_contacts{nullptr, cudaFree};

  static gpu::ContactPrecision parse_precision(const std::string &mode) {
    if (mode == "auto") return gpu::ContactPrecision::Auto;
    if (mode == "fp64") return gpu::ContactPrecision::FP64;
    if (mode == "mixed") return gpu::ContactPrecision::Mixed;
    throw std::invalid_argument(
        "The maximal solver supports precision='auto', 'fp64', or 'mixed'");
  }

  Batch(const PythonModel &model, int count, int device, double timestep,
        const std::vector<JointDrive> &motors,
        const std::vector<Sphere> &spheres, double margin, double friction,
        bool is_maximal, bool fp32, double tol,
        const std::string &precision_mode = "auto", bool cuda_graphs = true)
      : sim(model.dynamics, count, device, solver_options(is_maximal, fp32, tol)),
        drives(motors), dt(timestep), tolerance(tol), device_id(device),
        maximal(is_maximal), use_cuda_graphs(cuda_graphs),
        contact_precision(is_maximal ? parse_precision(precision_mode)
                                     : gpu::ContactPrecision::Auto) {
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(margin) || margin < 0 ||
        !std::isfinite(friction) || friction < 0) {
      throw std::invalid_argument("Invalid timestep, margin or friction");
    }
    if (!drives.empty()) sim.set_joint_drives(drives);
    ground = newton::ground_contacts(sim, spheres, margin, friction);
    if (maximal && !ground && !drives.empty()) {
      int *zeros = nullptr;
      const auto bytes = count * sizeof(int);
      if (const auto error = cudaMalloc(reinterpret_cast<void **>(&zeros), bytes); error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
      }
      empty_contacts.reset(zeros);
      if (const auto error = cudaMemset(zeros, 0, bytes); error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
      }
      if (const auto error = cudaStreamSynchronize(nullptr); error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
      }
    }
  }

  ~Batch() {
    // Python can drop the last reference outside torch.cuda.device().
    int previous;
    if ((ground || empty_contacts) && cudaGetDevice(&previous) == cudaSuccess &&
        previous != device_id && cudaSetDevice(device_id) == cudaSuccess) {
      ground.reset();
      empty_contacts.reset();
      cudaSetDevice(previous);
    }
  }

  void reset() {
    sim.set_states(std::vector<State>(sim.world_count(), sim.model().initial_state));
    if (!drives.empty()) {
      std::vector<double> targets;
      targets.reserve(sim.world_count() * drives.size());
      for (std::size_t i = 0; i < sim.world_count(); ++i) {
        for (const auto &drive : drives) targets.push_back(drive.target);
      }
      sim.set_joint_targets(targets);
    }
  }

  void observe(const py::object &bodies, const py::object &joints, std::uintptr_t stream) {
    sim.observe_device(buffer(bodies), buffer(joints), reinterpret_cast<cudaStream_t>(stream));
  }

  void targets(const py::object &values, std::uintptr_t stream) {
    sim.set_joint_targets_device(buffer(values), reinterpret_cast<cudaStream_t>(stream));
  }

  void step(int substeps) {
    gpu::ContactSolverOptions opts;
    opts.tolerance = tolerance;
    opts.impulse_tolerance = tolerance;
    opts.precision = contact_precision;
    opts.mixed_elimination = contact_precision != gpu::ContactPrecision::FP64;
    opts.joint_baumgarte = opts.contact_baumgarte = .2;
    if (maximal && ground) {
      sim.step_with_contacts_stream(
          dt, substeps,
          [&](cudaStream_t stream) { return ground->detect_async(stream); },
          opts, {0, 0, -9.81}, use_cuda_graphs, /*sync_each_step=*/false);
      return;
    }
    if (maximal && empty_contacts) {
      const auto *zeros = empty_contacts.get();
      sim.step_with_contacts_stream(
          dt, substeps,
          [zeros](cudaStream_t) {
            return gpu::DeviceContactBatch{nullptr, zeros, zeros, 0};
          },
          opts, {0, 0, -9.81}, use_cuda_graphs, /*sync_each_step=*/false);
      return;
    }
    for (int i = 0; i < substeps; ++i) {
      if (ground) {
        sim.step_with_contacts(dt, ground->detect(), opts);
      } else {
        sim.step(dt);
      }
    }
  }
};

// Stand the bundled robot on the plane, matching the C++ policy example.
PythonModel anymal(const std::filesystem::path &assets) {
  using Walk = examples::AnymalWalk;
  auto model = examples::robot_model("anymal_c", assets);
  auto feet = examples::robot_feet("anymal_c", assets);
  if (model.joints.size() != Walk::stance.size()) {
    throw std::runtime_error("ANYmal C joint count does not match the standing pose");
  }
  auto &start = model.initial_state;
  start = examples::posed(model, Walk::stance);
  double lowest = std::numeric_limits<double>::infinity();
  for (const auto &f : feet.spheres) {
    lowest = std::min(lowest, world_point(model, start, f.body, f.center).z() - f.radius);
  }
  for (std::size_t i = 1; i < start.bodies.size(); ++i) {
    start.bodies[i].pose.position.z() -= lowest;
  }
  std::vector<JointDrive> drives;
  for (int j = 0; j < Walk::joints; ++j) {
    drives.push_back({j, Walk::stiffness, Walk::damping, Walk::stance[j], 0, Walk::armature});
  }
  return {std::move(model), std::move(drives), std::move(feet.spheres)};
}
} // namespace

PYBIND11_MODULE(_rapide_cuda, m) {
  py::class_<Pose>(m, "Pose")
      .def(py::init([](const Vec3 &xyz, const std::array<double, 4> &q) {
             Pose pose{xyz, Eigen::Quaterniond(q[3], q[0], q[1], q[2])};
             validate_pose(pose);
             return pose;
           }), "position"_a = Vec3::Zero().eval(),
           "xyzw"_a = std::array<double, 4>{0, 0, 0, 1});
  py::enum_<JointType>(m, "JointType")
      .value("REVOLUTE", JointType::Revolute)
      .value("PRISMATIC", JointType::Prismatic)
      .value("FIXED", JointType::Fixed);
  py::class_<JointDrive>(m, "Drive")
      .def(py::init([](int joint, double kp, double kd, double target, double armature) {
             return JointDrive{joint, kp, kd, target, 0, armature};
           }), "joint"_a, "kp"_a, "kd"_a, "target"_a = 0., "armature"_a = 0.)
      .def_readonly("joint", &JointDrive::joint)
      .def_readonly("kp", &JointDrive::stiffness)
      .def_readonly("kd", &JointDrive::damping)
      .def_readonly("target", &JointDrive::target)
      .def_readonly("armature", &JointDrive::armature);
  py::class_<Sphere>(m, "Sphere")
      .def(py::init<BodyId, Vec3, double>(), "body"_a, "center"_a, "radius"_a)
      .def_readonly("body", &Sphere::body)
      .def_readonly("center", &Sphere::center)
      .def_readonly("radius", &Sphere::radius);
  py::class_<PythonModel>(m, "Model")
      .def_readonly("drives", &PythonModel::drives)
      .def_readonly("spheres", &PythonModel::spheres)
      .def_property_readonly("body_count", [](const PythonModel &m) { return m.dynamics.bodies.size(); })
      .def_property_readonly("joint_count", [](const PythonModel &m) { return m.dynamics.joints.size(); })
      .def_property_readonly("body_names", [](const PythonModel &m) {
        std::vector<std::string> names;
        for (const auto &b : m.dynamics.bodies) names.push_back(b.name);
        return names;
      });
  py::class_<ModelBuilder>(m, "ModelBuilder")
      .def(py::init<>())
      .def("add_body", &ModelBuilder::add_body, "name"_a, "mass"_a, "inertia"_a,
           "pose"_a = Pose{}, "com"_a = Vec3::Zero().eval())
      .def("add_static", &ModelBuilder::add_static, "name"_a, "pose"_a = Pose{})
      .def("add_joint", &ModelBuilder::add_joint, "kind"_a, "a"_a, "b"_a,
           "frame_a"_a = Pose{}, "frame_b"_a = Pose{})
      .def("build", [](const ModelBuilder &builder, std::vector<JointDrive> drives,
                       std::vector<Sphere> spheres) {
        return PythonModel{builder.build(), std::move(drives), std::move(spheres)};
      }, py::kw_only(), "drives"_a = py::tuple(), "spheres"_a = py::tuple());
  m.def("_anymal_c", &anymal);
  py::class_<Batch>(m, "_Batch")
      .def(py::init<const PythonModel &, int, int, double, const std::vector<JointDrive> &,
                    const std::vector<Sphere> &, double, double, bool, bool, double,
                    const std::string &, bool>(),
           py::arg("model"), py::arg("count"), py::arg("device"), py::arg("dt"),
           py::arg("drives"), py::arg("spheres"), py::arg("margin"), py::arg("friction"),
           py::arg("maximal"), py::arg("fp32"), py::arg("tol"),
           py::arg("precision") = "auto", py::arg("use_cuda_graphs") = true)
      .def("observe", &Batch::observe)
      .def("targets", &Batch::targets)
      .def("reset", &Batch::reset)
      .def("step", &Batch::step);
}
