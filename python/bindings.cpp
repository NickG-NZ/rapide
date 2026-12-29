// The Python wrapper owns CUDA tensors. No libtorch dependency or borrowed
// pointers survive a call. BatchSimulator synchronizes each public operation.
#include "examples/foot_ground.hpp"
#include "examples/models/policy.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace rapide;

namespace {
gpu::JointSolverOptions articulated(bool fp32, double tolerance) {
  gpu::JointSolverOptions config;
  config.solver = fp32 ? gpu::JointSolver::ArticulatedFP32 : gpu::JointSolver::Articulated;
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
  std::unique_ptr<examples::Ground> ground;
  std::vector<JointDrive> drives;
  double dt, tolerance;

  Batch(const Model &model, int count, int device, double timestep,
        const std::vector<JointDrive> &motors,
        const std::vector<examples::FootSphere> &spheres, double margin, double friction,
        bool fp32, double tol)
      : sim(model, count, device, articulated(fp32, tol)), drives(motors),
        dt(timestep), tolerance(tol) {
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(margin) || margin < 0 ||
        !std::isfinite(friction) || friction < 0) {
      throw std::invalid_argument("Invalid timestep, margin or friction");
    }
    if (!drives.empty()) sim.set_joint_drives(drives);
    if (!spheres.empty()) {
      for (const auto &s : spheres) {
        if (s.body <= 0 || !model.bodies.at(s.body).dynamic() ||
            !s.center.allFinite() || !std::isfinite(s.radius) || s.radius <= 0) {
          throw std::invalid_argument("Expected a positive-radius sphere on a dynamic body");
        }
      }
      ground = std::make_unique<examples::Ground>(model, examples::Feet{0, spheres}, count);
      ground->layout.margin = margin;
      ground->layout.friction = friction;
    }
  }

  void reset() {
    sim.set_states(std::vector<State>(sim.world_count(), sim.model().initial_state));
    if (!drives.empty()) sim.set_joint_drives(drives);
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
    opts.joint_baumgarte = opts.contact_baumgarte = .2;
    for (int i = 0; i < substeps; ++i) {
      if (ground) sim.step_with_contacts(dt, ground->detect(sim), opts);
      else sim.step(dt);
    }
  }
};

// Stand the bundled robot on the plane, matching the C++ policy example.
auto anymal(const std::filesystem::path &assets) {
  auto model = examples::robot_model("anymal_c", assets);
  auto feet = examples::robot_feet("anymal_c", assets);
  auto &start = model.initial_state;
  start = examples::posed(model, examples::AnymalWalk::stance);
  double lowest = std::numeric_limits<double>::infinity();
  for (const auto &f : feet.spheres) {
    lowest = std::min(lowest, world_point(model, start, f.body, f.center).z() - f.radius);
  }
  for (std::size_t i = 1; i < start.bodies.size(); ++i) {
    start.bodies[i].pose.position.z() -= lowest;
  }
  return std::make_pair(model, feet.spheres);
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
  py::class_<Model>(m, "Model")
      .def_property_readonly("body_count", [](const Model &m) { return m.bodies.size(); })
      .def_property_readonly("joint_count", [](const Model &m) { return m.joints.size(); })
      .def_property_readonly("body_names", [](const Model &m) {
        std::vector<std::string> names;
        for (const auto &b : m.bodies) names.push_back(b.name);
        return names;
      });
  py::class_<ModelBuilder>(m, "ModelBuilder")
      .def(py::init<>())
      .def("add_body", &ModelBuilder::add_body, "name"_a, "mass"_a, "inertia"_a,
           "pose"_a = Pose{}, "com"_a = Vec3::Zero().eval())
      .def("add_static", &ModelBuilder::add_static, "name"_a, "pose"_a = Pose{})
      .def("add_joint", &ModelBuilder::add_joint, "kind"_a, "a"_a, "b"_a,
           "frame_a"_a = Pose{}, "frame_b"_a = Pose{})
      .def("build", &ModelBuilder::build);
  py::class_<JointDrive>(m, "Drive")
      .def(py::init([](int joint, double kp, double kd, double target, double armature) {
             return JointDrive{joint, kp, kd, target, 0, armature};
           }), "joint"_a, "kp"_a, "kd"_a, "target"_a = 0., "armature"_a = 0.)
      .def_readonly("joint", &JointDrive::joint);
  py::class_<examples::FootSphere>(m, "Sphere")
      .def(py::init<BodyId, Vec3, double>(), "body"_a, "center"_a, "radius"_a);
  m.def("_anymal_c", &anymal);
  py::class_<Batch>(m, "_Batch")
      .def(py::init<const Model &, int, int, double, const std::vector<JointDrive> &,
                    const std::vector<examples::FootSphere> &, double, double, bool, double>())
      .def("observe", &Batch::observe)
      .def("targets", &Batch::targets)
      .def("reset", &Batch::reset)
      .def("step", &Batch::step);
}
