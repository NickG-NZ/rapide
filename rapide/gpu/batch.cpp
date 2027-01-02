#include "rapide/gpu/batch.hpp"
#include "rapide/gpu/articulated_kernels.hpp"
#include "rapide/gpu/articulated_plan.hpp"
#include "rapide/gpu/contact_kernels.hpp"
#include "rapide/gpu/control.hpp"
#include "rapide/gpu/kernels.hpp"
#include "rapide/gpu/matrix_free_contact.hpp"
#include "rapide/gpu/matrix_free_kernels.hpp"
#include "rapide/gpu/matrix_free_plan.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/gpu/scene_exact.hpp"
#include "rapide/gpu/scene_kernels.hpp"
#include "rapide/maximal/hinge_tree.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cusolverDn.h>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

// Kernels built for a model's hinge layout; see hinge_layout.hpp.
#define RAPIDE_HINGE_CALL(rows, function)                                      \
  ((rows) == 6 ? detail::hinge6::function : detail::hinge5::function)

namespace rapide::gpu {
namespace {
void check(cudaError_t error, const char *operation) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(error));
  }
}

void check(cusolverStatus_t status, const char *operation) {
  if (status != CUSOLVER_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuSOLVER status " +
                             std::to_string(static_cast<int>(status)));
  }
}

class DeviceScope {
public:
  explicit DeviceScope(int device) {
    check(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) {
      check(cudaSetDevice(device), "cudaSetDevice");
    }
  }

  ~DeviceScope() { cudaSetDevice(previous_); }

  DeviceScope(const DeviceScope &) = delete;
  DeviceScope &operator=(const DeviceScope &) = delete;

private:
  int previous_ = 0;
};

template <typename T>
void allocate(T *&out, std::size_t count, std::size_t &tracked_bytes) {
  const auto bytes = detail::checked_product(count, sizeof(T));
  check(cudaMalloc(reinterpret_cast<void **>(&out), bytes), "cudaMalloc");
  tracked_bytes += bytes;
}

void release_matrix_free(detail::MatrixFreeWorkspace &ws) {
  cudaFree(ws.joints);
  cudaFree(ws.body_offsets);
  cudaFree(ws.body_endpoints);
  cudaFree(ws.color_offsets);
  cudaFree(ws.color_joints);
  cudaFree(ws.jac_ang_a);
  cudaFree(ws.jac_ang_b);
  cudaFree(ws.jac_lin_b);
  cudaFree(ws.rhs);
  cudaFree(ws.diag_inv);
  cudaFree(ws.inv_blocks);
  cudaFree(ws.diag_inv_f);
  cudaFree(ws.inv_blocks_f);
  cudaFree(ws.work_f);
  cudaFree(ws.assembled_matrix);
  cudaFree(ws.impulses);
  cudaFree(ws.work);
  cudaFree(ws.dv_ang);
  cudaFree(ws.dv_lin);
  cudaFree(ws.reports);
  ws = {};
}

void release_matrix_free_contacts(detail::MatrixFreeContactWorkspace &ws) {
  cudaFree(ws.c_a);
  cudaFree(ws.c_b);
  cudaFree(ws.c_mu);
  cudaFree(ws.c_jac_ang_a);
  cudaFree(ws.c_jac_ang_b);
  cudaFree(ws.c_jac_lin_b);
  cudaFree(ws.c_blocks);
  cudaFree(ws.c_inv_blocks);
  cudaFree(ws.c_inv_blocks_f);
  cudaFree(ws.c_body_offsets);
  cudaFree(ws.c_body_cursor);
  cudaFree(ws.c_body_endpoints);
  cudaFree(ws.j_blocks);
  cudaFree(ws.j_inv_blocks);
  cudaFree(ws.j_inv_blocks_f);
  cudaFree(ws.rhs_phys);
  cudaFree(ws.rhs);
  cudaFree(ws.scale);
  cudaFree(ws.diag_h);
  cudaFree(ws.x);
  cudaFree(ws.z);
  cudaFree(ws.dual);
  cudaFree(ws.pcg_work);
  cudaFree(ws.pcg_work_f);
  cudaFree(ws.impulses);
  if (ws.owns_dv) {
    cudaFree(ws.dv_ang);
    cudaFree(ws.dv_lin);
  }
  cudaFree(ws.reports);
  ws = {};
}

void release_contacts(detail::ContactWorkspace &ws) {
  cudaFree(ws.body_mask);
  cudaFree(ws.ids);
  cudaFree(ws.rows);
  cudaFree(ws.matrix);
  cudaFree(ws.factor);
  cudaFree(ws.rhs);
  cudaFree(ws.scale);
  cudaFree(ws.impulses);
  cudaFree(ws.reports);
  ws = {};
}

void check_device_pointer(const void *pointer, int device) {
  if (!pointer) {
    throw std::invalid_argument("Null CUDA device buffer");
  }
  cudaPointerAttributes attributes{};
  check(cudaPointerGetAttributes(&attributes, pointer),
        "Inspect CUDA device buffer");
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != device) {
    throw std::invalid_argument(
        "Buffers must be on the simulator CUDA device");
  }
}
} // namespace

bool cuda_available() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

struct BatchSimulator::Impl {
  Model model;
  std::size_t worlds, count;
  int device;
  double time = 0;
  cudaStream_t stream = nullptr;
  detail::BodyProperties *properties = nullptr;
  detail::control::ObservationSlot *observation_slots = nullptr;
  double *current = nullptr, *candidate = nullptr, *forces = nullptr;
  detail::StepStatus *failure = nullptr;
  int rows = 0, solver_work_size = 0;
  bool matrix_free = false;
  std::size_t allocated_bytes = 0;
  std::size_t contact_allocated_bytes = 0;
  // Rows per hinge of the kernels in use; see hinge_layout.hpp.
  int hinge_rows = 5;
  // As requested, before Auto and the hinge integration are resolved.
  JointSolverOptions requested;
  JointSolverOptions options;
  detail::JointRow *joints = nullptr;
  detail::JointWorkspace ws;
  // Separate sparse joint plan built lazily for contact elimination when
  // joint-only stepping uses a dense <=32-row solver (Direct/Mixed/PCG/Eigen).
  detail::JointWorkspace contact_jw;
  detail::MatrixFreeWorkspace mf_ws;
  double *mf_committed_impulses = nullptr;
  detail::HingeTree tree;
  double *pgs_matrix = nullptr;
  float *pgs_matrix32 = nullptr;
  int dofs = 0;
  std::vector<int> chain_levels;
  detail::articulated::Node *nodes = nullptr;
  int *aba_dof_node = nullptr;
  int *aba_tree_dof_offset = nullptr;
  int *aba_tree_body_offset = nullptr;
  int *aba_tree_bodies = nullptr;
  detail::articulated::IslandWorkspace aba_islands{};
  std::size_t aba_island_bytes = 0;
  std::size_t aba_sleep_bytes = 0;
  bool aba_sleep_gravity_set = false;
  Vec3 aba_sleep_gravity = Vec3::Zero();
  detail::articulated::BodyWork *body_work = nullptr;
  detail::articulated::BodyWorkT<float> *body_work32 = nullptr;
  detail::articulated::HingeDrive *aba_drives = nullptr;
  std::size_t aba_drive_bytes = 0;
  int *aba_failed = nullptr;
  int *aba_fp32_failed = nullptr;
  signed char *aba_clamps = nullptr;
  int *aba_clamp_changed = nullptr;
  int *aba_changed_count = nullptr;
  int aba_bounded_drives = 0;
  int aba_wide_limit_fp64 = 0;
  int aba_wide_limit_fp32 = 0;
  bool aba_warm_ready = false;
  detail::articulated::Results scratch, committed;
  JointSolveReport *committed_reports = nullptr;
  double *solver_work = nullptr;
  cusolverDnHandle_t solver = nullptr;
  syevjInfo_t solver_params = nullptr;
  cudaEvent_t events[detail::max_contact_events] = {};
  static constexpr int max_streams = 8;
  int stream_count = 1;
  std::size_t group_size = 0;
  std::size_t contact_group_size = 0;
  int contact_streams = 1;
  bool prefer_deferred = false;
  cudaStream_t queues[max_streams] = {};
  cudaEvent_t ready[max_streams] = {};
  cudaEvent_t fork_event = nullptr;
  cudaGraphExec_t contact_graphs[2] = {};
  double *graph_base_current = nullptr;
  double graph_dt = 0;
  Vec3 graph_gravity = Vec3::Zero();
  ContactSolverOptions graph_opts{};
  const DeviceContact *graph_contacts_ptr = nullptr;
  int graph_capacity = -1;
  std::vector<std::array<cudaEvent_t, detail::max_contact_events>> group_events;
  StepTimings timings;
  detail::ContactWorkspace contact_ws;
  detail::MatrixFreeContactWorkspace mf_contact_ws;
  double *mf_committed_contact_impulses = nullptr;
  int mf_committed_contact_stride = 0;
  std::size_t mf_committed_contact_bytes = 0;
  ContactSolveReport *committed_contact_reports = nullptr;
  // Drive rows join their joints and are eliminated with them. A servo
  // at its effort limit keeps its row and applies a constant impulse;
  // drive_clamps holds which servos do, by drive then world. Every step
  // checks that set against the solved rates and solves again when it
  // changed in any world. Worlds still changing after the allowed passes
  // are solved with every row in ADMM: bounded_joints holds the hard rows
  // followed by the drive rows of that layout, and bounded_map each row's
  // place in the first layout.
  std::vector<JointDrive> drives;
  detail::JointRow *bounded_joints = nullptr;
  detail::DriveGain *drive_gains = nullptr, *bounded_gains = nullptr;
  int *drive_rows = nullptr, *bounded_drive_rows = nullptr;
  int *bounded_map = nullptr, *saturated = nullptr;
  double *drive_targets = nullptr;
  signed char *drive_clamps = nullptr;
  int bounded_rows = 0, limit_solves = 0;
  std::array<detail::StepStatus, max_streams> group_results{};

  void set_articulated_drives(std::span<const JointDrive> input);

  void release_drives() {
    cudaFree(bounded_joints);
    cudaFree(drive_gains);
    cudaFree(bounded_gains);
    cudaFree(drive_rows);
    cudaFree(bounded_drive_rows);
    cudaFree(bounded_map);
    cudaFree(saturated);
    cudaFree(drive_targets);
    cudaFree(drive_clamps);
  }

  Impl(Model input, std::size_t world_count, int device_id,
       JointSolverOptions config, std::vector<JointDrive> servos = {})
      : model(std::move(input)), worlds(world_count),
        count(detail::batch_entries(model, world_count)), device(device_id),
        requested(config), options(config), drives(std::move(servos)) {
    if (!std::isfinite(options.baumgarte_factor) ||
        options.baumgarte_factor < 0 || options.baumgarte_factor > 1 ||
        !std::isfinite(options.rank_threshold) || options.rank_threshold <= 0 ||
        options.rank_threshold >= 1 ||
        !std::isfinite(options.velocity_tolerance) ||
        options.velocity_tolerance <= 0) {
      throw std::invalid_argument("Invalid CUDA joint solver options");
    }
    if (options.reconstruction != ImpulseReconstruction::ThreadPerWorld &&
        options.reconstruction != ImpulseReconstruction::WarpPerWorld) {
      throw std::invalid_argument("Invalid CUDA impulse reconstruction mode");
    }
    if ((options.solver != JointSolver::Eigen &&
         options.solver != JointSolver::PCG &&
         options.solver != JointSolver::Direct &&
         options.solver != JointSolver::MixedDirect &&
         options.solver != JointSolver::SparseDirect &&
         options.solver != JointSolver::Articulated &&
         options.solver != JointSolver::ArticulatedFP32 &&
         options.solver != JointSolver::Auto &&
         options.solver != JointSolver::MatrixFree) ||
        options.pcg_max_iterations < 1 || options.pcg_max_iterations > 10000) {
      throw std::invalid_argument(
          "Invalid CUDA joint solver selection or PCG limit");
    }
    if ((options.matrix_free_preconditioner !=
             MatrixFreePreconditioner::Diagonal &&
         options.matrix_free_preconditioner !=
             MatrixFreePreconditioner::BlockJacobi &&
         options.matrix_free_preconditioner !=
             MatrixFreePreconditioner::BlockSSOR) ||
        options.matrix_free_max_iterations < 1 ||
        options.matrix_free_max_iterations > 1000000 ||
        !std::isfinite(options.matrix_free_ssor_omega) ||
        options.matrix_free_ssor_omega <= 0 ||
        options.matrix_free_ssor_omega >= 2 ||
        (options.matrix_free_block_threads != 0 &&
         (options.matrix_free_block_threads < 32 ||
          options.matrix_free_block_threads > 1024 ||
          options.matrix_free_block_threads % 32 != 0))) {
      throw std::invalid_argument("Invalid CUDA matrix-free solver options");
    }
    matrix_free = options.solver == JointSolver::MatrixFree;
    if (matrix_free && !drives.empty()) {
      throw std::invalid_argument(
          "JointSolver::MatrixFree does not support joint drives");
    }
    bool bounded = false;
    for (const auto &drive : drives) {
      bounded |= std::isfinite(drive.effort_limit);
    }
    detail::DrivenRows driven;
    std::vector<detail::JointRow> mf_packed_joints;
    const bool articulated = options.solver == JointSolver::Articulated ||
                             options.solver == JointSolver::ArticulatedFP32;
    std::vector<detail::articulated::Node> forest;
    detail::articulated::ForestLayout forest_info;
    if (articulated) {
      if (options.hinge_integration != HingeIntegration::Standard ||
          worlds > INT_MAX || model.bodies.size() > INT_MAX) {
        throw std::invalid_argument("CUDA ABA requires Standard integration "
                                    "and 32-bit world and body counts");
      }
      forest = detail::articulated::plan(model);
      chain_levels = detail::articulated::chain_levels(forest);
      forest_info = detail::articulated::forest_layout(forest);
      dofs = forest_info.dofs;
      aba_islands.num_trees = forest_info.num_trees;
    } else if (matrix_free) {
      mf_packed_joints = detail::pack_joints(model, /*enforce_limit=*/false);
    } else {
      driven = detail::pack_drives(model, drives, true, false);
    }
    const auto &packed_joints = matrix_free ? mf_packed_joints : driven.rows;
    if (packed_joints.size() > static_cast<std::size_t>(INT_MAX)) {
      throw std::length_error("CUDA joint row count exceeds index range");
    }
    rows = static_cast<int>(packed_joints.size());
    if (options.solver == JointSolver::Auto) {
      options.solver = rows > warp_joint_rows ? JointSolver::SparseDirect
                                              : JointSolver::Direct;
    }
    const bool mixed_sparse = options.solver == JointSolver::MixedDirect &&
                              rows > warp_joint_rows;
    const bool sparse =
        options.solver == JointSolver::SparseDirect || mixed_sparse;
    if (!matrix_free && rows > warp_joint_rows && !sparse) {
      throw std::invalid_argument(
          "Use Auto, SparseDirect, MixedDirect or MatrixFree above 32 joint rows");
    }
    if ((sparse || matrix_free) && worlds > static_cast<std::size_t>(INT_MAX)) {
      throw std::length_error("CUDA batch exceeds grid index range");
    }
    if (!sparse && !matrix_free && rows &&
        detail::checked_product(worlds, rows * rows) > INT_MAX) {
      throw std::length_error("CUDA joint batch exceeds cuSOLVER index range");
    }
    const auto packed_model = detail::pack_model(model);
    if (!matrix_free && !articulated) {
      // At least three rows per joint. The plan is shared by all worlds.
      // The hinge kernels need the same layout on every joint: five rigid
      // rows, or six when every hinge also has one drive row.
      if (!model.joints.empty() && driven.joint_rows[0] == 6) {
        hinge_rows = 6;
      }
      for (std::size_t j = 0; j < model.joints.size(); ++j) {
        ws.revolute_only &= model.joints[j].type == JointType::Revolute &&
                            driven.joint_rows[j] == hinge_rows;
        const int end = ws.offsets[ws.joint_count] + driven.joint_rows[j];
        ws.offsets[++ws.joint_count] = end;
      }
    }
    if (!ws.revolute_only) {
      hinge_rows = 5;
    }
    if (hinge_rows == 6) {
      // The hinge closure kernels assume five rows per joint.
      options.hinge_integration = HingeIntegration::Standard;
    }
    validate_hinge_integration(options.hinge_integration);
    if (options.hinge_integration != HingeIntegration::Standard) {
      const auto edges = maximal::grounded_hinges(model);
      if (edges.empty()) {
        options.hinge_integration = HingeIntegration::Standard;
      } else if (options.hinge_integration == HingeIntegration::Projected) {
        if (edges.size() > max_joint_rows / 5) {
          throw std::invalid_argument(
              "HingeIntegration::Projected supports at most 25 grounded hinges");
        }
        tree.count = static_cast<int>(edges.size());
      }
      for (const auto &e : edges) {
        tree.parent[e.joint] =
            e.parent_edge < 0 ? -1 : edges[e.parent_edge].joint;
        tree.reversed[e.joint] = e.reversed;
      }
    }
    detail::MatrixFreePlan mf_plan;
    std::vector<int> pairs;
    detail::SparsePlan plan;
    std::vector<detail::RowCoupling> couplings;
    bool direct = false;
    if (matrix_free) {
      if (rows) {
        mf_plan = detail::plan_matrix_free(model, packed_model, packed_joints);
      }
    } else {
      // The 20-row specialization groups consecutive rows into four blocks
      // of five. Verify the sparsity of the actual model, including any hub
      // or moving base that might couple non-neighboring blocks.
      ws.block_tridiagonal = rows == detail::HingeBand::rows && hinge_rows == 5;
      for (int i = 0; i < rows; ++i) {
        const auto &x = packed_joints[i];
        for (int j = 0; j <= i; ++j) {
          const auto &y = packed_joints[j];
          const auto shared = [&](int id) {
            return (id == y.a || id == y.b) &&
                   packed_model[id].inverse_mass > 0;
          };
          if (i == j || shared(x.a) || shared(x.b)) {
            pairs.push_back(i + rows * j);
            if (i / 5 > j / 5 + 1) {
              ws.block_tridiagonal = false;
            }
          }
        }
      }
      if (sparse && rows) {
        plan = detail::plan_sparse(rows, pairs);
        detail::plan_forward_paths(rows, plan, hinge_rows);
        detail::plan_branch_panels(rows, plan, hinge_rows);
        pairs.swap(plan.pairs);
        couplings.reserve(pairs.size());
        for (int pair : pairs) {
          couplings.push_back(detail::row_coupling(
              pair % rows, pair / rows, packed_joints, packed_model));
        }
        // The fixed encoding lets a warp recover both indices without
        // integer division by a runtime row count during elimination.
        for (int &pair : pairs) {
          pair = pair % rows + max_joint_rows * (pair / rows);
        }
        plan.body_offsets.push_back(0);
        for (std::size_t body = 0; body < model.bodies.size(); ++body) {
          for (int r = 0; r < rows; r += ws.revolute_only ? hinge_rows : 1) {
            const auto &row = packed_joints[r];
            if (row.a == int(body) || row.b == int(body)) {
              plan.endpoints.push_back(2 * r + (row.b == int(body)));
            }
          }
          plan.body_offsets.push_back(static_cast<int>(plan.endpoints.size()));
        }
      }
      ws.pair_count = static_cast<int>(pairs.size());
      direct = options.solver == JointSolver::Direct ||
               options.solver == JointSolver::MixedDirect;
      // A full band makes the order in pairs exactly HingeBand::index.
      ws.compact_hinges = direct && ws.revolute_only && ws.block_tridiagonal &&
                          ws.pair_count == detail::HingeBand::entries;
    }
    const std::vector<State> initial(worlds, model.initial_state);
    const auto packed_state = detail::pack_states(model, initial);
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (device < 0 || device >= devices) {
      throw std::invalid_argument("CUDA device index is unavailable");
    }
    DeviceScope scope(device);
    try {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags");
      if (options.profile) {
        for (auto &event : events) {
          check(cudaEventCreate(&event), "Create profiling event");
        }
      }
      allocate(properties, model.bodies.size(), allocated_bytes);
      allocate(current, count * detail::state_fields, allocated_bytes);
      allocate(candidate, count * detail::state_fields, allocated_bytes);
      allocate(forces, count * detail::force_fields, allocated_bytes);
      queues[0] = stream;
      if (sparse && rows > warp_joint_rows) {
        setup_groups(mixed_sparse);
      }
      allocate(failure, std::max(stream_count, contact_streams),
               allocated_bytes);
      if (articulated) {
        allocate(nodes, forest.size(), allocated_bytes);
        if (!forest_info.dof_node.empty()) {
          allocate(aba_dof_node, forest_info.dof_node.size(), allocated_bytes);
          check(cudaMemcpyAsync(aba_dof_node, forest_info.dof_node.data(),
                                forest_info.dof_node.size() * sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "Upload ABA dof map");
          aba_islands.dof_node = aba_dof_node;
        }
        if (!forest_info.tree_dof_offset.empty()) {
          allocate(aba_tree_dof_offset, forest_info.tree_dof_offset.size(),
                   allocated_bytes);
          check(cudaMemcpyAsync(aba_tree_dof_offset,
                                forest_info.tree_dof_offset.data(),
                                forest_info.tree_dof_offset.size() *
                                    sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "Upload ABA tree offsets");
          aba_islands.tree_dof_offset = aba_tree_dof_offset;
        }
        if (!forest_info.tree_body_offset.empty()) {
          allocate(aba_tree_body_offset, forest_info.tree_body_offset.size(),
                   allocated_bytes);
          check(cudaMemcpyAsync(aba_tree_body_offset,
                                forest_info.tree_body_offset.data(),
                                forest_info.tree_body_offset.size() *
                                    sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "Upload ABA tree body offsets");
          aba_islands.tree_body_offset = aba_tree_body_offset;
        }
        if (!forest_info.tree_bodies.empty()) {
          allocate(aba_tree_bodies, forest_info.tree_bodies.size(),
                   allocated_bytes);
          check(cudaMemcpyAsync(aba_tree_bodies, forest_info.tree_bodies.data(),
                                forest_info.tree_bodies.size() * sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "Upload ABA tree bodies");
          aba_islands.tree_bodies = aba_tree_bodies;
        }
        if (options.solver == JointSolver::ArticulatedFP32) {
          allocate(body_work32, count, allocated_bytes);
        } else {
          allocate(body_work, count, allocated_bytes);
        }
        allocate(scratch.reports, worlds, allocated_bytes);
        allocate(committed.reports, worlds, allocated_bytes);
        check(cudaMemcpyAsync(nodes, forest.data(),
                              forest.size() * sizeof(*nodes),
                              cudaMemcpyHostToDevice, stream),
              "Upload ABA forest");
        check(cudaMemsetAsync(committed.reports, 0,
                              worlds * sizeof(*committed.reports), stream),
              "Zero ABA reports");
      }
      if (rows && matrix_free) {
        const auto entries = detail::checked_product(worlds, rows);
        const auto body_entries =
            detail::checked_product(worlds, model.bodies.size());
        const auto upload = [&](auto *&device_data, const auto &host) {
          if (host.empty()) {
            return;
          }
          allocate(device_data, host.size(), allocated_bytes);
          check(cudaMemcpyAsync(device_data, host.data(),
                                host.size() * sizeof(*device_data),
                                cudaMemcpyHostToDevice, stream),
                "Upload matrix-free plan");
        };
        mf_ws.body_count = mf_plan.body_count;
        mf_ws.joint_count = mf_plan.joint_count;
        mf_ws.row_count = mf_plan.row_count;
        mf_ws.block_entries = mf_plan.block_entries;
        mf_ws.color_count = mf_plan.color_count;
        mf_ws.revolute_only = mf_plan.revolute_only;
        const bool uses_warp = detail::mf_bilateral_uses_warp(
            mf_ws.body_count, mf_ws.row_count, mf_ws.block_entries,
            mf_ws.revolute_only, options);
        const std::size_t smem_needed = detail::mf_bilateral_shared_bytes(
            mf_ws.body_count, mf_ws.row_count, mf_ws.block_entries,
            mf_ws.revolute_only, options.matrix_free_preconditioner, true);
        mf_ws.shared_work =
            !uses_warp && !options.matrix_free_mixed_precision &&
            !options.matrix_free_assembled_control &&
            smem_needed <= detail::mf_shared_work_limit;

        allocate(joints, rows, allocated_bytes);
        check(cudaMemcpyAsync(joints, packed_joints.data(),
                              rows * sizeof(detail::JointRow),
                              cudaMemcpyHostToDevice, stream),
              "Upload joint rows");
        upload(mf_ws.joints, mf_plan.joints);
        upload(mf_ws.body_offsets, mf_plan.body_offsets);
        upload(mf_ws.body_endpoints, mf_plan.body_endpoints);
        upload(mf_ws.color_offsets, mf_plan.color_offsets);
        upload(mf_ws.color_joints, mf_plan.color_joints);

        allocate(mf_ws.jac_ang_a, entries, allocated_bytes);
        allocate(mf_ws.jac_ang_b, entries, allocated_bytes);
        if (!mf_ws.revolute_only) {
          allocate(mf_ws.jac_lin_b, entries, allocated_bytes);
        }
        allocate(mf_ws.rhs, entries, allocated_bytes);
        const bool use_f32_precond = options.matrix_free_mixed_precision &&
                                     !options.matrix_free_assembled_control;
        if (use_f32_precond) {
          if (options.matrix_free_preconditioner ==
              MatrixFreePreconditioner::Diagonal) {
            allocate(mf_ws.diag_inv_f, entries, allocated_bytes);
          } else {
            allocate(mf_ws.inv_blocks_f,
                     detail::checked_product(worlds, mf_ws.block_entries),
                     allocated_bytes);
          }
          if (!uses_warp) {
            allocate(mf_ws.work_f, detail::checked_product(entries, 5),
                     allocated_bytes);
          }
        } else {
          if (options.matrix_free_preconditioner ==
              MatrixFreePreconditioner::Diagonal) {
            allocate(mf_ws.diag_inv, entries, allocated_bytes);
          } else {
            allocate(mf_ws.inv_blocks,
                     detail::checked_product(worlds, mf_ws.block_entries),
                     allocated_bytes);
          }
        }
        if (options.matrix_free_assembled_control) {
          allocate(mf_ws.assembled_matrix,
                   detail::checked_product(entries, rows), allocated_bytes);
        }
        allocate(mf_ws.impulses, entries, allocated_bytes);
        allocate(mf_committed_impulses, entries, allocated_bytes);
        check(cudaMemsetAsync(mf_ws.impulses, 0, entries * sizeof(double),
                              stream),
              "Zero scratch matrix-free impulses");
        check(cudaMemsetAsync(mf_committed_impulses, 0,
                              entries * sizeof(double), stream),
              "Zero committed matrix-free impulses");
        if (!uses_warp && !mf_ws.shared_work) {
          allocate(mf_ws.work, detail::checked_product(entries, 4),
                   allocated_bytes);
        }
        allocate(mf_ws.dv_ang, body_entries, allocated_bytes);
        allocate(mf_ws.dv_lin, body_entries, allocated_bytes);
        allocate(mf_ws.reports, worlds, allocated_bytes);
        allocate(committed_reports, worlds, allocated_bytes);
        check(cudaMemsetAsync(mf_ws.reports, 0,
                              worlds * sizeof(JointSolveReport), stream),
              "Zero scratch joint reports");
        check(cudaMemsetAsync(committed_reports, 0,
                              worlds * sizeof(JointSolveReport), stream),
              "Zero joint reports");
      } else if (rows) {
        const auto entries = detail::checked_product(worlds, rows);
        allocate(joints, rows, allocated_bytes);
        allocate(ws.pairs, pairs.size(), allocated_bytes);
        check(cudaMemcpyAsync(ws.pairs, pairs.data(), pairs.size() * sizeof(int),
                              cudaMemcpyHostToDevice, stream),
              "Upload joint sparsity");
        if (sparse) {
          const auto upload = [&](auto *&device_data, const auto &host) {
            if (host.empty()) {
              return;
            }
            allocate(device_data, host.size(), allocated_bytes);
            check(cudaMemcpyAsync(device_data, host.data(),
                                  host.size() * sizeof(*device_data),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload sparse joint plan");
          };
          ws.sparse.wave_count = static_cast<int>(plan.waves.size());
          ws.sparse.branch_groups = int(plan.branches.size() / detail::max_branches);
          upload(ws.sparse.branches, plan.branches);
          ws.sparse.serial_rows = plan.serial_rows;
          upload(ws.sparse.waves, plan.waves);
          upload(ws.sparse.columns, plan.columns);
          upload(ws.sparse.substitutions, plan.substitutions);
          upload(ws.sparse.forward_paths, plan.forward_paths);
          upload(ws.sparse.couplings, couplings);
          upload(ws.sparse.updates, plan.updates);
          upload(ws.sparse.residual_rows, plan.residual_rows);
          upload(ws.sparse.terms, plan.terms);
          upload(ws.sparse.body_offsets, plan.body_offsets);
          upload(ws.sparse.endpoints, plan.endpoints);
          if (mixed_sparse && options.direct_fallback) {
            allocate(ws.rejected, worlds, allocated_bytes);
          }
          if ((!mixed_sparse || options.direct_fallback) &&
              ws.pair_count + 2 * rows > 48 * 1024 / int(sizeof(double))) {
            allocate(ws.sparse.scratch,
                     detail::checked_product(worlds, ws.pair_count + rows),
                     allocated_bytes);
          }
        } else if (options.solver != JointSolver::Eigen && !ws.compact_hinges) {
          allocate(ws.physical, detail::checked_product(entries, rows),
                   allocated_bytes);
          check(cudaMemsetAsync(ws.physical, 0, entries * rows * sizeof(double),
                                stream),
                "Initialize physical joint matrix");
        }
        if (ws.compact_hinges || sparse) {
          ws.jacobian.worlds = worlds;
          const int components = ws.revolute_only ? 6 : 9;
          allocate(ws.jacobian.data, detail::checked_product(entries, components),
                   allocated_bytes);
        } else {
          allocate(ws.rows, entries, allocated_bytes);
        }
        // Compact solves store scaled and physical entries together. Reuse
        // this allocation for dense eigen input only if a retry is needed.
        const bool can_use_eigen =
            options.solver == JointSolver::Eigen ||
            (!sparse && (direct ? options.direct_fallback : options.pcg_fallback));
        const int stride = ws.compact_hinges && !can_use_eigen
                               ? 2 * detail::HingeBand::entries
                               : rows * rows;
        allocate(ws.matrix, detail::checked_product(
                                worlds, sparse ? ws.pair_count : stride),
                 allocated_bytes);
        ws.clear_prefix = sparse ? 0 : worlds;
        allocate(ws.rhs, entries, allocated_bytes);
        allocate(ws.scale, entries, allocated_bytes);
        allocate(ws.impulses, entries, allocated_bytes);
        allocate(ws.reports, worlds, allocated_bytes);
        allocate(committed_reports, worlds, allocated_bytes);
        check(cudaMemsetAsync(ws.reports, 0, worlds * sizeof(JointSolveReport),
                              stream),
              "Zero unused impulse slots");
        check(cudaMemsetAsync(committed_reports, 0,
                              worlds * sizeof(JointSolveReport), stream),
              "Zero joint reports");
        check(cudaMemcpyAsync(joints, packed_joints.data(),
                              rows * sizeof(detail::JointRow),
                              cudaMemcpyHostToDevice, stream),
              "Upload joint rows");
        if (!drives.empty()) {
          const auto &all = driven;
          const auto limited = bounded ? detail::pack_drives(model, drives, false)
                                       : detail::DrivenRows{};
          // Place of every bounded row in the interleaved layout. The
          // armature and servo rows of one drive share a row there.
          std::vector<int> places;
          std::vector<int> drive_place(drives.size(), -1);
          for (std::size_t r = 0; r < all.map.size(); ++r) {
            if (all.map[r] >= 0) {
              drive_place[all.gains[all.map[r]].drive] = static_cast<int>(r);
            } else {
              places.push_back(static_cast<int>(r));
            }
          }
          for (std::size_t r = places.size(); r < limited.map.size(); ++r) {
            places.push_back(drive_place[limited.gains[limited.map[r]].drive]);
          }
          std::vector<double> targets;
          for (const auto &drive : drives) {
            targets.insert(targets.end(), worlds, drive.target);
          }
          allocate(drive_gains, all.gains.size(), allocated_bytes);
          allocate(drive_rows, all.map.size(), allocated_bytes);
          allocate(drive_targets, targets.size(), allocated_bytes);
          check(cudaMemcpyAsync(drive_gains, all.gains.data(),
                                all.gains.size() * sizeof(detail::DriveGain),
                                cudaMemcpyHostToDevice, stream),
                "Upload drive gains");
          check(cudaMemcpyAsync(drive_rows, all.map.data(),
                                all.map.size() * sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "Upload drive rows");
          check(cudaMemcpyAsync(drive_targets, targets.data(),
                                targets.size() * sizeof(double),
                                cudaMemcpyHostToDevice, stream),
                "Upload drive targets");
          ws.drives = {drive_gains, drive_rows, drive_targets, 0, false,
                       nullptr, worlds};
          if (bounded) {
            bounded_rows = static_cast<int>(limited.rows.size());
            allocate(bounded_joints, limited.rows.size(), allocated_bytes);
            allocate(bounded_gains, limited.gains.size(), allocated_bytes);
            allocate(bounded_drive_rows, limited.map.size(), allocated_bytes);
            allocate(bounded_map, places.size(), allocated_bytes);
            allocate(saturated, worlds, allocated_bytes);
            allocate(drive_clamps, targets.size(), allocated_bytes);
            check(cudaMemsetAsync(drive_clamps, 0, targets.size(), stream),
                  "Release drive clamps");
            check(cudaMemcpyAsync(bounded_joints, limited.rows.data(),
                                  limited.rows.size() * sizeof(detail::JointRow),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload bounded drive rows");
            check(cudaMemcpyAsync(bounded_gains, limited.gains.data(),
                                  limited.gains.size() * sizeof(detail::DriveGain),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload bounded drive gains");
            check(cudaMemcpyAsync(bounded_drive_rows, limited.map.data(),
                                  limited.map.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload bounded drive row map");
            check(cudaMemcpyAsync(bounded_map, places.data(),
                                  places.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload bounded row places");
          }
          // The host vectors must outlive these asynchronous copies.
          check(cudaStreamSynchronize(stream), "Finish drive upload");
        }
        if (can_use_eigen) {
          allocate(ws.eigenvalues, entries, allocated_bytes);
          allocate(ws.info, worlds, allocated_bytes);
          if (options.solver != JointSolver::Eigen) {
            allocate(ws.rejected, worlds, allocated_bytes);
          }
          setup_eigen();
        }
      }
      check(
          cudaMemcpyAsync(properties, packed_model.data(),
                          packed_model.size() * sizeof(detail::BodyProperties),
                          cudaMemcpyHostToDevice, stream),
          "Upload body properties");
      check(cudaMemcpyAsync(current, packed_state.data(),
                            packed_state.size() * sizeof(double),
                            cudaMemcpyHostToDevice, stream),
            "Upload initial states");
      check(cudaMemsetAsync(forces, 0,
                            count * detail::force_fields * sizeof(double),
                            stream),
            "Zero forces");
      check(cudaStreamSynchronize(stream), "Initialize CUDA batch");
    } catch (...) {
      release();
      throw;
    }
  }

  void setup_eigen() {
    check(cusolverDnCreate(&solver), "Create cuSOLVER");
    check(cusolverDnSetStream(solver, stream), "Set cuSOLVER stream");
    check(cusolverDnCreateSyevjInfo(&solver_params),
          "Create eigensolver parameters");
    check(cusolverDnXsyevjSetTolerance(solver_params, 1e-14),
          "Set eigensolver tolerance");
    check(cusolverDnXsyevjSetMaxSweeps(solver_params, 100),
          "Set eigensolver sweep limit");
    check(cusolverDnXsyevjSetSortEig(solver_params, 1), "Sort eigenvalues");
    check(cusolverDnDsyevjBatched_bufferSize(
              solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
              rows, ws.matrix, rows, ws.eigenvalues, &solver_work_size,
              solver_params, static_cast<int>(worlds)),
          "Size batched eigensolver");
    allocate(solver_work, solver_work_size, allocated_bytes);
  }

  // Tune sparse joint and contact steps independently on measured devices.
  // One stream per group is useful until the solve fills the device.
  void setup_groups(bool mixed_sparse) {
    int fp32_to_fp64 = 2;
    check(cudaDeviceGetAttribute(
              &fp32_to_fp64, cudaDevAttrSingleToDoublePrecisionPerfRatio,
              device),
          "Read CUDA FP32/FP64 performance ratio");
    // On low-FP64 GPUs (1:32 / 1:64, e.g. SM 12.0, SM 8.9), deferred
    // substitution and fused FP32 refinement beat pure FP64 even at 1e-8.
    prefer_deferred = fp32_to_fp64 >= 8;
    if (worlds < 4096 || model.bodies.size() > 65535) {
      return;
    }
    int major, minor;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
          "Read CUDA architecture");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
          "Read CUDA architecture");
    // Contact steps have a larger working set per world than joint steps.
    // Keep the full batch on architectures where splitting loses throughput.
    if (major == 8 && minor == 9) {
      contact_group_size = 512;
      contact_streams = 2;
      if (mixed_sparse) {
        group_size = ws.pair_count <= 256 ? 2048 : 1024;
        stream_count = 2;
      }
    } else if (major == 12 && minor == 0) {
      // Start with 4,096 scratch slots. Size the small-system exception
      // in reserve_contacts once the contact capacity is known.
      contact_group_size = worlds >= 8192 ? 512 : 1024;
      contact_streams = worlds >= 8192 ? 8 : 4;
      if (mixed_sparse && (worlds >= 16384 || ws.pair_count > 256)) {
        group_size = 2048;
        stream_count = std::min<std::size_t>(max_streams, worlds / group_size);
      }
    } else {
      return;
    }

    for (int i = 1; i < std::max(stream_count, contact_streams); ++i) {
      check(cudaStreamCreateWithFlags(&queues[i], cudaStreamNonBlocking),
            "Create group stream");
      check(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming),
            "Create group completion event");
    }
    if (contact_streams > 1) {
      check(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming),
            "Create group fork event");
    }
    if (options.profile) {
      const auto size = group_size ? std::min(group_size, contact_group_size)
                                   : contact_group_size;
      group_events.resize((worlds + size - 1) / size);
      for (auto &group : group_events) {
        for (auto &event : group) {
          check(cudaEventCreate(&event), "Create group timing event");
        }
      }
    }
  }

  // A stream owns one scratch slice. Reports persist at their original
  // world indices, including after that stream starts another group.
  detail::JointWorkspace joint_slice(std::size_t start, std::size_t offset,
                                     std::size_t size) const {
    auto local = ws;
    local.jacobian.worlds = size;
    local.jacobian.data += offset * rows * (ws.revolute_only ? 6 : 9);
    local.rhs += offset * rows;
    local.scale += offset * rows;
    local.impulses += offset * rows;
    local.matrix += offset * ws.pair_count;
    local.reports += start;
    if (ws.sparse.scratch) {
      local.sparse.scratch += offset * (ws.pair_count + rows);
    }
    if (ws.rejected) {
      local.rejected += offset;
    }
    return local;
  }

  void submit_group(std::size_t start, detail::Vector gravity, double dt) {
    const auto group = start / group_size;
    const auto slot = group % stream_count;
    const auto queue = queues[slot];
    const auto size = std::min(group_size, worlds - start);
    auto local = joint_slice(start, slot * group_size, size);
    // Only the mixed joint solve uses a world-major Jacobian.
    if (ws.revolute_only && ws.sparse.branch_groups &&
        model.bodies.size() <= 32 && ws.pair_count > 256) {
      local.refinement = {reinterpret_cast<detail::Vector *>(local.jacobian.data),
                          properties, joints, static_cast<int>(model.bodies.size())};
    }
    auto *status = failure + slot;
    if (group < stream_count) {
      check(cudaMemsetAsync(status, 0, sizeof(*status), queue), "Clear group status");
    } else if (ws.rejected) {
      // Retry indices are local to one group. Keep terminal failures sticky.
      check(cudaMemsetAsync(&status->mixed, 0, sizeof(int), queue),
            "Reset mixed retry queue");
    }

    const auto record = [&](int i) {
      if (options.profile) {
        check(cudaEventRecord(group_events[group][i], queue), "Record group time");
      }
    };
    record(0);
    check(RAPIDE_HINGE_CALL(hinge_rows, launch_joint_system)(
              properties, joints, rows, current + start, forces + start,
              candidate + start, count, worlds, gravity, dt, options, local,
              queue, options.profile ? group_events[group][1] : nullptr),
          "Assemble group");
    record(2);
    check(cudaGetLastError(), "Assemble group");
    RAPIDE_HINGE_CALL(hinge_rows, launch_joint_warp)(rows, size, options, local, status, queue);
    check(cudaGetLastError(), "Solve group");
    record(3);
    RAPIDE_HINGE_CALL(hinge_rows, launch_joint_apply)(properties, joints, rows, candidate + start,
                               count, worlds, dt, local, status, queue);
    if (tree.count) {
      RAPIDE_HINGE_CALL(hinge_rows, launch_hinge_projection)(joints, tree, candidate + start, count,
                                      worlds, size, status, queue);
    }
    check(cudaGetLastError(), "Integrate group");
    record(4);
  }

  // A regular pass solves every world with the servos that drive_clamps
  // holds at their limits, then updates that set and flags the worlds
  // where it changed. The limited pass solves only the flagged worlds.
  void submit_contacts(std::size_t start, detail::Vector gravity, double dt,
                       DeviceContactBatch input, ContactSolverOptions config,
                       bool older_valid, int &event_count,
                       bool limited = false, bool clear_status = true) {
    const auto group = contact_group_size ? start / contact_group_size : 0;
    const auto slot = group % contact_streams;
    const auto queue = queues[slot];
    auto contacts = contact_ws;
    contacts.older_valid = older_valid;
    auto joint = ws;
    auto *markers = events;
    std::size_t active = worlds;
    if (contact_group_size) {
      active = std::min(contact_group_size, worlds - start);
      const auto offset = slot * contact_group_size;
      joint = joint_slice(start, offset,
                          std::min(contact_group_size, worlds - start));
      const auto row = offset * contacts.stride;
      contacts.body_mask += offset;
      contacts.ids += row;
      contacts.rows += row;
      contacts.rhs += row;
      contacts.scale += row;
      contacts.impulses += row;
      contacts.matrix += row * contacts.stride;
      contacts.factor += row * contacts.stride;
      contacts.reports += start;
      input.counts += start;
      input.status += start;
      if (input.capacity) {
        input.contacts += start * input.capacity;
      }
      if (options.profile) {
        markers = group_events[group].data();
      }
    }
    contacts.previous =
        config.warm_start ? committed_contact_reports + start : nullptr;
    auto *status = failure + slot;
    // A failed world invalidates the entire step, even if the next group
    // on this stream is successful.
    if (clear_status && group < contact_streams) {
      check(cudaMemsetAsync(status, 0, sizeof(*status), queue),
            "Clear contact status");
    }
    const int body_count = static_cast<int>(model.bodies.size());
    const detail::DriveInput bounds{bounded_gains, bounded_drive_rows,
                                    drive_targets + start, dt, true, nullptr,
                                    worlds};
    if (limited) {
      // The bounded rows have another layout, so this solve starts cold.
      // No kernel of the full solve depends on the hinge layout.
      joint.drives = bounds;
      contacts.previous = nullptr;
      contacts.only = saturated + start;
      config.penalty = config.drive_limit_penalty;
      int unused = 0;
      check(detail::hinge5::launch_contact_step(
                properties, body_count, bounded_joints, bounded_rows,
                current + start, forces + start, candidate + start, worlds,
                gravity, dt, input, config, contacts, joint, &status->solve,
                queue, nullptr, unused),
            "Launch limited drive solve");
      check(detail::hinge5::launch_drive_layout(bounded_map, bounded_rows, rows,
                                                active, contacts, queue),
            "Restore drive report layout");
      return;
    }
    if (!limited && contact_jw.sparse.wave_count) {
      joint = contact_jw;
      joint.reports = ws.reports;
    }
    if (!drives.empty()) {
      joint.drives = {drive_gains, drive_rows, drive_targets + start, dt, false,
                      bounded_rows ? drive_clamps + start : nullptr, worlds};
    }
    check(RAPIDE_HINGE_CALL(hinge_rows, launch_contact_step)(
              properties, body_count, joints, rows, current + start,
              forces + start, candidate + start, worlds, gravity, dt, input,
              config, contacts, joint, &status->solve, queue,
              options.profile ? markers : nullptr, event_count),
          "Record contact step events");
    check(cudaGetLastError(), "Launch GPU contact ADMM");
    if (bounded_rows && contacts.stage != detail::ContactWorkspace::Stage::Reduce) {
      check(detail::hinge5::launch_drive_limits(
                joints, rows, joint.drives, body_count,
                current + start, candidate + start, worlds, active, contacts,
                saturated + start, &status->saturated, queue),
            "Check drive effort limits");
    }
  }

  template <class Submit>
  bool run_groups(std::size_t size, int streams, Submit submit) {
    auto &results = group_results;
    try {
      for (std::size_t start = 0; start < worlds; start += size) {
        submit(start);
      }
      for (int i = 1; i < streams; ++i) {
        check(cudaEventRecord(ready[i], queues[i]), "Record group completion");
        check(cudaStreamWaitEvent(stream, ready[i]), "Join group streams");
      }
      check(cudaMemcpyAsync(results.data(), failure, streams * sizeof(*failure),
                            cudaMemcpyDeviceToHost, stream), "Read group status");
      check(cudaStreamSynchronize(stream), "Advance groups");
    } catch (...) {
      // A submission error can occur before the streams join. Don't let
      // pending work race a subsequent state upload or another attempt.
      for (int i = 0; i < streams; ++i) {
        cudaStreamSynchronize(queues[i]);
      }
      throw;
    }
    for (int i = 0; i < streams; ++i) {
      if (results[i].integration || results[i].solve) {
        return false;
      }
    }
    return true;
  }

  StepTimings advance_groups(double dt, detail::Vector gravity) {
    if (!run_groups(group_size, stream_count, [&](std::size_t start) {
          submit_group(start, gravity, dt);
        })) {
      throw std::runtime_error("CUDA integration or joint solve failed; "
                               "batch step was not committed");
    }
    StepTimings result;
    float *stages[] = {&result.rows_ms, &result.matrix_ms,
                       &result.decomposition_ms, &result.integration_ms};
    for (std::size_t start = 0; options.profile && start < worlds;
         start += group_size) {
      const auto &group = group_events[start / group_size];
      for (int i = 0; i < 4; ++i) {
        float ms;
        check(cudaEventElapsedTime(&ms, group[i], group[i + 1]), "Read group time");
        *stages[i] += ms;
      }
    }
    return result;
  }

  void commit(double dt, StepTimings result) {
    timings = result;
    contact_ws.older_valid = false;
    std::swap(current, candidate);
    if (rows) {
      if (matrix_free) {
        std::swap(committed_reports, mf_ws.reports);
        std::swap(mf_committed_impulses, mf_ws.impulses);
      } else {
        std::swap(committed_reports, ws.reports);
      }
    }
    time += dt;
  }

  void mark(int index) {
    if (events[index]) {
      check(cudaEventRecord(events[index], stream), "Record profiling event");
    }
  }

  void reserve_matrix_free_contacts(int capacity, bool need_mixed) {
    if (capacity > (INT_MAX - rows) / 3) {
      throw std::length_error(
          "Matrix-free contact row count exceeds index range");
    }
    const int alloc_cap = std::max(1, capacity);
    const int stride = std::max(1, rows + 3 * alloc_cap);
    if (mf_contact_ws.reports && mf_contact_ws.capacity >= alloc_cap &&
        mf_contact_ws.stride >= stride &&
        (!need_mixed || mf_contact_ws.pcg_work_f != nullptr)) {
      return;
    }
    const int body_count = static_cast<int>(model.bodies.size());
    const bool keep_mixed = need_mixed || (mf_contact_ws.pcg_work_f != nullptr);
    detail::MatrixFreeContactWorkspace next;
    next.capacity = std::max(alloc_cap, mf_contact_ws.capacity);
    next.stride = std::max(stride, mf_contact_ws.stride);
    next.body_count = body_count;
    std::size_t next_bytes = 0;
    double *next_committed = nullptr;
    std::size_t next_committed_bytes = 0;
    try {
      const auto cap_entries = detail::checked_product(worlds, next.capacity);
      const auto c_row_entries = detail::checked_product(cap_entries, 3);
      const auto row_entries = detail::checked_product(worlds, next.stride);
      allocate(next.c_a, cap_entries, next_bytes);
      allocate(next.c_b, cap_entries, next_bytes);
      allocate(next.c_mu, cap_entries, next_bytes);
      allocate(next.c_jac_ang_a, c_row_entries, next_bytes);
      allocate(next.c_jac_ang_b, c_row_entries, next_bytes);
      allocate(next.c_jac_lin_b, c_row_entries, next_bytes);
      allocate(next.c_blocks, detail::checked_product(cap_entries, 9),
               next_bytes);
      allocate(next.c_inv_blocks, detail::checked_product(cap_entries, 9),
               next_bytes);
      if (keep_mixed) {
        allocate(next.c_inv_blocks_f, detail::checked_product(cap_entries, 9),
                 next_bytes);
      }
      allocate(next.c_body_offsets,
               detail::checked_product(worlds, body_count + 1), next_bytes);
      allocate(next.c_body_cursor, detail::checked_product(worlds, body_count),
               next_bytes);
      allocate(next.c_body_endpoints, detail::checked_product(cap_entries, 2),
               next_bytes);
      if (rows > 0) {
        const auto j_blk = detail::checked_product(worlds, mf_ws.block_entries);
        allocate(next.j_blocks, j_blk, next_bytes);
        allocate(next.j_inv_blocks, j_blk, next_bytes);
        if (keep_mixed) {
          allocate(next.j_inv_blocks_f, j_blk, next_bytes);
        }
      }
      allocate(next.rhs_phys, row_entries, next_bytes);
      allocate(next.rhs, row_entries, next_bytes);
      allocate(next.scale, row_entries, next_bytes);
      allocate(next.diag_h, row_entries, next_bytes);
      allocate(next.x, row_entries, next_bytes);
      allocate(next.z, row_entries, next_bytes);
      allocate(next.dual, row_entries, next_bytes);
      allocate(next.pcg_work, detail::checked_product(row_entries, 4),
               next_bytes);
      if (keep_mixed) {
        allocate(next.pcg_work_f, detail::checked_product(row_entries, 5),
                 next_bytes);
      }
      allocate(next.impulses, row_entries, next_bytes);
      check(cudaMemsetAsync(next.impulses, 0, row_entries * sizeof(double),
                            stream),
            "Initialize scratch matrix-free contact impulses");
      if (mf_ws.dv_ang && mf_ws.dv_lin) {
        next.dv_ang = mf_ws.dv_ang;
        next.dv_lin = mf_ws.dv_lin;
        next.owns_dv = false;
      } else {
        const auto body_entries = detail::checked_product(worlds, body_count);
        allocate(next.dv_ang, body_entries, next_bytes);
        allocate(next.dv_lin, body_entries, next_bytes);
        next.owns_dv = true;
      }
      allocate(next.reports, worlds, next_bytes);
      check(cudaMemsetAsync(next.reports, 0,
                            worlds * sizeof(ContactSolveReport), stream),
            "Initialize scratch matrix-free contact reports");

      allocate(next_committed, row_entries, next_committed_bytes);
      check(cudaMemsetAsync(next_committed, 0, row_entries * sizeof(double),
                            stream),
            "Initialize committed matrix-free contact impulses");
      if (mf_committed_contact_impulses && mf_committed_contact_stride > 0) {
        const std::size_t copy_cols = static_cast<std::size_t>(
            std::min(mf_committed_contact_stride, next.stride));
        check(cudaMemcpy2DAsync(
                  next_committed,
                  static_cast<std::size_t>(next.stride) * sizeof(double),
                  mf_committed_contact_impulses,
                  static_cast<std::size_t>(mf_committed_contact_stride) *
                      sizeof(double),
                  copy_cols * sizeof(double), worlds, cudaMemcpyDeviceToDevice,
                  stream),
              "Preserve committed matrix-free contact impulses across growth");
      }
      if (!committed_contact_reports) {
        allocate(committed_contact_reports, worlds, allocated_bytes);
        check(cudaMemsetAsync(committed_contact_reports, 0,
                              worlds * sizeof(ContactSolveReport), stream),
              "Initialize contact reports");
      }
    } catch (...) {
      cudaFree(next_committed);
      release_matrix_free_contacts(next);
      throw;
    }
    cudaFree(mf_committed_contact_impulses);
    release_matrix_free_contacts(mf_contact_ws);
    mf_contact_ws = next;
    mf_committed_contact_impulses = next_committed;
    mf_committed_contact_stride = next.stride;
    mf_committed_contact_bytes = next_committed_bytes;
    contact_allocated_bytes = next_bytes + mf_committed_contact_bytes;
  }

  void release_aba_islands() noexcept {
    cudaFree(aba_islands.contact_order);
    cudaFree(aba_islands.islands);
    for (int b = 0; b < 4; ++b) {
      cudaFree(aba_islands.buckets[b]);
      aba_islands.buckets[b] = nullptr;
    }
    for (int h = 0; h < 3; ++h) {
      cudaFree(aba_islands.hard_buckets[h]);
      aba_islands.hard_buckets[h] = nullptr;
    }
    cudaFree(aba_islands.bucket_counts);
    cudaFree(aba_islands.uf_scratch);
    cudaFree(aba_islands.wide_newton);
    aba_islands.contact_order = nullptr;
    aba_islands.islands = nullptr;
    aba_islands.bucket_counts = nullptr;
    aba_islands.uf_scratch = nullptr;
    aba_islands.wide_newton = nullptr;
    aba_islands.capacity = 0;
    aba_islands.max_islands_per_world = 0;
    contact_allocated_bytes -= aba_island_bytes;
    aba_island_bytes = 0;
  }

  void ensure_aba_sleep() {
    if (aba_islands.tree_awake || aba_islands.num_trees <= 0) {
      return;
    }
    const auto entries = detail::checked_product(
        worlds, static_cast<std::size_t>(aba_islands.num_trees));
    unsigned char *awake = nullptr;
    unsigned char *still = nullptr;
    int *sleep_cts = nullptr;
    std::size_t bytes = 0;
    try {
      allocate(awake, entries, bytes);
      allocate(still, entries, bytes);
      allocate(sleep_cts, entries, bytes);
      check(cudaMemsetAsync(awake, 1, entries * sizeof(*awake), stream),
            "Init ABA sleep awake mask");
      check(cudaMemsetAsync(still, 0, entries * sizeof(*still), stream),
            "Init ABA sleep still counters");
      check(cudaMemsetAsync(sleep_cts, 0, entries * sizeof(*sleep_cts), stream),
            "Init ABA sleep contact counts");
    } catch (...) {
      cudaFree(awake);
      cudaFree(still);
      cudaFree(sleep_cts);
      throw;
    }
    aba_islands.tree_awake = awake;
    aba_islands.tree_still = still;
    aba_islands.tree_sleep_contacts = sleep_cts;
    aba_sleep_bytes = bytes;
    contact_allocated_bytes += bytes;
    release_contact_graphs();
  }

  void reset_aba_sleep() {
    if (!aba_islands.tree_awake || aba_islands.num_trees <= 0) {
      return;
    }
    const auto entries = detail::checked_product(
        worlds, static_cast<std::size_t>(aba_islands.num_trees));
    check(cudaMemsetAsync(aba_islands.tree_awake, 1, entries, stream),
          "Reset ABA sleep awake mask");
    check(cudaMemsetAsync(aba_islands.tree_still, 0, entries, stream),
          "Reset ABA sleep still counters");
    check(cudaMemsetAsync(aba_islands.tree_sleep_contacts, 0,
                          entries * sizeof(int), stream),
          "Reset ABA sleep contact counts");
  }

  void ensure_aba_islands(int capacity, bool need_sleep) {
    const bool need_island_ws =
        (capacity > 0 && (aba_islands.num_trees > 1 || capacity > 8)) ||
        (need_sleep && aba_islands.num_trees > 0);
    if (!need_island_ws) {
      return;
    }
    if (aba_islands.bucket_counts && aba_islands.capacity >= capacity) {
      return;
    }
    const int trees = std::max(aba_islands.num_trees, 1);
    const int alloc_cap = std::max(capacity, 1);
    const int max_ipw = std::min(trees, alloc_cap);
    detail::articulated::IslandWorkspace next = aba_islands;
    next.contact_order = nullptr;
    next.islands = nullptr;
    for (int b = 0; b < 4; ++b) {
      next.buckets[b] = nullptr;
    }
    for (int h = 0; h < 3; ++h) {
      next.hard_buckets[h] = nullptr;
    }
    next.bucket_counts = nullptr;
    next.uf_scratch = nullptr;
    next.wide_newton = nullptr;
    next.capacity = capacity;
    next.max_islands_per_world = max_ipw;
    std::size_t bytes = 0;
    try {
      if (aba_islands.num_trees > 1 && capacity > 0) {
        allocate(next.contact_order, detail::checked_product(worlds, capacity),
                 bytes);
      }
      allocate(next.islands, detail::checked_product(worlds, max_ipw), bytes);
      allocate(next.buckets[0], detail::checked_product(worlds, max_ipw),
               bytes);
      if (capacity >= 9) {
        const auto b1_cap = detail::checked_product(
            worlds, std::min(max_ipw, capacity / 9));
        allocate(next.buckets[1], b1_cap, bytes);
        allocate(next.hard_buckets[0], b1_cap, bytes);
      }
      if (capacity >= 17) {
        const auto wide_cap = detail::checked_product(
            worlds, std::min(max_ipw, capacity / 17));
        allocate(next.buckets[2], wide_cap, bytes);
        allocate(next.hard_buckets[1], wide_cap, bytes);
        const std::size_t active_blocks = std::min<std::size_t>(
            wide_cap, detail::articulated::wide_newton_blocks);
        if (active_blocks > 0) {
          allocate(next.wide_newton,
                   detail::checked_product(
                       active_blocks, detail::articulated::wide_newton_stride),
                   bytes);
        }
      }
      if (capacity >= 33) {
        const auto b3_cap = detail::checked_product(
            worlds, std::min(max_ipw, capacity / 33));
        allocate(next.buckets[3], b3_cap, bytes);
        allocate(next.hard_buckets[2], b3_cap, bytes);
      }
      allocate(next.bucket_counts, 8, bytes);
      if (aba_islands.num_trees > 64) {
        allocate(next.uf_scratch,
                 detail::checked_product(worlds, 7 * aba_islands.num_trees),
                 bytes);
      }
    } catch (...) {
      cudaFree(next.contact_order);
      cudaFree(next.islands);
      for (int b = 0; b < 4; ++b) {
        cudaFree(next.buckets[b]);
      }
      for (int h = 0; h < 3; ++h) {
        cudaFree(next.hard_buckets[h]);
      }
      cudaFree(next.bucket_counts);
      cudaFree(next.uf_scratch);
      cudaFree(next.wide_newton);
      throw;
    }
    release_aba_islands();
    aba_islands = next;
    aba_island_bytes = bytes;
    contact_allocated_bytes += bytes;
    release_contact_graphs();
  }

  void ensure_aba_fp64_work() {
    if (!body_work) {
      allocate(body_work, count, allocated_bytes);
    }
    if (!aba_failed) {
      allocate(aba_failed, worlds, allocated_bytes);
    }
    if (!aba_fp32_failed) {
      allocate(aba_fp32_failed, 1, allocated_bytes);
    }
  }

  void ensure_aba_buffers(int capacity, bool both_results,
                          bool need_fp64_fallback, bool need_sleep) {
    if (!pgs_matrix && !pgs_matrix32 && capacity >= 2 && capacity <= 4 &&
        aba_islands.num_trees <= 1 && !need_sleep) {
      const auto entries =
          detail::checked_product(worlds, detail::articulated::tile_size);
      if (body_work32) allocate(pgs_matrix32, entries, allocated_bytes);
      else allocate(pgs_matrix, entries, allocated_bytes);
      release_contact_graphs();
    }
    if (need_sleep) {
      ensure_aba_sleep();
    }
    ensure_aba_islands(capacity, need_sleep);
    const auto grow_results = [&](detail::articulated::Results &res) {
      if (res.capacity < capacity) {
        detail::Vector *next = nullptr;
        detail::articulated::WarmKey *next_keys = nullptr;
        std::size_t added = 0;
        try {
          const auto slots = detail::checked_product(worlds, capacity);
          allocate(next, slots, added);
          allocate(next_keys, slots, added);
        } catch (...) {
          cudaFree(next);
          cudaFree(next_keys);
          throw;
        }
        contact_allocated_bytes += added;
        contact_allocated_bytes -=
            worlds * res.capacity * (sizeof(*next) + sizeof(*next_keys));
        cudaFree(res.impulses);
        cudaFree(res.keys);
        res.impulses = next;
        res.keys = next_keys;
        res.capacity = capacity;
        release_contact_graphs();
      }
    };
    grow_results(scratch);
    if (both_results) {
      grow_results(committed);
    }
    if (body_work32 && !aba_wide_limit_fp32) {
      aba_wide_limit_fp32 =
          detail::articulated::configure_wide_limit(device, /*fp32=*/true);
    }
    if ((!body_work32 || options.direct_fallback) && !aba_wide_limit_fp64) {
      aba_wide_limit_fp64 =
          detail::articulated::configure_wide_limit(device, /*fp32=*/false);
    }
    if (body_work32 && options.direct_fallback && !aba_failed) {
      allocate(aba_failed, worlds, allocated_bytes);
    }
    if (need_fp64_fallback && body_work32 && options.direct_fallback) {
      ensure_aba_fp64_work();
    }
  }

  void submit_aba_async(double dt, detail::Vector gravity,
                        DeviceContactBatch input, ContactSolverOptions config,
                        bool clear_failure) {
    if (clear_failure) {
      check(cudaMemsetAsync(failure, 0, sizeof(*failure), stream),
            "Clear ABA status");
    }
    const bool use_fp64_fallback = body_work32 && options.direct_fallback;
    if (use_fp64_fallback) {
      check(cudaMemsetAsync(aba_failed, 0, worlds * sizeof(int), stream),
            "Clear ABA FP32 failure mask");
      check(cudaMemsetAsync(aba_fp32_failed, 0, sizeof(int), stream),
            "Clear ABA FP32 failure flag");
      detail::articulated::LaunchOptions fp32_opts{};
      fp32_opts.world_failed = aba_failed;
      fp32_opts.allow_fallback_tol = false;
      fp32_opts.wide_limit = aba_wide_limit_fp32;
      detail::articulated::launch(
          {nodes, properties, int(model.bodies.size()), worlds, 0, current,
           forces, candidate, body_work32, dt, gravity, aba_drives},
          input, config, scratch, committed, dofs, chain_levels.data(),
          int(chain_levels.size()) - 1, pgs_matrix32, aba_islands,
          aba_fp32_failed, stream, fp32_opts);
      detail::articulated::LaunchOptions fp64_opts{};
      fp64_opts.only = aba_failed;
      fp64_opts.only_any = aba_fp32_failed;
      fp64_opts.allow_fallback_tol = true;
      fp64_opts.mark_used_fallback = true;
      fp64_opts.wide_limit = aba_wide_limit_fp64;
      detail::articulated::launch(
          {nodes, properties, int(model.bodies.size()), worlds, 0, current,
           forces, candidate, body_work, dt, gravity, aba_drives},
          input, config, scratch, committed, dofs, chain_levels.data(),
          int(chain_levels.size()) - 1, static_cast<double *>(nullptr),
          aba_islands, &failure->solve, stream, fp64_opts);
    } else if (body_work32) {
      detail::articulated::LaunchOptions fp32_opts{};
      fp32_opts.allow_fallback_tol = true;
      fp32_opts.wide_limit = aba_wide_limit_fp32;
      detail::articulated::launch(
          {nodes, properties, int(model.bodies.size()), worlds, 0, current,
           forces, candidate, body_work32, dt, gravity, aba_drives},
          input, config, scratch, committed, dofs, chain_levels.data(),
          int(chain_levels.size()) - 1, pgs_matrix32, aba_islands,
          &failure->solve, stream, fp32_opts);
    } else {
      detail::articulated::LaunchOptions fp64_opts{};
      fp64_opts.allow_fallback_tol = true;
      fp64_opts.wide_limit = aba_wide_limit_fp64;
      detail::articulated::launch(
          {nodes, properties, int(model.bodies.size()), worlds, 0, current,
           forces, candidate, body_work, dt, gravity, aba_drives},
          input, config, scratch, committed, dofs, chain_levels.data(),
          int(chain_levels.size()) - 1, pgs_matrix, aba_islands,
          &failure->solve, stream, fp64_opts);
    }
    check(cudaGetLastError(), "Launch ABA/PGS");
  }

  void throw_aba_failure(int failed, const ArticulatedSolveReport *source,
                         const char *prefix) {
    ArticulatedSolveReport report{};
    check(cudaMemcpy(&report, source + (failed - 1), sizeof(report),
                     cudaMemcpyDeviceToHost),
          "Read failed ABA world");
    std::ostringstream message;
    message << prefix << ": world=" << failed - 1
            << ", contacts=" << report.contacts
            << ", iterations=" << report.iterations
            << ", redistribution=" << report.redistribution_iterations
            << ", feasibility=" << report.feasibility_error
            << ", complementarity=" << report.complementarity_error
            << ", friction=" << report.friction_error;
    throw std::runtime_error(message.str());
  }

  void advance_articulated(double dt, detail::Vector gravity,
                           DeviceContactBatch input,
                           ContactSolverOptions config) {
    if (config.friction_model != ContactFrictionModel::Coulomb) {
      throw std::invalid_argument("CUDA ABA/PGS requires Coulomb friction");
    }
    ensure_aba_buffers(input.capacity, /*both_results=*/false,
                       /*need_fp64_fallback=*/false, config.enable_sleeping);
    const Vec3 gvec{gravity.x, gravity.y, gravity.z};
    if (config.enable_sleeping) {
      if (!aba_sleep_gravity_set || aba_sleep_gravity != gvec) {
        reset_aba_sleep();
        aba_sleep_gravity = gvec;
        aba_sleep_gravity_set = true;
      }
    }
    const auto run_pass = [&](const int *only) -> int {
      check(cudaMemsetAsync(failure, 0, sizeof(*failure), stream),
            "Clear ABA status");
      if (body_work32 && options.direct_fallback) {
        check(cudaMemsetAsync(aba_failed, 0, worlds * sizeof(int), stream),
              "Clear ABA FP32 failure mask");
        detail::articulated::LaunchOptions fp32_opts{};
        fp32_opts.only = only;
        fp32_opts.world_failed = aba_failed;
        fp32_opts.allow_fallback_tol = false;
        fp32_opts.wide_limit = aba_wide_limit_fp32;
        detail::articulated::launch(
            {nodes, properties, int(model.bodies.size()), worlds, 0, current,
             forces, candidate, body_work32, dt, gravity, aba_drives},
            input, config, scratch, committed, dofs, chain_levels.data(),
            int(chain_levels.size()) - 1, pgs_matrix32, aba_islands,
            &failure->solve, stream, fp32_opts);
        check(cudaGetLastError(), "Launch ABA/PGS FP32");
        int failed = 0;
        check(cudaMemcpyAsync(&failed, &failure->solve, sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              "Read ABA FP32 status");
        check(cudaStreamSynchronize(stream), "Finish ABA FP32 pass");
        if (!failed) {
          return 0;
        }
        // Retry only the failed worlds in FP64.
        ensure_aba_fp64_work();
        check(cudaMemsetAsync(failure, 0, sizeof(*failure), stream),
              "Clear ABA FP64 fallback status");
        detail::articulated::LaunchOptions fp64_opts{};
        fp64_opts.only = aba_failed;
        fp64_opts.allow_fallback_tol = true;
        fp64_opts.mark_used_fallback = true;
        fp64_opts.wide_limit = aba_wide_limit_fp64;
        detail::articulated::launch(
            {nodes, properties, int(model.bodies.size()), worlds, 0, current,
             forces, candidate, body_work, dt, gravity, aba_drives},
            input, config, scratch, committed, dofs, chain_levels.data(),
            int(chain_levels.size()) - 1, static_cast<double *>(nullptr),
            aba_islands, &failure->solve, stream, fp64_opts);
        check(cudaGetLastError(), "Launch ABA/PGS FP64 fallback");
        failed = 0;
        check(cudaMemcpyAsync(&failed, &failure->solve, sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              "Read ABA FP64 fallback status");
        check(cudaStreamSynchronize(stream), "Finish ABA FP64 fallback");
        return failed;
      }
      detail::articulated::LaunchOptions lopts{};
      lopts.only = only;
      lopts.allow_fallback_tol = true;
      lopts.wide_limit =
          body_work32 ? aba_wide_limit_fp32 : aba_wide_limit_fp64;
      if (body_work32) {
        detail::articulated::launch(
            {nodes, properties, int(model.bodies.size()), worlds, 0, current,
             forces, candidate, body_work32, dt, gravity, aba_drives},
            input, config, scratch, committed, dofs, chain_levels.data(),
            int(chain_levels.size()) - 1, pgs_matrix32, aba_islands,
            &failure->solve, stream, lopts);
      } else {
        detail::articulated::launch(
            {nodes, properties, int(model.bodies.size()), worlds, 0, current,
             forces, candidate, body_work, dt, gravity, aba_drives},
            input, config, scratch, committed, dofs, chain_levels.data(),
            int(chain_levels.size()) - 1, pgs_matrix, aba_islands,
            &failure->solve, stream, lopts);
      }
      check(cudaGetLastError(), "Launch ABA/PGS");
      int failed = 0;
      check(cudaMemcpyAsync(&failed, &failure->solve, sizeof(int),
                            cudaMemcpyDeviceToHost, stream),
            "Read ABA status");
      check(cudaStreamSynchronize(stream), "Finish ABA step");
      return failed;
    };

    mark(0);
    int failed = run_pass(nullptr);
    limit_solves = 1;
    if (!failed && aba_bounded_drives > 0) {
      const auto check_clamps = [&](const int *only, bool single_flip) -> int {
        detail::articulated::check_drive_limits(
            nodes, aba_drives, int(model.bodies.size()), worlds, current,
            candidate, dt, only, nullptr, scratch, aba_clamp_changed,
            aba_changed_count, single_flip, stream);
        check(cudaGetLastError(), "Check ABA drive limits");
        int changed = 0;
        check(cudaMemcpyAsync(&changed, aba_changed_count, sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              "Read ABA drive clamp status");
        check(cudaStreamSynchronize(stream), "Finish ABA drive clamp check");
        return changed;
      };
      int changed = check_clamps(nullptr, /*single_flip=*/false);
      while (!failed && changed > 0 &&
             limit_solves <= config.drive_limit_passes) {
        ++limit_solves;
        failed = run_pass(aba_clamp_changed);
        if (!failed) {
          changed = check_clamps(aba_clamp_changed,
                                 /*single_flip=*/limit_solves >= 3);
        }
      }
      if (!failed && changed > 0) {
        throw std::runtime_error("CUDA ABA drive limits did not settle");
      }
    }
    mark(1);
    if (failed) {
      throw_aba_failure(failed, scratch.reports,
                        "CUDA ABA/PGS step was not committed");
    }
    StepTimings result;
    if (options.profile) {
      check(cudaStreamSynchronize(stream), "Sync ABA profile event");
      check(
          cudaEventElapsedTime(&result.decomposition_ms, events[0], events[1]),
          "Read ABA timing");
    }
    std::swap(scratch, committed);
    aba_warm_ready = true;
    commit(dt, result);
  }

  static void release_contact_sparse(detail::JointWorkspace &target) {
    cudaFree(target.sparse.waves);
    cudaFree(target.sparse.columns);
    cudaFree(target.sparse.branches);
    cudaFree(target.sparse.substitutions);
    cudaFree(target.sparse.forward_paths);
    cudaFree(target.sparse.couplings);
    cudaFree(target.sparse.updates);
    cudaFree(target.sparse.residual_rows);
    cudaFree(target.sparse.terms);
    cudaFree(target.sparse.body_offsets);
    cudaFree(target.sparse.endpoints);
    cudaFree(target.sparse.scratch);
    cudaFree(target.matrix);
    cudaFree(target.jacobian.data);
    cudaFree(target.pairs);
    target = {};
  }

  void ensure_contact_sparse() {
    if (!rows || ws.sparse.wave_count || contact_jw.sparse.wave_count ||
        matrix_free || nodes) {
      return;
    }
    const auto packed_model = detail::pack_model(model);
    const auto driven = detail::pack_drives(model, drives, true, false);
    const auto &packed_joints = driven.rows;
    std::vector<int> pairs;
    for (int i = 0; i < rows; ++i) {
      const auto &x = packed_joints[i];
      for (int j = 0; j <= i; ++j) {
        const auto &y = packed_joints[j];
        const auto shared = [&](int id) {
          return (id == y.a || id == y.b) && packed_model[id].inverse_mass > 0;
        };
        if (i == j || shared(x.a) || shared(x.b)) {
          pairs.push_back(i + rows * j);
        }
      }
    }
    auto plan = detail::plan_sparse(rows, pairs);
    detail::plan_forward_paths(rows, plan, hinge_rows);
    detail::plan_branch_panels(rows, plan, hinge_rows);
    pairs.swap(plan.pairs);
    std::vector<detail::RowCoupling> couplings;
    couplings.reserve(pairs.size());
    for (int pair : pairs) {
      couplings.push_back(detail::row_coupling(pair % rows, pair / rows,
                                               packed_joints, packed_model));
    }
    for (int &pair : pairs) {
      pair = pair % rows + max_joint_rows * (pair / rows);
    }
    plan.body_offsets.push_back(0);
    for (std::size_t body = 0; body < model.bodies.size(); ++body) {
      for (int r = 0; r < rows; r += ws.revolute_only ? hinge_rows : 1) {
        const auto &row = packed_joints[r];
        if (row.a == int(body) || row.b == int(body)) {
          plan.endpoints.push_back(2 * r + (row.b == int(body)));
        }
      }
      plan.body_offsets.push_back(static_cast<int>(plan.endpoints.size()));
    }
    detail::JointWorkspace next{};
    next.joint_count = ws.joint_count;
    std::copy_n(ws.offsets, max_joint_rows / 3 + 1, next.offsets);
    next.revolute_only = ws.revolute_only;
    next.pair_count = static_cast<int>(pairs.size());
    next.jacobian.worlds = worlds;
    next.rhs = ws.rhs;
    next.scale = ws.scale;
    next.impulses = ws.impulses;
    next.reports = ws.reports;
    std::size_t next_bytes = 0;
    try {
      const auto upload = [&](auto *&device_data, const auto &host) {
        if (host.empty()) {
          return;
        }
        allocate(device_data, host.size(), next_bytes);
        check(cudaMemcpyAsync(device_data, host.data(),
                              host.size() * sizeof(*device_data),
                              cudaMemcpyHostToDevice, stream),
              "Upload contact sparse joint plan");
      };
      upload(next.pairs, pairs);
      next.sparse.wave_count = static_cast<int>(plan.waves.size());
      next.sparse.branch_groups =
          int(plan.branches.size() / detail::max_branches);
      upload(next.sparse.branches, plan.branches);
      next.sparse.serial_rows = plan.serial_rows;
      upload(next.sparse.waves, plan.waves);
      upload(next.sparse.columns, plan.columns);
      upload(next.sparse.substitutions, plan.substitutions);
      upload(next.sparse.forward_paths, plan.forward_paths);
      upload(next.sparse.couplings, couplings);
      upload(next.sparse.updates, plan.updates);
      upload(next.sparse.residual_rows, plan.residual_rows);
      upload(next.sparse.terms, plan.terms);
      upload(next.sparse.body_offsets, plan.body_offsets);
      upload(next.sparse.endpoints, plan.endpoints);
      const auto entries = detail::checked_product(worlds, rows);
      const int components = next.revolute_only ? 6 : 9;
      allocate(next.jacobian.data, detail::checked_product(entries, components),
               next_bytes);
      allocate(next.matrix, detail::checked_product(worlds, next.pair_count),
               next_bytes);
    } catch (...) {
      release_contact_sparse(next);
      throw;
    }
    contact_jw = next;
    allocated_bytes += next_bytes;
  }

  void reserve_contacts(int stride) {
    if (contact_ws.stride >= stride) {
      return;
    }
    ensure_contact_sparse();
    const bool has_sparse =
        ws.sparse.wave_count || contact_jw.sparse.wave_count;
    detail::ContactWorkspace next;
    next.stride = stride;
    next.prefer_deferred = prefer_deferred;
    auto next_group_size = contact_group_size;
    if (prefer_deferred && worlds >= 32768 &&
        ws.sparse.serial_rows == 4 * hinge_rows) {
      // On SM 12.0, larger groups amortize launches for the small
      // direct-column solve. Limit extra scratch to 2,048 slots and revert
      // to 512 if a larger contact reservation outgrows this path.
      next_group_size = stride <= 72 && stride - rows <= 12 ? 768 : 512;
    }
    std::size_t next_bytes = 0;
    try {
      const auto slots =
          next_group_size ? next_group_size * contact_streams : worlds;
      const auto entries = detail::checked_product(slots, stride);
      const auto matrix_entries = detail::checked_product(entries, stride);
      if (has_sparse) {
        allocate(next.body_mask, slots, next_bytes);
      }
      allocate(next.ids, entries, next_bytes);
      allocate(next.rows, entries, next_bytes);
      allocate(next.matrix, matrix_entries, next_bytes);
      if (has_sparse) {
        // Missing joint pairs are permanent zeros. The contact kernel
        // supplies any additional zeros needed for full-system ADMM.
        check(cudaMemsetAsync(next.matrix, 0, matrix_entries * sizeof(double),
                              stream), "Clear contact matrix structural zeros");
      }
      allocate(next.factor, matrix_entries, next_bytes);
      allocate(next.rhs, entries, next_bytes);
      allocate(next.scale, entries, next_bytes);
      allocate(next.impulses, entries, next_bytes);
      allocate(next.reports, worlds, next_bytes);
      // Both buffers can be downloaded after a swap. Kernels write the
      // fields individually, so initialize padding as well at allocation.
      check(cudaMemsetAsync(next.reports, 0, worlds * sizeof(ContactSolveReport),
                            stream), "Initialize scratch contact reports");
      if (!committed_contact_reports) {
        allocate(committed_contact_reports, worlds, allocated_bytes);
        check(cudaMemsetAsync(committed_contact_reports, 0,
                              worlds * sizeof(ContactSolveReport), stream),
              "Initialize contact reports");
      }
      if (contact_streams > 1) {
        // Other streams may consume these zeros immediately after growth.
        check(cudaStreamSynchronize(stream), "Initialize contact groups");
      }
    } catch (...) {
      release_contacts(next);
      throw;
    }
    release_contacts(contact_ws);
    contact_ws = next;
    contact_allocated_bytes = next_bytes;
    contact_group_size = next_group_size;
  }

  void release_contact_graphs() noexcept {
    for (auto &exec : contact_graphs) {
      if (exec) {
        cudaGraphExecDestroy(exec);
        exec = nullptr;
      }
    }
    graph_base_current = nullptr;
    graph_contacts_ptr = nullptr;
    graph_capacity = -1;
  }

  ~Impl() { release(); }

  void release() noexcept {
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (stream) {
      cudaStreamSynchronize(stream);
    }
    release_contact_graphs();
    if (fork_event) {
      cudaEventDestroy(fork_event);
      fork_event = nullptr;
    }
    for (int i = 1; i < std::max(stream_count, contact_streams); ++i) {
      if (queues[i]) {
        cudaStreamDestroy(queues[i]);
      }
      if (ready[i]) {
        cudaEventDestroy(ready[i]);
      }
    }
    for (const auto &group : group_events) {
      for (auto event : group) {
        if (event) {
          cudaEventDestroy(event);
        }
      }
    }
    for (auto event : events) {
      if (event) {
        cudaEventDestroy(event);
      }
    }
    if (solver) {
      cusolverDnDestroy(solver);
    }
    if (solver_params) {
      cusolverDnDestroySyevjInfo(solver_params);
    }
    cudaFree(nodes);
    cudaFree(aba_dof_node);
    cudaFree(aba_tree_dof_offset);
    cudaFree(aba_tree_body_offset);
    cudaFree(aba_tree_bodies);
    release_aba_islands();
    cudaFree(aba_islands.tree_awake);
    cudaFree(aba_islands.tree_still);
    cudaFree(aba_islands.tree_sleep_contacts);
    cudaFree(aba_drives);
    cudaFree(aba_failed);
    cudaFree(aba_fp32_failed);
    cudaFree(aba_clamps);
    cudaFree(aba_clamp_changed);
    cudaFree(aba_changed_count);
    cudaFree(body_work32);
    cudaFree(pgs_matrix32);
    cudaFree(body_work);
    cudaFree(pgs_matrix);
    cudaFree(scratch.reports);
    cudaFree(scratch.impulses);
    cudaFree(scratch.keys);
    cudaFree(committed.reports);
    cudaFree(committed.impulses);
    cudaFree(committed.keys);
    cudaFree(solver_work);
    release_contacts(contact_ws);
    release_contact_sparse(contact_jw);
    release_matrix_free_contacts(mf_contact_ws);
    cudaFree(mf_committed_contact_impulses);
    release_matrix_free(mf_ws);
    cudaFree(mf_committed_impulses);
    cudaFree(committed_contact_reports);
    cudaFree(committed_reports);
    cudaFree(ws.reports);
    cudaFree(ws.sparse.waves);
    cudaFree(ws.sparse.columns);
    cudaFree(ws.sparse.branches);
    cudaFree(ws.sparse.substitutions);
    cudaFree(ws.sparse.forward_paths);
    cudaFree(ws.sparse.couplings);
    cudaFree(ws.sparse.updates);
    cudaFree(ws.sparse.residual_rows);
    cudaFree(ws.sparse.terms);
    cudaFree(ws.sparse.body_offsets);
    cudaFree(ws.sparse.endpoints);
    cudaFree(ws.sparse.scratch);
    cudaFree(ws.rejected);
    cudaFree(ws.info);
    cudaFree(ws.impulses);
    cudaFree(ws.scale);
    cudaFree(ws.rhs);
    cudaFree(ws.eigenvalues);
    cudaFree(ws.matrix);
    cudaFree(ws.pairs);
    cudaFree(ws.physical);
    cudaFree(ws.jacobian.data);
    cudaFree(ws.rows);
    cudaFree(joints);
    release_drives();
    cudaFree(failure);
    cudaFree(forces);
    cudaFree(candidate);
    cudaFree(current);
    cudaFree(observation_slots);
    cudaFree(properties);
    if (stream) {
      cudaStreamDestroy(stream);
    }
    if (previous >= 0) {
      cudaSetDevice(previous);
    }
  }
};

BatchSimulator::BatchSimulator(Model model, std::size_t worlds, int device,
                               JointSolverOptions options)
    : impl_(std::make_unique<Impl>(std::move(model), worlds, device, options)) {
}

BatchSimulator::~BatchSimulator() = default;

const Model &BatchSimulator::model() const { return impl_->model; }

std::size_t BatchSimulator::world_count() const { return impl_->worlds; }

std::size_t BatchSimulator::joint_row_count() const {
  return static_cast<std::size_t>(impl_->rows);
}

std::size_t BatchSimulator::workspace_bytes() const {
  return impl_->allocated_bytes + impl_->contact_allocated_bytes;
}

double BatchSimulator::time() const { return impl_->time; }

StepTimings BatchSimulator::timings() const { return impl_->timings; }

int BatchSimulator::drive_limit_solves() const { return impl_->limit_solves; }

void BatchSimulator::set_states(std::span<const State> states) {
  auto &p = *impl_;
  if (states.size() != p.worlds) {
    throw std::invalid_argument("State batch size does not match world count");
  }
  const auto packed = detail::pack_states(p.model, states);
  DeviceScope scope(p.device);
  check(cudaMemcpyAsync(p.candidate, packed.data(),
                        packed.size() * sizeof(double), cudaMemcpyHostToDevice,
                        p.stream),
        "Upload states");
  if (p.rows) {
    check(cudaMemsetAsync(p.committed_reports, 0,
                          p.worlds * sizeof(JointSolveReport), p.stream),
          "Reset joint reports");
    if (p.mf_committed_impulses) {
      check(cudaMemsetAsync(p.mf_committed_impulses, 0,
                            p.worlds * static_cast<std::size_t>(p.rows) *
                                sizeof(double),
                            p.stream),
            "Reset matrix-free joint impulses");
    }
  }
  if (p.nodes) {
    p.aba_warm_ready = false;
    p.reset_aba_sleep();
    check(cudaMemsetAsync(p.committed.reports, 0,
                          p.worlds * sizeof(*p.committed.reports), p.stream),
          "Reset ABA reports");
    if (p.aba_clamps && p.aba_bounded_drives > 0) {
      check(cudaMemsetAsync(p.aba_clamps, 0,
                            detail::checked_product(
                                static_cast<std::size_t>(p.aba_bounded_drives),
                                p.worlds),
                            p.stream),
            "Reset ABA drive clamps");
    }
  }
  if (p.committed_contact_reports) {
    p.contact_ws.older_valid = false;
    check(cudaMemsetAsync(p.committed_contact_reports, 0,
                          p.worlds * sizeof(ContactSolveReport), p.stream),
          "Reset contact reports");
    if (p.mf_committed_contact_impulses && p.mf_committed_contact_stride > 0) {
      check(cudaMemsetAsync(
                p.mf_committed_contact_impulses, 0,
                p.worlds *
                    static_cast<std::size_t>(p.mf_committed_contact_stride) *
                    sizeof(double),
                p.stream),
            "Reset matrix-free contact impulses");
    }
  }
  check(cudaStreamSynchronize(p.stream), "Finish state upload");
  p.release_contact_graphs();
  p.timings = {};
  std::swap(p.current, p.candidate);
}

std::vector<State> BatchSimulator::states() const {
  const auto &p = *impl_;
  std::vector<double> packed(p.count * detail::state_fields);
  DeviceScope scope(p.device);
  check(cudaMemcpyAsync(packed.data(), p.current,
                        packed.size() * sizeof(double), cudaMemcpyDeviceToHost,
                        p.stream),
        "Download states");
  check(cudaStreamSynchronize(p.stream), "Finish state download");
  return detail::unpack_states(p.model, p.worlds, packed);
}

void BatchSimulator::copy_pair_poses_to_device(
    BodyId a, BodyId b, double *destination,
    std::size_t destination_entries) const {
  const auto &p = *impl_;
  if (a < 0 || b < 0 || std::size_t(a) >= p.model.bodies.size() ||
      std::size_t(b) >= p.model.bodies.size()) {
    throw std::invalid_argument("Invalid body ID for GPU pose export");
  }
  if (!destination ||
      destination_entries != detail::checked_product(p.worlds, 14)) {
    throw std::invalid_argument("Invalid GPU pose export buffer size");
  }
  DeviceScope scope(p.device);
  cudaPointerAttributes attributes{};
  check(cudaPointerGetAttributes(&attributes, destination),
        "Inspect pose export buffer");
  if (attributes.type != cudaMemoryTypeDevice ||
      attributes.device != p.device) {
    throw std::invalid_argument(
        "Pose export requires memory on the simulator CUDA device");
  }
  RAPIDE_HINGE_CALL(p.hinge_rows, launch_copy_pair_poses)(p.current, p.count, p.worlds, a, b,
                                 destination, p.stream);
  check(cudaGetLastError(), "Export GPU body poses");
  check(cudaStreamSynchronize(p.stream), "Finish GPU pose export");
}

void BatchSimulator::copy_poses_to_device(
    double *destination, std::size_t destination_entries) const {
  const auto &p = *impl_;
  const std::size_t bodies = p.model.bodies.size();
  if (!destination ||
      destination_entries !=
          detail::checked_product(detail::checked_product(p.worlds, bodies),
                                  7)) {
    throw std::invalid_argument("Invalid GPU pose export buffer size");
  }
  DeviceScope scope(p.device);
  cudaPointerAttributes attributes{};
  check(cudaPointerGetAttributes(&attributes, destination),
        "Inspect pose export buffer");
  if (attributes.type != cudaMemoryTypeDevice ||
      attributes.device != p.device) {
    throw std::invalid_argument(
        "Pose export requires memory on the simulator CUDA device");
  }
  RAPIDE_HINGE_CALL(p.hinge_rows, launch_copy_poses)(
      p.current, p.count, p.worlds, bodies, destination, p.stream);
  check(cudaGetLastError(), "Export GPU body poses");
  check(cudaStreamSynchronize(p.stream), "Finish GPU pose export");
}

void BatchSimulator::copy_poses_to_device_async(
    double *destination, std::size_t destination_entries,
    cudaStream_t target_stream) const {
  const auto &p = *impl_;
  const std::size_t bodies = p.model.bodies.size();
  if (!destination ||
      destination_entries !=
          detail::checked_product(detail::checked_product(p.worlds, bodies),
                                  7)) {
    throw std::invalid_argument("Invalid GPU pose export buffer size");
  }
  DeviceScope scope(p.device);
  RAPIDE_HINGE_CALL(p.hinge_rows, launch_copy_poses)(
      p.current, p.count, p.worlds, bodies, destination,
      target_stream ? target_stream : p.stream);
  check(cudaGetLastError(), "Export GPU body poses async");
}

cudaStream_t BatchSimulator::stream() const { return impl_->stream; }

std::vector<JointSolveReport> BatchSimulator::joint_reports() const {
  const auto &p = *impl_;
  if (p.nodes) {
    throw std::logic_error("Use articulated_reports() for ABA/PGS");
  }
  std::vector<JointSolveReport> reports(p.worlds);
  if (p.rows) {
    DeviceScope scope(p.device);
    check(cudaMemcpyAsync(reports.data(), p.committed_reports,
                          reports.size() * sizeof(JointSolveReport),
                          cudaMemcpyDeviceToHost, p.stream),
          "Download joint reports");
    check(cudaStreamSynchronize(p.stream), "Finish joint report download");
  }
  return reports;
}

std::vector<double> BatchSimulator::joint_impulses() const {
  const auto &p = *impl_;
  if (!p.rows) {
    return {};
  }
  const std::size_t total =
      detail::checked_product(p.worlds, static_cast<std::size_t>(p.rows));
  std::vector<double> out(total, 0.);
  if (p.matrix_free) {
    DeviceScope scope(p.device);
    check(cudaMemcpyAsync(out.data(), p.mf_committed_impulses,
                          total * sizeof(double), cudaMemcpyDeviceToHost,
                          p.stream),
          "Download matrix-free joint impulses");
    check(cudaStreamSynchronize(p.stream),
          "Finish matrix-free joint impulse download");
    return out;
  }
  const auto reports = joint_reports();
  for (std::size_t w = 0; w < p.worlds; ++w) {
    std::copy_n(reports[w].impulses, p.rows,
                out.data() + w * static_cast<std::size_t>(p.rows));
  }
  return out;
}

std::vector<ContactSolveReport> BatchSimulator::contact_reports() const {
  const auto &p = *impl_;
  if (p.nodes) {
    throw std::logic_error("Use articulated_reports() for ABA/PGS");
  }
  std::vector<ContactSolveReport> reports(p.worlds);
  if (p.committed_contact_reports) {
    DeviceScope scope(p.device);
    check(cudaMemcpyAsync(reports.data(), p.committed_contact_reports,
                          reports.size() * sizeof(ContactSolveReport),
                          cudaMemcpyDeviceToHost, p.stream),
          "Download contact reports");
    check(cudaStreamSynchronize(p.stream), "Finish contact report download");
  }
  return reports;
}

ContactImpulseBatch BatchSimulator::contact_impulses() const {
  const auto &p = *impl_;
  const auto reports = contact_reports();
  ContactImpulseBatch out;
  out.offsets.reserve(reports.size() + 1);
  out.offsets.push_back(0);
  std::size_t total = 0;
  for (const auto &r : reports) {
    total += static_cast<std::size_t>(std::max(0, r.rows));
    out.offsets.push_back(total);
  }
  out.values.resize(total, 0.);
  if (p.matrix_free && p.mf_committed_contact_impulses &&
      p.mf_committed_contact_stride > 0 && total > 0) {
    const std::size_t stride =
        static_cast<std::size_t>(p.mf_committed_contact_stride);
    std::vector<double> flat(detail::checked_product(p.worlds, stride));
    DeviceScope scope(p.device);
    check(cudaMemcpyAsync(flat.data(), p.mf_committed_contact_impulses,
                          flat.size() * sizeof(double), cudaMemcpyDeviceToHost,
                          p.stream),
          "Download matrix-free contact impulses");
    check(cudaStreamSynchronize(p.stream),
          "Finish matrix-free contact impulse download");
    for (std::size_t w = 0; w < reports.size(); ++w) {
      const std::size_t n =
          std::min(static_cast<std::size_t>(std::max(0, reports[w].rows)),
                   stride);
      std::copy_n(flat.data() + w * stride, n,
                  out.values.data() + out.offsets[w]);
    }
    return out;
  }
  for (std::size_t w = 0; w < reports.size(); ++w) {
    const int n =
        std::min(std::max(0, reports[w].rows), max_constraint_rows);
    std::copy_n(reports[w].impulses, n, out.values.data() + out.offsets[w]);
  }
  return out;
}

std::vector<BatchSimulator::ArticulatedReport>
BatchSimulator::articulated_reports() const {
  const auto &p = *impl_;
  if (!p.nodes) {
    throw std::logic_error("articulated_reports() requires the ABA/PGS solver");
  }
  DeviceScope scope(p.device);
  std::vector<ArticulatedSolveReport> results(p.worlds);
  check(cudaMemcpy(results.data(), p.committed.reports,
                   results.size() * sizeof(ArticulatedSolveReport),
                   cudaMemcpyDeviceToHost),
        "Download ABA reports");
  int peak = 0;
  for (const auto &r : results) {
    peak = std::max(peak, r.contacts);
  }
  std::vector<detail::Vector> impulses(detail::checked_product(p.worlds, peak));
  if (peak) {
    check(cudaMemcpy(impulses.data(), p.committed.impulses,
                     impulses.size() * sizeof(detail::Vector),
                     cudaMemcpyDeviceToHost),
          "Download PGS impulses");
  }
  std::vector<ArticulatedReport> out(p.worlds);
  for (std::size_t w = 0; w < p.worlds; ++w) {
    out[w].solve = results[w];
    out[w].impulses.reserve(results[w].contacts);
    for (int i = 0; i < results[w].contacts; ++i) {
      out[w].impulses.push_back(
          detail::unpack_vector(impulses[i * p.worlds + w]));
    }
  }
  return out;
}

void BatchSimulator::step_with_contacts(double dt, DeviceContactBatch contacts,
                                        ContactSolverOptions options,
                                        const Vec3 &gravity) {
  auto &p = *impl_;
  if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite() ||
      !std::isfinite(p.time + dt) || contacts.capacity < 0 ||
      p.worlds > static_cast<std::size_t>(INT_MAX)) {
    throw std::invalid_argument("Invalid contact timestep or batch capacity");
  }
  for (double beta : {options.joint_baumgarte, options.contact_baumgarte}) {
    if (!std::isfinite(beta) || beta < 0 || beta > 1) {
      throw std::invalid_argument("Invalid contact Baumgarte factor");
    }
  }
  for (double tolerance : {options.tolerance, options.impulse_tolerance}) {
    if (!std::isfinite(tolerance) || tolerance <= 0) {
      throw std::invalid_argument("Invalid contact tolerance");
    }
  }
  if (!std::isfinite(options.penalty) || options.penalty < 1e-8 ||
      options.penalty > 1e8 || !std::isfinite(options.drive_limit_penalty) ||
      options.drive_limit_penalty < 1e-8 || options.drive_limit_penalty > 1e8 ||
      options.drive_limit_passes < 0 ||
      !std::isfinite(options.position_slop) ||
      options.position_slop < 0 || !std::isfinite(options.fallback_tolerance) ||
      options.fallback_tolerance < 0 || options.max_iterations < 1 ||
      options.max_iterations > 1000000 ||
      !std::isfinite(options.sleep_linear_threshold) ||
      options.sleep_linear_threshold < 0 ||
      !std::isfinite(options.sleep_angular_threshold) ||
      options.sleep_angular_threshold < 0 || options.sleep_steps < 1 ||
      (options.friction_model != ContactFrictionModel::Coulomb &&
       options.friction_model != ContactFrictionModel::ConvexCone) ||
      (options.matrix_free_method != MatrixFreeContactMethod::ADMM &&
       options.matrix_free_method !=
           MatrixFreeContactMethod::ProjectedTwistSweep) ||
      options.matrix_free_inner_max_iterations < 1 ||
      options.matrix_free_inner_max_iterations > 100000 ||
      !std::isfinite(options.matrix_free_inner_tolerance) ||
      options.matrix_free_inner_tolerance <= 0) {
    throw std::invalid_argument("Invalid contact ADMM options");
  }
  DeviceScope scope(p.device);
  check_device_pointer(contacts.counts, p.device);
  check_device_pointer(contacts.status, p.device);
  if (contacts.capacity) {
    check_device_pointer(contacts.contacts, p.device);
  }
  if (p.nodes) {
    p.advance_articulated(dt, detail::pack_vector(gravity), contacts, options);
    return;
  }
  if (p.matrix_free) {
    p.reserve_matrix_free_contacts(contacts.capacity,
                                   options.matrix_free_mixed_precision);
    check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
          "Clear matrix-free contact status");
    auto cws = p.mf_contact_ws;
    cws.previous = options.warm_start ? p.committed_contact_reports : nullptr;
    cws.previous_impulses =
        options.warm_start ? p.mf_committed_contact_impulses : nullptr;
    cws.previous_stride = p.mf_committed_contact_stride;
    int event_count = 0;
    check(detail::launch_matrix_free_contact_step(
              p.properties, static_cast<int>(p.model.bodies.size()), p.joints,
              p.rows, p.current, p.forces, p.candidate, p.worlds,
              detail::pack_vector(gravity), dt, contacts, options, cws, p.mf_ws,
              &p.failure->solve, p.stream,
              p.options.profile ? p.events : nullptr, event_count),
          "Launch matrix-free contact step");
    check(cudaGetLastError(), "Launch GPU matrix-free contact solve");
    detail::StepStatus status{};
    check(cudaMemcpyAsync(&status, p.failure, sizeof(status),
                          cudaMemcpyDeviceToHost, p.stream),
          "Read matrix-free contact status");
    check(cudaStreamSynchronize(p.stream), "Advance matrix-free contact batch");
    if (status.solve || status.integration) {
      std::vector<ContactSolveReport> reports(p.worlds);
      check(cudaMemcpy(reports.data(), p.mf_contact_ws.reports,
                       reports.size() * sizeof(ContactSolveReport),
                       cudaMemcpyDeviceToHost),
            "Read failed matrix-free contact diagnostics");
      std::ostringstream message;
      message << "CUDA contact step was not committed";
      for (std::size_t w = 0; w < reports.size(); ++w) {
        const auto &r = reports[w];
        if (r.status) {
          message << ": world=" << w << ", status=" << r.status
                  << ", iterations=" << r.iterations
                  << ", inner_iterations=" << r.inner_iterations
                  << ", primal=" << r.primal_error << ", dual=" << r.dual_error
                  << ", feasibility=" << r.feasibility_error
                  << ", complementarity=" << r.complementarity_error
                  << ", friction=" << r.friction_error;
          break;
        }
      }
      throw std::runtime_error(message.str());
    }
    StepTimings timings;
    if (p.options.profile && event_count >= 6) {
      check(cudaEventElapsedTime(&timings.rows_ms, p.events[0], p.events[1]),
            "Read contact assembly timing");
      check(cudaEventElapsedTime(&timings.matrix_ms, p.events[1], p.events[2]),
            "Read contact prep timing");
      check(cudaEventElapsedTime(&timings.decomposition_ms, p.events[2],
                                 p.events[3]),
            "Read contact solve timing");
      check(cudaEventElapsedTime(&timings.reconstruction_ms, p.events[3],
                                 p.events[4]),
            "Read contact recovery timing");
      check(cudaEventElapsedTime(&timings.integration_ms, p.events[4],
                                 p.events[5]),
            "Read contact integration timing");
    }
    std::swap(p.current, p.candidate);
    std::swap(p.committed_contact_reports, p.mf_contact_ws.reports);
    std::swap(p.mf_committed_contact_impulses, p.mf_contact_ws.impulses);
    if (p.rows) {
      std::swap(p.committed_reports, p.mf_ws.reports);
      std::swap(p.mf_committed_impulses, p.mf_ws.impulses);
    }
    p.time += dt;
    p.timings = timings;
    return;
  }
  // The collision buffer's pitch can be larger than the active manifold.
  // Clamp before multiplication. Assembly checks actual row counts on device.
  const int slots = std::min(contacts.capacity, max_constraint_rows);
  p.reserve_contacts(
      std::clamp(std::max(p.rows, p.bounded_rows) + 3 * slots, 1,
                 max_constraint_rows));
  const auto size = p.contact_group_size ? p.contact_group_size : p.worlds;
  // All groups launch the same stages, even when only a subset of
  // their worlds need the FP64 pass.
  int event_count = 0;
  // Scratch reports stop being valid history as soon as any group
  // writes. A failed submission must never seed a later attempt.
  const bool older_valid = std::exchange(p.contact_ws.older_valid, false);
  bool success = p.run_groups(size, p.contact_streams, [&](std::size_t start) {
    p.submit_contacts(start, detail::pack_vector(gravity), dt, contacts, options,
                      older_valid, event_count);
  });
  // Worlds whose set of held servos changed in the last pass.
  const auto changed = [&] {
    int count = 0;
    for (int i = 0; i < p.contact_streams; ++i) {
      count += p.group_results[i].saturated;
    }
    return count;
  };
  p.limit_solves = 1;
  while (success && changed() && p.limit_solves <= options.drive_limit_passes) {
    ++p.limit_solves;
    success = p.run_groups(size, p.contact_streams, [&](std::size_t start) {
      p.submit_contacts(start, detail::pack_vector(gravity), dt, contacts,
                        options, false, event_count);
    });
  }
  if (success && changed()) {
    ++p.limit_solves;
    int unused = 0;
    success = p.run_groups(size, p.contact_streams, [&](std::size_t start) {
      p.submit_contacts(start, detail::pack_vector(gravity), dt, contacts,
                        options, false, unused, true);
    });
  }
  if (!success) {
    std::vector<ContactSolveReport> reports(p.worlds);
    check(cudaMemcpy(reports.data(), p.contact_ws.reports,
                     reports.size() * sizeof(ContactSolveReport),
                     cudaMemcpyDeviceToHost),
          "Read failed contact solve diagnostics");
    std::ostringstream message;
    message << "CUDA contact step was not committed";
    for (std::size_t w = 0; w < reports.size(); ++w) {
      const auto &r = reports[w];
      if (r.status) {
        message << ": world=" << w << ", status=" << r.status
                << ", iterations=" << r.iterations
                << ", primal=" << r.primal_error << ", dual=" << r.dual_error
                << ", feasibility=" << r.feasibility_error
                << ", complementarity=" << r.complementarity_error
                << ", friction=" << r.friction_error
                << ", penalty=" << r.penalty;
        if (r.status == 1 && r.rows > p.contact_ws.stride) {
          const int frictional = p.rows + 3 * r.contacts;
          message << ": its " << r.contacts << " contacts need "
                  << p.rows + r.contacts << " solver rows without friction or "
                  << frictional << " with it";
          if (frictional > max_constraint_rows) {
            message << ", and this build allows " << max_constraint_rows
                    << "; rebuild with a larger RAPIDE_GPU_CONSTRAINT_ROWS "
                       "(see tools/gpu/constraint_rows.py)";
          } else {
            message << ", and the contact buffer's capacity reserves "
                    << p.contact_ws.stride;
          }
        }
        break;
      }
    }
    throw std::runtime_error(message.str());
  }
  StepTimings timings;
  if (p.options.profile) {
    // Assembly, one or two passes of elimination / ADMM / recovery,
    // then integration. Accumulate both passes into the same counters.
    float *pass[] = {&timings.matrix_ms, &timings.decomposition_ms,
                     &timings.reconstruction_ms};
    for (std::size_t start = 0; start < p.worlds; start += size) {
      const auto *events = p.contact_group_size
                               ? p.group_events[start / size].data()
                               : p.events;
      for (int i = 0; i + 1 < event_count; ++i) {
        float ms;
        check(cudaEventElapsedTime(&ms, events[i], events[i + 1]),
              "Read contact step timing");
        if (i == 0) {
          timings.rows_ms += ms;
        } else if (i + 2 == event_count) {
          timings.integration_ms += ms;
        } else {
          *pass[(i - 1) % 3] += ms;
        }
      }
    }
  }
  std::swap(p.current, p.candidate);
  std::swap(p.committed_contact_reports, p.contact_ws.reports);
  p.contact_ws.older_valid = true;
  if (p.rows) {
    std::swap(p.committed_reports, p.ws.reports);
  }
  p.time += dt;
  p.timings = timings;
}

void BatchSimulator::step_with_contacts_stream(
    double dt, int substeps,
    const std::function<DeviceContactBatch(cudaStream_t)> &detect,
    ContactSolverOptions options, const Vec3 &gravity, bool use_graph,
    bool sync_each_step) {
  auto &p = *impl_;
  if (substeps <= 0) {
    return;
  }
  if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite() ||
      !std::isfinite(p.time + dt) ||
      p.worlds > static_cast<std::size_t>(INT_MAX)) {
    throw std::invalid_argument("Invalid contact timestep or batch capacity");
  }
  for (double beta : {options.joint_baumgarte, options.contact_baumgarte}) {
    if (!std::isfinite(beta) || beta < 0 || beta > 1) {
      throw std::invalid_argument("Invalid contact Baumgarte factor");
    }
  }
  for (double tolerance : {options.tolerance, options.impulse_tolerance}) {
    if (!std::isfinite(tolerance) || tolerance <= 0) {
      throw std::invalid_argument("Invalid contact tolerance");
    }
  }
  if (!std::isfinite(options.position_slop) || options.position_slop < 0 ||
      !std::isfinite(options.fallback_tolerance) ||
      options.fallback_tolerance < 0 || options.max_iterations < 1 ||
      options.max_iterations > 1000000 || options.drive_limit_passes < 0 ||
      !std::isfinite(options.sleep_linear_threshold) ||
      options.sleep_linear_threshold < 0 ||
      !std::isfinite(options.sleep_angular_threshold) ||
      options.sleep_angular_threshold < 0 || options.sleep_steps < 1) {
    throw std::invalid_argument("Invalid contact solver options");
  }
  if (p.nodes) {
    if (options.friction_model != ContactFrictionModel::Coulomb) {
      throw std::invalid_argument("CUDA ABA/PGS requires Coulomb friction");
    }
    DeviceScope scope(p.device);
    const auto grav = detail::pack_vector(gravity);
    if (options.enable_sleeping &&
        (!p.aba_sleep_gravity_set || p.aba_sleep_gravity != gravity)) {
      p.ensure_aba_sleep();
      p.reset_aba_sleep();
      p.aba_sleep_gravity = gravity;
      p.aba_sleep_gravity_set = true;
    }
    // Bounded drives require dynamic active-set retry passes; run per-step
    // without extra host sync between collision detection and solve.
    if (p.aba_bounded_drives > 0) {
      for (int s = 0; s < substeps; ++s) {
        const auto contacts = detect(p.stream);
        check_device_pointer(contacts.counts, p.device);
        check_device_pointer(contacts.status, p.device);
        if (contacts.capacity) {
          check_device_pointer(contacts.contacts, p.device);
        }
        p.advance_articulated(dt, grav, contacts, options);
      }
      return;
    }
    const auto swap_aba = [&] {
      std::swap(p.current, p.candidate);
      std::swap(p.scratch, p.committed);
      p.aba_warm_ready = true;
      p.time += dt;
    };
    const auto check_aba_status = [&] {
      int failed = 0;
      check(cudaMemcpyAsync(&failed, &p.failure->solve, sizeof(int),
                            cudaMemcpyDeviceToHost, p.stream),
            "Read stream ABA status");
      check(cudaStreamSynchronize(p.stream), "Finish stream ABA steps");
      if (failed) {
        p.throw_aba_failure(failed, p.committed.reports,
                            "CUDA stream ABA step failed");
      }
    };
    const bool need_fp64_fallback = p.body_work32 && p.options.direct_fallback;
    // Warm up buffer allocations (both scratch and committed impulse slots)
    // and warm-start state before graph capture.
    if (!p.aba_warm_ready || (use_graph && !p.contact_graphs[0])) {
      const auto probe = detect(p.stream);
      if (probe.capacity < 0) {
        throw std::invalid_argument("Invalid contact batch capacity");
      }
      check_device_pointer(probe.counts, p.device);
      check_device_pointer(probe.status, p.device);
      if (probe.capacity) {
        check_device_pointer(probe.contacts, p.device);
      }
      p.ensure_aba_buffers(probe.capacity, /*both_results=*/true,
                           need_fp64_fallback, options.enable_sleeping);
      if (!p.aba_warm_ready) {
        p.submit_aba_async(dt, grav, probe, options, /*clear_failure=*/true);
        swap_aba();
        check_aba_status();
        --substeps;
      }
    }
    if (substeps <= 0) {
      return;
    }
    if (!use_graph) {
      if (!sync_each_step) {
        check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
              "Clear stream ABA status");
      }
      for (int s = 0; s < substeps; ++s) {
        const auto contacts = detect(p.stream);
        p.ensure_aba_buffers(contacts.capacity, /*both_results=*/true,
                             need_fp64_fallback, options.enable_sleeping);
        p.submit_aba_async(dt, grav, contacts, options,
                           /*clear_failure=*/sync_each_step);
        swap_aba();
        if (sync_each_step) {
          check_aba_status();
        }
      }
      if (!sync_each_step) {
        check_aba_status();
      }
      return;
    }
    const auto same_aba_opts = [&](const ContactSolverOptions &a,
                                   const ContactSolverOptions &b) {
      return a.joint_baumgarte == b.joint_baumgarte &&
             a.contact_baumgarte == b.contact_baumgarte &&
             a.position_slop == b.position_slop &&
             a.tolerance == b.tolerance &&
             a.max_iterations == b.max_iterations &&
             a.friction_model == b.friction_model &&
             a.warm_start == b.warm_start &&
             a.fallback_tolerance == b.fallback_tolerance &&
             a.enable_sleeping == b.enable_sleeping &&
             a.sleep_linear_threshold == b.sleep_linear_threshold &&
             a.sleep_angular_threshold == b.sleep_angular_threshold &&
             a.sleep_steps == b.sleep_steps;
    };
    if (!p.contact_graphs[0] || p.graph_dt != dt || p.graph_gravity != gravity ||
        !same_aba_opts(p.graph_opts, options)) {
      p.release_contact_graphs();
      check(cudaStreamSynchronize(p.stream), "Sync before ABA graph capture");
      p.graph_base_current = p.current;
      for (int parity = 0; parity < 2; ++parity) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(p.stream,
                                     cudaStreamCaptureModeThreadLocal),
              "Begin ABA contact graph capture");
        const auto contacts = detect(p.stream);
        p.submit_aba_async(dt, grav, contacts, options,
                           /*clear_failure=*/false);
        check(cudaStreamEndCapture(p.stream, &graph),
              "End ABA contact graph capture");
        check(cudaGraphInstantiate(&p.contact_graphs[parity], graph, 0),
              "Instantiate ABA contact graph");
        cudaGraphDestroy(graph);
        std::swap(p.current, p.candidate);
        std::swap(p.scratch, p.committed);
      }
      p.graph_dt = dt;
      p.graph_gravity = gravity;
      p.graph_opts = options;
    }
    check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
          "Clear ABA graph batch status");
    for (int s = 0; s < substeps; ++s) {
      const int parity = (p.current == p.graph_base_current) ? 0 : 1;
      check(cudaGraphLaunch(p.contact_graphs[parity], p.stream),
            "Launch ABA contact graph");
      swap_aba();
      if (sync_each_step) {
        check_aba_status();
      }
    }
    if (!sync_each_step) {
      check_aba_status();
    }
    return;
  }
  if (p.matrix_free || p.bounded_rows) {
    for (int s = 0; s < substeps; ++s) {
      const auto contacts = detect(p.stream);
      check(cudaStreamSynchronize(p.stream), "Sync fallback collision");
      step_with_contacts(dt, contacts, options, gravity);
    }
    return;
  }
  DeviceScope scope(p.device);
  const auto grav = detail::pack_vector(gravity);
  const auto swap_buffers = [&] {
    std::swap(p.current, p.candidate);
    std::swap(p.committed_contact_reports, p.contact_ws.reports);
    p.contact_ws.older_valid = true;
    if (p.rows) {
      std::swap(p.committed_reports, p.ws.reports);
    }
    p.time += dt;
  };
  const auto check_status = [&] {
    auto &results = p.group_results;
    check(cudaMemcpyAsync(results.data(), p.failure,
                          p.contact_streams * sizeof(detail::StepStatus),
                          cudaMemcpyDeviceToHost, p.stream),
          "Read stream contact status");
    check(cudaStreamSynchronize(p.stream), "Finish stream contact steps");
    for (int i = 0; i < p.contact_streams; ++i) {
      if (results[i].integration || results[i].solve) {
        std::vector<ContactSolveReport> reports(p.worlds);
        check(cudaMemcpy(reports.data(), p.committed_contact_reports,
                         reports.size() * sizeof(ContactSolveReport),
                         cudaMemcpyDeviceToHost),
              "Read failed stream contact diagnostics");
        std::ostringstream message;
        message << "CUDA stream contact step failed";
        for (std::size_t w = 0; w < reports.size(); ++w) {
          const auto &r = reports[w];
          if (r.status) {
            message << ": world=" << w << ", status=" << r.status
                    << ", iterations=" << r.iterations
                    << ", feasibility=" << r.feasibility_error
                    << ", complementarity=" << r.complementarity_error
                    << ", friction=" << r.friction_error;
            break;
          }
        }
        throw std::runtime_error(message.str());
      }
    }
  };
  const auto enqueue_step = [&](bool older_valid, bool clear_status) {
    const auto contacts = detect(p.stream);
    if (p.contact_streams > 1) {
      check(cudaEventRecord(p.fork_event, p.stream), "Record fork event");
      for (int i = 1; i < p.contact_streams; ++i) {
        check(cudaStreamWaitEvent(p.queues[i], p.fork_event),
              "Fork group stream");
      }
    }
    const auto size = p.contact_group_size ? p.contact_group_size : p.worlds;
    int event_count = 0;
    for (std::size_t start = 0; start < p.worlds; start += size) {
      p.submit_contacts(start, grav, dt, contacts, options, older_valid,
                        event_count, false, clear_status);
    }
    for (int i = 1; i < p.contact_streams; ++i) {
      check(cudaEventRecord(p.ready[i], p.queues[i]),
            "Record group completion");
      check(cudaStreamWaitEvent(p.stream, p.ready[i]), "Join group streams");
    }
  };

  // Warm up workspace allocation and warm-start history before graph capture.
  while (substeps > 0 && (!p.contact_ws.stride || (use_graph && !p.contact_ws.older_valid))) {
    const auto probe = detect(p.stream);
    const int slots = std::min(probe.capacity, max_constraint_rows);
    p.reserve_contacts(
        std::clamp(std::max(p.rows, p.bounded_rows) + 3 * slots, 1,
                   max_constraint_rows));
    check(cudaMemsetAsync(p.failure, 0,
                          p.contact_streams * sizeof(detail::StepStatus),
                          p.stream),
          "Clear warmup status");
    if (p.contact_streams > 1) {
      check(cudaEventRecord(p.fork_event, p.stream), "Record warmup fork");
      for (int i = 1; i < p.contact_streams; ++i) {
        check(cudaStreamWaitEvent(p.queues[i], p.fork_event),
              "Fork warmup stream");
      }
    }
    const auto size = p.contact_group_size ? p.contact_group_size : p.worlds;
    int event_count = 0;
    const bool older = std::exchange(p.contact_ws.older_valid, false);
    for (std::size_t start = 0; start < p.worlds; start += size) {
      p.submit_contacts(start, grav, dt, probe, options, older, event_count,
                        false, false);
    }
    for (int i = 1; i < p.contact_streams; ++i) {
      check(cudaEventRecord(p.ready[i], p.queues[i]), "Record warmup join");
      check(cudaStreamWaitEvent(p.stream, p.ready[i]), "Join warmup stream");
    }
    swap_buffers();
    check_status();
    --substeps;
    if (!use_graph && p.contact_ws.stride) {
      break;
    }
  }
  if (substeps <= 0) {
    return;
  }

  if (!use_graph) {
    if (!sync_each_step) {
      check(cudaMemsetAsync(p.failure, 0,
                            p.contact_streams * sizeof(detail::StepStatus),
                            p.stream),
            "Clear stream batch status");
    }
    for (int s = 0; s < substeps; ++s) {
      enqueue_step(p.contact_ws.older_valid, sync_each_step);
      swap_buffers();
      if (sync_each_step) {
        check_status();
      }
    }
    if (!sync_each_step) {
      check_status();
    }
    return;
  }

  const auto same_opts = [&](const ContactSolverOptions &a,
                             const ContactSolverOptions &b) {
    return a.joint_baumgarte == b.joint_baumgarte &&
           a.contact_baumgarte == b.contact_baumgarte &&
           a.position_slop == b.position_slop && a.tolerance == b.tolerance &&
           a.impulse_tolerance == b.impulse_tolerance &&
           a.penalty == b.penalty && a.max_iterations == b.max_iterations &&
           a.friction_model == b.friction_model &&
           a.warm_start == b.warm_start &&
           a.eliminate_joints == b.eliminate_joints &&
           a.mixed_elimination == b.mixed_elimination &&
           a.precision == b.precision &&
           a.fallback_tolerance == b.fallback_tolerance;
  };
  if (!p.contact_graphs[0] || p.graph_dt != dt || p.graph_gravity != gravity ||
      !same_opts(p.graph_opts, options)) {
    p.release_contact_graphs();
    check(cudaStreamSynchronize(p.stream), "Sync before graph capture");
    p.graph_base_current = p.current;
    for (int parity = 0; parity < 2; ++parity) {
      cudaGraph_t graph = nullptr;
      check(cudaStreamBeginCapture(p.stream, cudaStreamCaptureModeThreadLocal),
            "Begin contact graph capture");
      enqueue_step(/*older_valid=*/true, /*clear_status=*/false);
      check(cudaStreamEndCapture(p.stream, &graph),
            "End contact graph capture");
      check(cudaGraphInstantiate(&p.contact_graphs[parity], graph, 0),
            "Instantiate contact graph");
      cudaGraphDestroy(graph);
      std::swap(p.current, p.candidate);
      std::swap(p.committed_contact_reports, p.contact_ws.reports);
      if (p.rows) {
        std::swap(p.committed_reports, p.ws.reports);
      }
    }
    p.graph_dt = dt;
    p.graph_gravity = gravity;
    p.graph_opts = options;
  }

  check(cudaMemsetAsync(p.failure, 0,
                        p.contact_streams * sizeof(detail::StepStatus),
                        p.stream),
        "Clear graph batch status");
  for (int s = 0; s < substeps; ++s) {
    const int parity = (p.current == p.graph_base_current) ? 0 : 1;
    check(cudaGraphLaunch(p.contact_graphs[parity], p.stream),
          "Launch contact graph");
    swap_buffers();
    if (sync_each_step) {
      check(cudaStreamSynchronize(p.stream), "Sync contact graph step");
    }
  }
  check_status();
}

void BatchSimulator::observe_device(std::span<float> bodies,
                                    std::span<float> joints,
                                    cudaStream_t stream) const {
  auto &p = *impl_;
  if ((!bodies.empty() && bodies.size() != 13 * p.count) ||
      (!joints.empty() && joints.size() != 2 * p.worlds * p.model.joints.size())) {
    throw std::invalid_argument("Unexpected device observation size");
  }
  if (bodies.empty() && joints.empty()) return;
  DeviceScope scope(p.device);
  if (!bodies.empty()) check_device_pointer(bodies.data(), p.device);
  if (!joints.empty()) check_device_pointer(joints.data(), p.device);
  if (!p.observation_slots) {
    const auto &model = p.model;
    std::vector<detail::control::ObservationSlot> slots(
        std::max(model.bodies.size(), model.joints.size()));
    for (std::size_t i = 0; i < model.bodies.size(); ++i) {
      slots[i].com = detail::pack_vector(model.bodies[i].com);
    }
    for (std::size_t i = 0; i < model.joints.size(); ++i) {
      const auto &joint = model.joints[i];
      if (joint.type != JointType::Fixed && joint.type != JointType::Revolute &&
          joint.type != JointType::Prismatic) {
        throw std::invalid_argument("Controller observations require fixed, revolute or prismatic joints");
      }
      slots[i].joint = detail::pack_joint(model, joint);
      slots[i].fixed = joint.type == JointType::Fixed;
    }
    detail::control::ObservationSlot *device_slots = nullptr;
    std::size_t bytes = 0;
    allocate(device_slots, slots.size(), bytes);
    try {
      check(cudaMemcpyAsync(device_slots, slots.data(), bytes, cudaMemcpyHostToDevice, stream),
            "Upload controller layout");
      check(cudaStreamSynchronize(stream), "Finish controller layout");
    } catch (...) {
      cudaFree(device_slots);
      throw;
    }
    p.observation_slots = device_slots;
    p.allocated_bytes += bytes;
  }
  detail::control::observe(
      p.observation_slots, p.current, p.worlds, int(p.model.bodies.size()),
      int(p.model.joints.size()), bodies.empty() ? nullptr : bodies.data(),
      joints.empty() ? nullptr : joints.data(), stream);
  check(cudaGetLastError(), "Launch device observations");
  check(cudaStreamSynchronize(stream), "Finish device observations");
}

void BatchSimulator::set_joint_targets_device(std::span<const float> targets,
                                              cudaStream_t stream) {
  auto &p = *impl_;
  if (p.drives.empty() || targets.size() != p.drives.size() * p.worlds) {
    throw std::invalid_argument("Expected one device target per world and drive");
  }
  DeviceScope scope(p.device);
  check_device_pointer(targets.data(), p.device);
  auto *flag = &p.failure->solve;
  check(cudaMemsetAsync(flag, 0, sizeof(int), stream), "Clear target status");
  detail::control::targets(targets.data(), p.worlds, targets.size(),
                               p.drive_targets, flag, stream);
  check(cudaGetLastError(), "Launch device target validation and packing");
  int invalid = 0;
  check(cudaMemcpyAsync(&invalid, flag, sizeof(int), cudaMemcpyDeviceToHost,
                        stream), "Read target status");
  check(cudaStreamSynchronize(stream), "Finish device targets");
  if (invalid) throw std::invalid_argument("Nonfinite drive target");
}

void BatchSimulator::set_forces(std::span<const Forces> forces) {
  auto &p = *impl_;
  if (forces.size() != p.worlds) {
    throw std::invalid_argument("Force batch size does not match world count");
  }
  const auto packed = detail::pack_forces(p.model, forces);
  DeviceScope scope(p.device);
  check(cudaMemcpyAsync(p.forces, packed.data(), packed.size() * sizeof(double),
                        cudaMemcpyHostToDevice, p.stream),
        "Upload forces");
  check(cudaStreamSynchronize(p.stream), "Finish force upload");
}

void BatchSimulator::Impl::set_articulated_drives(std::span<const JointDrive> input) {
  std::vector<JointDrive> replacement(input.begin(), input.end());
  const auto forest = detail::articulated::plan(model);
  std::vector<detail::articulated::HingeDrive> table(forest.size());
  std::vector<double> values(detail::checked_product(input.size(), worlds));
  std::vector<int> children;
  std::vector<int> clamp_slot(forest.size(), -1);
  int bounded_count = 0;
  for (const auto &d : input) {
    validate_drive(model, d);
    const auto &j = model.joints[d.joint];
    if (j.type != JointType::Revolute && j.type != JointType::Prismatic) {
      throw std::invalid_argument(
          "ABA drives support revolute and prismatic joints");
    }
    const int child = forest[j.a].parent == j.b ? j.a : j.b;
    if (std::find(children.begin(), children.end(), child) != children.end()) {
      throw std::invalid_argument("Duplicate ABA joint drive");
    }
    std::fill_n(values.begin() + children.size() * worlds, worlds, d.target);
    children.push_back(child);
    table[child] = {nullptr, d.stiffness, d.damping, d.armature,
                    d.target_velocity, d.effort_limit, nullptr};
    if (std::isfinite(d.effort_limit)) {
      clamp_slot[child] = bounded_count++;
    }
  }
  DeviceScope scope(device);
  detail::articulated::HingeDrive *next = nullptr;
  double *targets = nullptr;
  signed char *next_clamps = nullptr;
  int *next_changed = nullptr;
  int *next_changed_count = nullptr;
  std::size_t bytes = 0;
  try {
    if (!input.empty()) {
      allocate(targets, values.size(), bytes);
      allocate(next, table.size(), bytes);
      if (bounded_count > 0) {
        const auto clamp_entries = detail::checked_product(
            static_cast<std::size_t>(bounded_count), worlds);
        allocate(next_clamps, clamp_entries, bytes);
        allocate(next_changed, worlds, bytes);
        allocate(next_changed_count, 1, bytes);
        check(cudaMemsetAsync(next_clamps, 0, clamp_entries, stream),
              "Clear ABA drive clamps");
      }
      for (std::size_t i = 0; i < children.size(); ++i) {
        const int child = children[i];
        table[child].targets = targets + i * worlds;
        if (clamp_slot[child] >= 0) {
          table[child].clamps =
              next_clamps + static_cast<std::size_t>(clamp_slot[child]) * worlds;
        }
      }
      check(cudaMemcpyAsync(targets, values.data(), values.size() * sizeof(double),
                            cudaMemcpyHostToDevice, stream), "Upload ABA targets");
      check(cudaMemcpyAsync(next, table.data(), table.size() * sizeof(*next),
                            cudaMemcpyHostToDevice, stream), "Upload ABA drives");
      check(cudaStreamSynchronize(stream), "Finish ABA drive upload");
    }
  } catch (...) {
    cudaFree(targets);
    cudaFree(next);
    cudaFree(next_clamps);
    cudaFree(next_changed);
    cudaFree(next_changed_count);
    throw;
  }
  release_contact_graphs();
  reset_aba_sleep();
  cudaFree(drive_targets);
  cudaFree(aba_drives);
  cudaFree(aba_clamps);
  cudaFree(aba_clamp_changed);
  cudaFree(aba_changed_count);
  drive_targets = targets;
  aba_drives = next;
  aba_clamps = next_clamps;
  aba_clamp_changed = next_changed;
  aba_changed_count = next_changed_count;
  aba_bounded_drives = bounded_count;
  drives = std::move(replacement);
  allocated_bytes = allocated_bytes - aba_drive_bytes + bytes;
  aba_drive_bytes = bytes;
}

void BatchSimulator::set_joint_drives(std::span<const JointDrive> drives) {
  if (impl_->nodes) {
    impl_->set_articulated_drives(drives);
    return;
  }
  // Drive rows change the joint sparsity, so rebuild the device plan and
  // carry over the committed states, forces and time.
  const auto &old = *impl_;
  const auto kept = states();
  std::vector<double> forces(old.count * detail::force_fields);
  {
    DeviceScope scope(old.device);
    check(cudaMemcpy(forces.data(), old.forces, forces.size() * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "Download forces");
  }
  auto next = std::make_unique<Impl>(
      old.model, old.worlds, old.device, old.requested,
      std::vector<JointDrive>(drives.begin(), drives.end()));
  next->time = old.time;
  impl_ = std::move(next);
  set_states(kept);
  DeviceScope scope(impl_->device);
  check(cudaMemcpy(impl_->forces, forces.data(), forces.size() * sizeof(double),
                   cudaMemcpyHostToDevice),
        "Restore forces");
}

void BatchSimulator::set_joint_targets(std::span<const double> targets) {
  auto &p = *impl_;
  const auto count = p.drives.size();
  if (!count || targets.size() != p.worlds * count) {
    throw std::invalid_argument("Expected one target per world and drive");
  }
  // Store by drive, then world, like the body state.
  std::vector<double> packed(targets.size());
  for (std::size_t w = 0; w < p.worlds; ++w) {
    for (std::size_t d = 0; d < count; ++d) {
      const double target = targets[w * count + d];
      if (!std::isfinite(target)) {
        throw std::invalid_argument("Nonfinite drive target");
      }
      packed[d * p.worlds + w] = target;
    }
  }
  DeviceScope scope(p.device);
  check(cudaMemcpyAsync(p.drive_targets, packed.data(),
                        packed.size() * sizeof(double), cudaMemcpyHostToDevice,
                        p.stream),
        "Upload drive targets");
  check(cudaStreamSynchronize(p.stream), "Finish drive target upload");
}

void BatchSimulator::step(double dt, const Vec3 &gravity) {
  auto &p = *impl_;
  if (!p.nodes && !p.drives.empty()) {
    throw std::logic_error("Joint drives need step_with_contacts");
  }
  if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite() ||
      !std::isfinite(p.time + dt)) {
    throw std::invalid_argument(
        "Invalid timestep, gravity, or accumulated time");
  }
  DeviceScope scope(p.device);
  if (p.nodes) {
    ContactSolverOptions config;
    config.joint_baumgarte = p.options.baumgarte_factor;
    config.tolerance = p.options.velocity_tolerance;
    p.advance_articulated(dt, detail::pack_vector(gravity), {}, config);
    return;
  }
  if (p.group_size) {
    p.commit(dt, p.advance_groups(dt, detail::pack_vector(gravity)));
    return;
  }
  if (p.matrix_free && p.rows) {
    check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
          "Clear step status");
    p.mark(0);
    check(detail::launch_matrix_free_assemble(
              p.properties, p.joints, p.current, p.forces, p.candidate, p.count,
              p.worlds, detail::pack_vector(gravity), dt, p.options, p.mf_ws,
              p.stream, p.events[1]),
          "Assemble matrix-free joint system");
    p.mark(2);
    check(cudaGetLastError(), "Assemble matrix-free joint system");
    detail::launch_matrix_free_solve(p.properties, p.joints, p.worlds,
                                     p.options, p.mf_ws, p.failure, p.stream);
    check(cudaGetLastError(), "Launch matrix-free joint solver");
    p.mark(3);
    p.mark(4);
    detail::launch_matrix_free_apply(p.properties, p.candidate, p.count,
                                     p.worlds, dt, p.mf_ws, p.failure,
                                     p.stream);
    if (p.tree.count) {
      RAPIDE_HINGE_CALL(p.hinge_rows, launch_hinge_projection)
      (p.joints, p.tree, p.candidate, p.count, p.worlds, p.worlds, p.failure,
       p.stream);
    }
    p.mark(5);
    check(cudaGetLastError(), "Launch matrix-free integration");
    detail::StepStatus failed{};
    check(cudaMemcpyAsync(&failed, p.failure, sizeof(failed),
                          cudaMemcpyDeviceToHost, p.stream),
          "Read matrix-free step status");
    check(cudaStreamSynchronize(p.stream), "Advance matrix-free CUDA batch");
    if (failed.solve || failed.integration) {
      throw std::runtime_error("CUDA integration or joint solve failed; "
                               "batch step was not committed");
    }
    StepTimings timings;
    if (p.options.profile) {
      check(cudaEventElapsedTime(&timings.rows_ms, p.events[0], p.events[1]),
            "Read row timing");
      check(cudaEventElapsedTime(&timings.matrix_ms, p.events[1], p.events[2]),
            "Read preconditioner setup timing");
      check(cudaEventElapsedTime(&timings.decomposition_ms, p.events[2],
                                 p.events[3]),
            "Read matrix-free solve timing");
      check(cudaEventElapsedTime(&timings.reconstruction_ms, p.events[3],
                                 p.events[4]),
            "Read reconstruction timing");
      check(cudaEventElapsedTime(&timings.integration_ms, p.events[4],
                                 p.events[5]),
            "Read integration timing");
    }
    p.commit(dt, timings);
    return;
  }
  check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
        "Clear step status");
  if (p.rows) {
    p.mark(0);
    check(RAPIDE_HINGE_CALL(p.hinge_rows, launch_joint_system)(p.properties, p.joints, p.rows, p.current,
                                      p.forces, p.candidate, p.count, p.worlds,
                                      detail::pack_vector(gravity), dt,
                                      p.options, p.ws, p.stream, p.events[1]),
          "Record joint row timing");
    p.mark(2);
    check(cudaGetLastError(), "Assemble batched joint systems");
    p.ws.clear_prefix = 0;
  }

  // Submit solve and integration together. A rejected solve leaves the
  // prediction untouched. A failed integration is terminal for this step.
  // Sparse retries finish on device. Only the small systems can proceed
  // to Eigen, which needs a host-side count and a dense workspace.
  const bool can_retry_eigen = p.ws.rejected && !p.ws.sparse.wave_count;
  bool eigen = p.options.solver == JointSolver::Eigen;
  auto active = p.worlds;
  auto attempt = p.ws;
  for (;;) {
    if (!p.rows) {
      p.mark(4);
      RAPIDE_HINGE_CALL(p.hinge_rows, launch_integrate)(p.properties, p.current, p.forces, p.candidate,
                               p.count, p.worlds, detail::pack_vector(gravity),
                               dt, &p.failure->integration, p.stream);
    } else if (eigen) {
      // cuSOLVER replaces even structural zeros with eigenvectors. Restore
      // them on the next assembly, including after a rolled-back step.
      p.ws.clear_prefix = active;
      if (attempt.selection) {
        // Pack only rejected systems into the front of the matrix buffer.
        // Accepted worlds need just their saved impulses for integration.
        attempt.clear_prefix = active;
        attempt.physical = nullptr;
        check(RAPIDE_HINGE_CALL(p.hinge_rows, launch_dense_joint_matrix)(p.properties, p.joints, p.rows,
                                                active, attempt, p.stream),
              "Rebuild dense matrix for eigen retry");
        check(cudaGetLastError(), "Assemble eigen retry matrix");
      }
      check(cusolverDnDsyevjBatched(
                p.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                p.rows, p.ws.matrix, p.rows, p.ws.eigenvalues, p.solver_work,
                p.solver_work_size, p.ws.info, p.solver_params,
                static_cast<int>(active)),
            "Solve batched joint systems");
      p.mark(3);
      RAPIDE_HINGE_CALL(p.hinge_rows, launch_joint_solution)(p.properties, p.joints, p.rows, active,
                                    p.options, attempt, &p.failure->solve,
                                    p.stream);
      check(cudaGetLastError(), "Reconstruct eigen impulses");
    } else {
      RAPIDE_HINGE_CALL(p.hinge_rows, launch_joint_warp)(p.rows, p.worlds, p.options, p.ws, p.failure,
                                p.stream);
      check(cudaGetLastError(), "Launch warp joint solver");
      p.mark(3);
    }
    if (p.rows) {
      p.mark(4);
      RAPIDE_HINGE_CALL(p.hinge_rows, launch_joint_apply)(p.properties, p.joints, p.rows, p.candidate,
                                 p.count, p.worlds, dt, p.ws, p.failure,
                                 p.stream);
      if (p.tree.count) {
        RAPIDE_HINGE_CALL(p.hinge_rows, launch_hinge_projection)(p.joints, p.tree, p.candidate, p.count,
                                        p.worlds, p.worlds, p.failure, p.stream);
      }
    }
    p.mark(5);
    check(cudaGetLastError(), "Launch batched integration");
    detail::StepStatus failed{};
    check(cudaMemcpyAsync(&failed, p.failure, sizeof(failed),
                          cudaMemcpyDeviceToHost, p.stream),
          "Read step status");
    check(cudaStreamSynchronize(p.stream), "Advance CUDA batch");
    if (!failed.solve && !failed.integration) {
      break;
    }
    if (failed.integration || !can_retry_eigen || eigen) {
      throw std::runtime_error("CUDA integration or joint solve failed; "
                               "batch step was not committed");
    }
    active = static_cast<std::size_t>(failed.solve);
    attempt.selection = p.ws.rejected;
    eigen = true;
    check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
          "Clear step status for fallback");
  }
  StepTimings timings;
  if (p.options.profile) {
    if (p.rows) {
      check(cudaEventElapsedTime(&timings.rows_ms, p.events[0], p.events[1]),
            "Read row timing");
      check(cudaEventElapsedTime(&timings.matrix_ms, p.events[1], p.events[2]),
            "Read matrix timing");
      check(cudaEventElapsedTime(&timings.decomposition_ms, p.events[2],
                                 p.events[3]),
            "Read decomposition timing");
      check(cudaEventElapsedTime(&timings.reconstruction_ms, p.events[3],
                                 p.events[4]),
            "Read reconstruction timing");
    }
    check(
        cudaEventElapsedTime(&timings.integration_ms, p.events[4], p.events[5]),
        "Read integration timing");
  }
  p.commit(dt, timings);
}

struct ExactScene::Impl {
  std::vector<std::unique_ptr<BatchSimulator>> batches;
  detail::SceneView view;
  std::size_t worlds, bytes = 0;
  int device, body_count = 1, linked = 0;
  ContactSolveReport *committed = nullptr;
  int *status = nullptr; // split, linked solve, count of linked worlds
  bool history = false;

  BatchSimulator::Impl &batch(int t) const { return *batches.at(t)->impl_; }

  Impl(std::vector<SceneRobot> robots, std::size_t count, int linked, int id)
      : worlds(count), device(id) {
    if (robots.empty() || robots.size() > detail::max_robot_types || !count ||
        count > INT_MAX || linked < 1 || 3 * linked > max_constraint_rows) {
      throw std::invalid_argument("Invalid scene size");
    }
    view.types = int(robots.size());
    view.worlds = int(count);
    view.capacity = linked;
    for (int t = 0; t < view.types; ++t) {
      const auto &r = robots[t];
      if (r.copies < 1 || r.contacts < 1 || r.model.bodies.size() < 2) {
        throw std::invalid_argument("Invalid scene robot");
      }
      for (std::size_t b = 0; b < r.model.bodies.size(); ++b) {
        if (r.model.bodies[b].dynamic() != (b > 0)) {
          throw std::invalid_argument("Scene robots need body 0 as their only fixed body");
        }
      }
      auto &v = view.robot[t];
      v.copies = r.copies;
      v.moving = int(r.model.bodies.size()) - 1;
      v.joints = int(r.model.joints.size());
      v.first_body = body_count;
      v.first_robot = view.robots;
      v.capacity = r.contacts;
      body_count += v.copies * v.moving;
      view.robots += v.copies;
      // Linked solves need the sparse elimination at any number of rows.
      JointSolverOptions config;
      if (!r.model.joints.empty()) {
        config.solver = JointSolver::SparseDirect;
      }
      batches.push_back(std::make_unique<BatchSimulator>(
          r.model, detail::checked_product(count, r.copies), id, config));
      whole(t);
    }
    if (view.robots > detail::max_scene_robots) {
      throw std::invalid_argument("A scene holds at most 32 robots");
    }
    DeviceScope scope(device);
    try {
      for (int t = 0; t < view.types; ++t) {
        auto &v = view.robot[t];
        const auto n = count * v.copies;
        allocate(v.contacts, detail::checked_product(n, v.capacity), bytes);
        allocate(v.slots, detail::checked_product(n, v.capacity), bytes);
        allocate(v.counts, n, bytes);
        allocate(v.status, n, bytes);
        allocate(v.coupled, n, bytes);
      }
      const auto points = detail::checked_product(count, linked);
      allocate(view.contacts, points, bytes);
      allocate(view.sides, points, bytes);
      allocate(view.pending, count, bytes);
      allocate(view.counts, count, bytes);
      allocate(view.status, count, bytes);
      if (view.robots > 1) {
        auto &ws = view.ws;
        ws.stride = 3 * linked + 1; // Newton keeps its right hand side here
        const auto rows = detail::checked_product(count, ws.stride);
        allocate(ws.matrix, detail::checked_product(rows, ws.stride), bytes);
        allocate(ws.factor, detail::checked_product(rows, ws.stride), bytes);
        allocate(ws.rhs, rows, bytes);
        allocate(ws.scale, rows, bytes);
        allocate(ws.impulses, rows, bytes);
        allocate(ws.reports, count, bytes);
        allocate(committed, count, bytes);
        for (auto *reports : {ws.reports, committed}) {
          check(cudaMemset(reports, 0, count * sizeof(*reports)),
                "Clear linked contact reports");
        }
      }
      allocate(status, 3, bytes);
    } catch (...) {
      release();
      throw;
    }
  }

  // Linked robots need every copy's scratch at once.
  void whole(int t) {
    auto &p = batch(t);
    if (p.nodes || p.matrix_free) {
      throw std::invalid_argument("Scenes use the direct maximal solvers");
    }
    p.contact_group_size = 0;
    p.contact_streams = 1;
  }

  void release() noexcept {
    for (auto &v : view.robot) {
      cudaFree(v.contacts);
      cudaFree(v.slots);
      cudaFree(v.counts);
      cudaFree(v.status);
      cudaFree(v.coupled);
    }
    cudaFree(view.contacts);
    cudaFree(view.sides);
    cudaFree(view.pending);
    cudaFree(view.counts);
    cudaFree(view.status);
    release_contacts(view.ws);
    cudaFree(committed);
    cudaFree(status);
  }

  ~Impl() { release(); }

  void step(double dt, DeviceContactBatch input, ContactSolverOptions options,
            detail::Vector gravity) {
    DeviceScope scope(device);
    const auto stream = batch(0).stream;
    check(cudaMemsetAsync(status, 0, 3 * sizeof(int), stream), "Clear scene status");
    detail::split_contacts(view, input, status, status + 2, stream);
    int result[3]{};
    const auto read = [&] {
      check(cudaMemcpyAsync(result, status, sizeof(result),
                            cudaMemcpyDeviceToHost, stream), "Read scene status");
      check(cudaStreamSynchronize(stream), "Finish scene stage");
    };
    read();
    if (result[0]) {
      throw std::runtime_error("Invalid or too many scene contacts");
    }
    linked = result[2];
    if (linked) {
      // Reduced systems must stay in FP64 until they have been added.
      options.precision = ContactPrecision::FP64;
    }
    std::vector<char> older(view.types);
    for (int t = 0; t < view.types; ++t) {
      auto &p = batch(t);
      const int rows = p.rows + 3 * view.robot[t].capacity;
      if (rows > max_constraint_rows) {
        throw std::length_error("A robot's joint and contact rows exceed "
                                "RAPIDE_GPU_CONSTRAINT_ROWS");
      }
      p.reserve_contacts(rows);
      older[t] = std::exchange(p.contact_ws.older_valid, false);
    }
    // A pass can move servos on or off their effort limits.
    constexpr int passes = 8;
    for (int pass = 0; solve(dt, options, gravity, older, read, result); ++pass) {
      if (pass == passes) {
        throw std::runtime_error("Servo effort limits did not settle");
      }
    }
    for (int t = 0; t < view.types; ++t) {
      auto &p = batch(t);
      std::swap(p.current, p.candidate);
      std::swap(p.committed_contact_reports, p.contact_ws.reports);
      p.contact_ws.older_valid = true;
      if (p.rows) {
        std::swap(p.committed_reports, p.ws.reports);
      }
    }
    history = linked;
    if (linked) {
      std::swap(committed, view.ws.reports);
    }
  }

  // Returns whether servo limits changed, so that the step must repeat.
  template <class Read>
  bool solve(double dt, const ContactSolverOptions &options, detail::Vector gravity,
             const std::vector<char> &older, Read read, const int *result) {
    using Stage = detail::ContactWorkspace::Stage;
    const auto stream = batch(0).stream;
    const auto launch = [&](int t, Stage stage) {
      auto &p = batch(t);
      const auto &v = view.robot[t];
      p.contact_ws.stage = stage;
      p.contact_ws.coupled = linked ? v.coupled : nullptr;
      int unused = 0;
      p.submit_contacts(0, gravity, dt, {v.contacts, v.counts, v.status, v.capacity},
                        options, older[t], unused, false, stage != Stage::Recover);
      p.contact_ws.stage = Stage::Full;
      p.contact_ws.coupled = nullptr;
    };
    for (int t = 0; t < view.types; ++t) {
      launch(t, linked ? Stage::Reduce : Stage::Full);
    }
    if (linked) {
      for (int t = 0; t < view.types; ++t) {
        check(cudaStreamSynchronize(batch(t).stream), "Finish joint elimination");
        view.robot[t].ws = batch(t).contact_ws;
        view.robot[t].joint_rows = batch(t).rows;
      }
      view.dt = dt;
      view.ws.previous = options.warm_start && history ? committed : nullptr;
      detail::gather_scene(view, options, status + 1, stream);
      check(cudaMemsetAsync(view.pending, 1, worlds * sizeof(int), stream),
            "Mark linked worlds");
      check(detail::solve_scene(view, options, stream), "Solve linked contacts");
      view.ws.only = view.pending;
      detail::hinge5::launch_reduced_contacts(
          worlds, {view.contacts, view.counts, view.status, view.capacity},
          options, view.ws, status + 1, stream);
      detail::scatter_scene(view, stream);
      read();
      if (result[1]) {
        std::vector<ContactSolveReport> reports(worlds);
        check(cudaMemcpy(reports.data(), view.ws.reports, worlds * sizeof(ContactSolveReport),
                         cudaMemcpyDeviceToHost), "Read linked reports");
        std::ostringstream message;
        message << "Linked contact solve failed";
        for (const auto &r : reports) {
          if (r.status) {
            message << ": contacts=" << r.contacts << ", iterations=" << r.iterations
                    << ", feasibility=" << r.feasibility_error
                    << ", complementarity=" << r.complementarity_error
                    << ", friction=" << r.friction_error;
            break;
          }
        }
        throw std::runtime_error(message.str());
      }
      for (int t = 0; t < view.types; ++t) {
        launch(t, Stage::Recover);
      }
    }
    check(cudaGetLastError(), "Launch scene step");
    bool again = false;
    for (int t = 0; t < view.types; ++t) {
      auto &p = batch(t);
      detail::StepStatus done{};
      check(cudaMemcpyAsync(&done, p.failure, sizeof(done),
                            cudaMemcpyDeviceToHost, p.stream), "Read robot status");
      check(cudaStreamSynchronize(p.stream), "Finish robots");
      again |= done.saturated != 0;
      if (!done.solve && !done.integration) {
        continue;
      }
      std::vector<ContactSolveReport> reports(p.worlds);
      check(cudaMemcpy(reports.data(), p.contact_ws.reports,
                       p.worlds * sizeof(ContactSolveReport),
                       cudaMemcpyDeviceToHost), "Read robot reports");
      std::ostringstream message;
      message << "Robot solve failed: type=" << t;
      for (std::size_t i = 0; i < p.worlds; ++i) {
        const auto &r = reports[i];
        if (r.status) {
          message << ", copy=" << i / worlds << ", status=" << r.status
                  << ", contacts=" << r.contacts << ", iterations=" << r.iterations
                  << ", feasibility=" << r.feasibility_error
                  << ", complementarity=" << r.complementarity_error
                  << ", friction=" << r.friction_error;
          break;
        }
      }
      throw std::runtime_error(message.str());
    }
    return again;
  }
};

ExactScene::ExactScene(std::vector<SceneRobot> robots, std::size_t worlds,
                       int linked, int device)
    : impl_(std::make_unique<Impl>(std::move(robots), worlds, linked, device)) {}

ExactScene::~ExactScene() = default;

void ExactScene::set_drives(int type, std::span<const JointDrive> drives) {
  impl_->batches.at(type)->set_joint_drives(drives);
  impl_->whole(type);
}

detail::ExactPart ExactScene::part(int type) const {
  auto &p = impl_->batch(type);
  return {p.current, p.forces, p.drive_targets, p.committed_contact_reports, p.rows};
}

void ExactScene::forget() { impl_->history = false; }

void ExactScene::step(double dt, DeviceContactBatch contacts,
                      ContactSolverOptions options, detail::Vector gravity) {
  impl_->step(dt, contacts, options, gravity);
}

std::size_t ExactScene::workspace_bytes() const {
  auto total = impl_->bytes;
  for (const auto &b : impl_->batches) {
    total += b->workspace_bytes();
  }
  return total;
}
} // namespace rapide::gpu
