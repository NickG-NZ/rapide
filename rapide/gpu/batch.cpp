#include "rapide/gpu/batch.hpp"
#include "rapide/gpu/articulated_kernels.hpp"
#include "rapide/gpu/articulated_plan.hpp"
#include "rapide/gpu/contact_kernels.hpp"
#include "rapide/gpu/kernels.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/maximal/hinge_tree.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cusolverDn.h>
#include <sstream>
#include <string>
#include <utility>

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

template <typename T> void allocate(T *&out, std::size_t count) {
  check(cudaMalloc(reinterpret_cast<void **>(&out),
                   detail::checked_product(count, sizeof(T))),
        "cudaMalloc");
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
  double *current = nullptr, *candidate = nullptr, *forces = nullptr;
  detail::StepStatus *failure = nullptr;
  int rows = 0, solver_work_size = 0;
  JointSolverOptions options;
  detail::JointRow *joints = nullptr;
  detail::JointWorkspace ws;
  detail::HingeTree tree;
  double *pgs_matrix = nullptr;
  float *pgs_matrix32 = nullptr;
  int dofs = 0;
  std::vector<int> chain_levels;
  detail::articulated::Node *nodes = nullptr;
  detail::articulated::BodyWork *body_work = nullptr;
  detail::articulated::BodyWorkT<float> *body_work32 = nullptr;
  detail::articulated::HingeDrive *drives = nullptr;
  double *targets = nullptr;
  std::size_t drive_count = 0;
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
  std::vector<std::array<cudaEvent_t, detail::max_contact_events>> group_events;
  StepTimings timings;
  detail::ContactWorkspace contact_ws;
  ContactSolveReport *committed_contact_reports = nullptr;

  Impl(Model input, std::size_t world_count, int device_id,
       JointSolverOptions config)
      : model(std::move(input)), worlds(world_count),
        count(detail::batch_entries(model, world_count)), device(device_id),
        options(config) {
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
         options.solver != JointSolver::Auto) ||
        options.pcg_max_iterations < 1 || options.pcg_max_iterations > 10000) {
      throw std::invalid_argument(
          "Invalid CUDA joint solver selection or PCG limit");
    }
    const bool articulated = options.solver == JointSolver::Articulated ||
                             options.solver == JointSolver::ArticulatedFP32;
    std::vector<detail::articulated::Node> forest;
    std::vector<detail::JointRow> packed_joints;
    if (articulated) {
      if (options.hinge_integration != HingeIntegration::Standard ||
          worlds > INT_MAX || model.bodies.size() > INT_MAX) {
        throw std::invalid_argument("CUDA ABA requires Standard integration "
                                    "and 32-bit world and body counts");
      }
      forest = detail::articulated::plan(model);
      chain_levels = detail::articulated::chain_levels(forest);
      dofs = forest.back().dof + forest.back().width();
    } else {
      packed_joints = detail::pack_joints(model);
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
    if (rows > warp_joint_rows && !sparse) {
      throw std::invalid_argument(
          "Use Auto, SparseDirect or MixedDirect above 32 joint rows");
    }
    if (sparse && worlds > INT_MAX) {
      throw std::length_error("CUDA sparse batch exceeds grid index range");
    }
    if (!sparse && rows && detail::checked_product(worlds, rows * rows) > INT_MAX) {
      throw std::length_error("CUDA joint batch exceeds cuSOLVER index range");
    }
    const auto packed_model = detail::pack_model(model);
    // At least three rows per joint. The plan is shared by all worlds.
    if (!articulated) {
      for (const auto &joint : model.joints) {
        ws.revolute_only &= joint.type == JointType::Revolute;
        const int end = ws.offsets[ws.joint_count] +
                        maximal::JointConstraints(joint.type).rows();
        ws.offsets[++ws.joint_count] = end;
      }
    }
    validate_hinge_integration(options.hinge_integration);
    if (options.hinge_integration != HingeIntegration::Standard) {
      const auto edges = maximal::grounded_hinges(model);
      if (edges.empty()) {
        options.hinge_integration = HingeIntegration::Standard;
      } else if (options.hinge_integration == HingeIntegration::Projected) {
        tree.count = static_cast<int>(edges.size());
      }
      for (const auto &e : edges) {
        tree.parent[e.joint] =
            e.parent_edge < 0 ? -1 : edges[e.parent_edge].joint;
        tree.reversed[e.joint] = e.reversed;
      }
    }
    // The 20-row specialization groups consecutive rows into four blocks
    // of five. Verify the sparsity of the actual model, including any hub
    // or moving base that might couple non-neighboring blocks.
    ws.block_tridiagonal = rows == detail::HingeBand::rows;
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
          if (i / 5 > j / 5 + 1) {
            ws.block_tridiagonal = false;
          }
        }
      }
    }
    detail::SparsePlan plan;
    std::vector<detail::RowCoupling> couplings;
    if (sparse && rows) {
      plan = detail::plan_sparse(rows, pairs);
      detail::plan_forward_paths(rows, plan);
      detail::plan_branch_panels(rows, plan);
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
        for (int r = 0; r < rows; r += ws.revolute_only ? 5 : 1) {
          const auto &row = packed_joints[r];
          if (row.a == int(body) || row.b == int(body)) {
            plan.endpoints.push_back(2 * r + (row.b == int(body)));
          }
        }
        plan.body_offsets.push_back(static_cast<int>(plan.endpoints.size()));
      }
    }
    ws.pair_count = static_cast<int>(pairs.size());
    const bool direct = options.solver == JointSolver::Direct ||
                        options.solver == JointSolver::MixedDirect;
    // A full band makes the order in pairs exactly HingeBand::index.
    ws.compact_hinges = direct && ws.revolute_only && ws.block_tridiagonal &&
                        ws.pair_count == detail::HingeBand::entries;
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
      allocate(properties, model.bodies.size());
      allocate(current, count * detail::state_fields);
      allocate(candidate, count * detail::state_fields);
      allocate(forces, count * detail::force_fields);
      queues[0] = stream;
      if (sparse && rows > warp_joint_rows) {
        setup_groups(mixed_sparse);
      }
      allocate(failure, std::max(stream_count, contact_streams));
      if (articulated) {
        allocate(nodes, forest.size());
        if (options.solver == JointSolver::ArticulatedFP32) {
          allocate(body_work32, count);
        } else {
          allocate(body_work, count);
        }
        allocate(scratch.reports, worlds);
        allocate(committed.reports, worlds);
        check(cudaMemcpyAsync(nodes, forest.data(),
                              forest.size() * sizeof(*nodes),
                              cudaMemcpyHostToDevice, stream),
              "Upload ABA forest");
        check(cudaMemsetAsync(committed.reports, 0,
                              worlds * sizeof(*committed.reports), stream),
              "Zero ABA reports");
      }
      if (rows) {
        const auto entries = detail::checked_product(worlds, rows);
        allocate(joints, rows);
        allocate(ws.pairs, pairs.size());
        check(cudaMemcpyAsync(ws.pairs, pairs.data(), pairs.size() * sizeof(int),
                              cudaMemcpyHostToDevice, stream),
              "Upload joint sparsity");
        if (sparse) {
          const auto upload = [&](auto *&device_data, const auto &host) {
            if (host.empty()) {
              return;
            }
            allocate(device_data, host.size());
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
            allocate(ws.rejected, worlds);
          }
          if ((!mixed_sparse || options.direct_fallback) &&
              ws.pair_count + 2 * rows > 48 * 1024 / int(sizeof(double))) {
            allocate(ws.sparse.scratch,
                     detail::checked_product(worlds, ws.pair_count + rows));
          }
        } else if (options.solver != JointSolver::Eigen && !ws.compact_hinges) {
          allocate(ws.physical, detail::checked_product(entries, rows));
          check(cudaMemsetAsync(ws.physical, 0, entries * rows * sizeof(double),
                                stream),
                "Initialize physical joint matrix");
        }
        if (ws.compact_hinges || sparse) {
          ws.jacobian.worlds = worlds;
          const int components = ws.revolute_only ? 6 : 9;
          allocate(ws.jacobian.data, detail::checked_product(entries, components));
        } else {
          allocate(ws.rows, entries);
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
                                worlds, sparse ? ws.pair_count : stride));
        ws.clear_prefix = sparse ? 0 : worlds;
        allocate(ws.rhs, entries);
        allocate(ws.scale, entries);
        allocate(ws.impulses, entries);
        allocate(ws.reports, worlds);
        allocate(committed_reports, worlds);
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
        if (can_use_eigen) {
          allocate(ws.eigenvalues, entries);
          allocate(ws.info, worlds);
          if (options.solver != JointSolver::Eigen) {
            allocate(ws.rejected, worlds);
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
    allocate(solver_work, solver_work_size);
  }

  // Tune sparse joint and contact steps independently on measured devices.
  // One stream per group is useful until the solve fills the device.
  void setup_groups(bool mixed_sparse) {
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
      // Keep the same 4,096 scratch slots but overlap more independent
      // groups for the reduced contact kernels.
      contact_group_size = worlds >= 8192 ? 512 : 1024;
      contact_streams = worlds >= 8192 ? 8 : 4;
      prefer_deferred = true;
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
    check(detail::launch_joint_system(
              properties, joints, rows, current + start, forces + start,
              candidate + start, count, worlds, gravity, dt, options, local,
              queue, options.profile ? group_events[group][1] : nullptr),
          "Assemble group");
    record(2);
    check(cudaGetLastError(), "Assemble group");
    detail::launch_joint_warp(rows, size, options, local, status, queue);
    check(cudaGetLastError(), "Solve group");
    record(3);
    detail::launch_joint_apply(properties, joints, rows, candidate + start,
                               count, worlds, dt, local, status, queue);
    if (tree.count) {
      detail::launch_hinge_projection(joints, tree, candidate + start, count,
                                      worlds, size, status, queue);
    }
    check(cudaGetLastError(), "Integrate group");
    record(4);
  }

  void submit_contacts(std::size_t start, detail::Vector gravity, double dt,
                       DeviceContactBatch input, ContactSolverOptions config,
                       int &event_count) {
    const auto group = contact_group_size ? start / contact_group_size : 0;
    const auto slot = group % contact_streams;
    const auto queue = queues[slot];
    auto contacts = contact_ws;
    auto joint = ws;
    auto *markers = events;
    if (contact_group_size) {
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
    if (group < contact_streams) {
      check(cudaMemsetAsync(status, 0, sizeof(*status), queue),
            "Clear contact status");
    }
    check(detail::launch_contact_step(
              properties, static_cast<int>(model.bodies.size()), joints, rows,
              current + start, forces + start, candidate + start, worlds,
              gravity, dt, input, config, contacts, joint, &status->solve,
              queue, options.profile ? markers : nullptr, event_count),
          "Record contact step events");
    check(cudaGetLastError(), "Launch GPU contact ADMM");
  }

  template <class Submit>
  bool run_groups(std::size_t size, int streams, Submit submit) {
    std::array<detail::StepStatus, max_streams> results;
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
    std::swap(current, candidate);
    if (rows) {
      std::swap(committed_reports, ws.reports);
    }
    time += dt;
  }

  void mark(int index) {
    if (events[index]) {
      check(cudaEventRecord(events[index], stream), "Record profiling event");
    }
  }

  void advance_articulated(double dt, detail::Vector gravity,
                           DeviceContactBatch input,
                           ContactSolverOptions config) {
    if (config.friction_model != ContactFrictionModel::Coulomb) {
      throw std::invalid_argument("CUDA ABA/PGS requires Coulomb friction");
    }
    if (!pgs_matrix && !pgs_matrix32 && input.capacity >= 2 && input.capacity <= 4 &&
        dofs <= 32 && model.bodies.size() <= 32) {
      const auto entries = detail::checked_product(worlds, detail::articulated::tile_size);
      if (body_work32) allocate(pgs_matrix32, entries);
      else allocate(pgs_matrix, entries);
    }
    if (scratch.capacity < input.capacity) {
      detail::Vector *next = nullptr;
      allocate(next, detail::checked_product(worlds, input.capacity));
      cudaFree(scratch.impulses);
      scratch.impulses = next;
      scratch.capacity = input.capacity;
    }
    check(cudaMemsetAsync(failure, 0, sizeof(*failure), stream),
          "Clear ABA status");
    mark(0);
    const auto run = [&](auto *work, auto *tile) {
      detail::articulated::launch(
          {nodes, properties, int(model.bodies.size()), worlds, 0, current,
           forces, candidate, work, dt, gravity, drives},
          input, config, scratch, committed, dofs, chain_levels.data(),
          int(chain_levels.size()) - 1, tile, &failure->solve, stream);
    };
    if (body_work32) run(body_work32, pgs_matrix32);
    else run(body_work, pgs_matrix);
    check(cudaGetLastError(), "Launch ABA/PGS");
    mark(1);
    int failed = 0;
    check(cudaMemcpyAsync(&failed, &failure->solve, sizeof(int),
                          cudaMemcpyDeviceToHost, stream),
          "Read ABA status");
    check(cudaStreamSynchronize(stream), "Finish ABA step");
    if (failed) {
      ArticulatedSolveReport report;
      check(cudaMemcpy(&report, scratch.reports + (failed - 1), sizeof(report),
                       cudaMemcpyDeviceToHost),
            "Read failed ABA world");
      std::ostringstream message;
      message << "CUDA ABA/PGS step was not committed: world=" << failed - 1
              << ", contacts=" << report.contacts
              << ", iterations=" << report.iterations
              << ", redistribution=" << report.redistribution_iterations
              << ", feasibility=" << report.feasibility_error
              << ", complementarity=" << report.complementarity_error
              << ", friction=" << report.friction_error;
      throw std::runtime_error(message.str());
    }
    StepTimings result;
    if (options.profile) {
      check(
          cudaEventElapsedTime(&result.decomposition_ms, events[0], events[1]),
          "Read ABA timing");
    }
    std::swap(scratch, committed);
    commit(dt, result);
  }

  void reserve_contacts(int stride) {
    if (contact_ws.stride >= stride) {
      return;
    }
    detail::ContactWorkspace next;
    next.stride = stride;
    next.prefer_deferred = prefer_deferred;
    try {
      const auto slots =
          contact_group_size ? contact_group_size * contact_streams : worlds;
      const auto entries = detail::checked_product(slots, stride);
      const auto matrix_entries = detail::checked_product(entries, stride);
      if (ws.sparse.wave_count && rows > warp_joint_rows) {
        allocate(next.body_mask, slots);
      }
      allocate(next.ids, entries);
      allocate(next.rows, entries);
      allocate(next.matrix, matrix_entries);
      if (ws.sparse.wave_count) {
        // Missing joint pairs are permanent zeros. The contact kernel
        // supplies any additional zeros needed for full-system ADMM.
        check(cudaMemsetAsync(next.matrix, 0, matrix_entries * sizeof(double),
                              stream), "Clear contact matrix structural zeros");
      }
      allocate(next.factor, matrix_entries);
      allocate(next.rhs, entries);
      allocate(next.scale, entries);
      allocate(next.impulses, entries);
      allocate(next.reports, worlds);
      // Both buffers can be downloaded after a swap. Kernels write the
      // fields individually, so initialize padding as well at allocation.
      check(cudaMemsetAsync(next.reports, 0, worlds * sizeof(ContactSolveReport),
                            stream), "Initialize scratch contact reports");
      if (!committed_contact_reports) {
        allocate(committed_contact_reports, worlds);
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
  }

  ~Impl() { release(); }

  void release() noexcept {
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (stream) {
      cudaStreamSynchronize(stream);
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
    cudaFree(drives);
    cudaFree(targets);
    cudaFree(body_work32);
    cudaFree(pgs_matrix32);
    cudaFree(body_work);
    cudaFree(pgs_matrix);
    cudaFree(scratch.reports);
    cudaFree(scratch.impulses);
    cudaFree(committed.reports);
    cudaFree(committed.impulses);
    cudaFree(solver_work);
    release_contacts(contact_ws);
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
    cudaFree(failure);
    cudaFree(forces);
    cudaFree(candidate);
    cudaFree(current);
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

double BatchSimulator::time() const { return impl_->time; }

StepTimings BatchSimulator::timings() const { return impl_->timings; }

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
  }
  if (p.nodes) {
    check(cudaMemsetAsync(p.committed.reports, 0,
                          p.worlds * sizeof(*p.committed.reports), p.stream),
          "Reset ABA reports");
  }
  if (p.committed_contact_reports) {
    check(cudaMemsetAsync(p.committed_contact_reports, 0,
                          p.worlds * sizeof(ContactSolveReport), p.stream),
          "Reset contact reports");
  }
  check(cudaStreamSynchronize(p.stream), "Finish state upload");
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
  detail::launch_copy_pair_poses(p.current, p.count, p.worlds, a, b,
                                 destination, p.stream);
  check(cudaGetLastError(), "Export GPU body poses");
  check(cudaStreamSynchronize(p.stream), "Finish GPU pose export");
}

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
      options.penalty > 1e8 || !std::isfinite(options.position_slop) ||
      options.position_slop < 0 || options.max_iterations < 1 ||
      options.max_iterations > 1000000 ||
      (options.friction_model != ContactFrictionModel::Coulomb &&
       options.friction_model != ContactFrictionModel::ConvexCone)) {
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
  // The collision buffer's pitch can be larger than the active manifold.
  // Clamp before multiplication. Assembly checks actual row counts on device.
  const int slots = std::min(contacts.capacity, max_contact_solver_rows);
  p.reserve_contacts(
      std::clamp(p.rows + 3 * slots, 1, max_contact_solver_rows));
  const auto size = p.contact_group_size ? p.contact_group_size : p.worlds;
  // All groups launch the same stages, even when only a subset of
  // their worlds need the FP64 pass.
  int event_count = 0;
  const bool success = p.run_groups(size, p.contact_streams, [&](std::size_t start) {
    p.submit_contacts(start, detail::pack_vector(gravity), dt, contacts, options,
                      event_count);
  });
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
                << ", friction=" << r.friction_error;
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
  if (p.rows) {
    std::swap(p.committed_reports, p.ws.reports);
  }
  p.time += dt;
  p.timings = timings;
}

void BatchSimulator::set_joint_drives(std::span<const JointDrive> drives) {
  auto &p = *impl_;
  if (!p.nodes) {
    throw std::logic_error("This build requires Articulated for joint drives");
  }
  const auto forest = detail::articulated::plan(p.model);
  std::vector<detail::articulated::HingeDrive> table(forest.size());
  std::vector<double> values(detail::checked_product(drives.size(), p.worlds));
  std::vector<int> children;
  for (const auto &d : drives) {
    validate_drive(p.model, d);
    const auto &j = p.model.joints[d.joint];
    if (j.type != JointType::Revolute || d.target_velocity != 0 ||
        std::isfinite(d.effort_limit)) {
      throw std::invalid_argument(
          "ABA needs unbounded hinge drives with zero target velocity");
    }
    const int child = forest[j.a].parent == j.b ? j.a : j.b;
    if (std::find(children.begin(), children.end(), child) != children.end()) {
      throw std::invalid_argument("Duplicate ABA hinge drive");
    }
    std::fill_n(values.begin() + children.size() * p.worlds, p.worlds, d.target);
    children.push_back(child);
    table[child] = {nullptr, d.stiffness, d.damping, d.armature};
  }
  DeviceScope scope(p.device);
  detail::articulated::HingeDrive *next = nullptr;
  double *targets = nullptr;
  try {
    if (!drives.empty()) {
      allocate(targets, values.size());
      allocate(next, table.size());
      for (std::size_t i = 0; i < children.size(); ++i) {
        table[children[i]].targets = targets + i * p.worlds;
      }
      check(cudaMemcpyAsync(targets, values.data(), values.size() * sizeof(double),
                            cudaMemcpyHostToDevice, p.stream), "Upload ABA targets");
      check(cudaMemcpyAsync(next, table.data(), table.size() * sizeof(*next),
                            cudaMemcpyHostToDevice, p.stream), "Upload ABA drives");
      check(cudaStreamSynchronize(p.stream), "Finish ABA drive upload");
    }
  } catch (...) {
    cudaFree(targets);
    cudaFree(next);
    throw;
  }
  cudaFree(p.targets);
  cudaFree(p.drives);
  p.targets = targets;
  p.drives = next;
  p.drive_count = drives.size();
}

void BatchSimulator::set_joint_targets(std::span<const double> targets) {
  auto &p = *impl_;
  if (!p.drive_count || targets.size() != p.drive_count * p.worlds) {
    throw std::invalid_argument("Expected one target per world and drive");
  }
  std::vector<double> packed(targets.size());
  for (std::size_t w = 0; w < p.worlds; ++w) {
    for (std::size_t j = 0; j < p.drive_count; ++j) {
      const double q = targets[w * p.drive_count + j];
      if (!std::isfinite(q)) {
        throw std::invalid_argument("Nonfinite drive target");
      }
      packed[j * p.worlds + w] = q;
    }
  }
  DeviceScope scope(p.device);
  check(cudaMemcpyAsync(p.targets, packed.data(), packed.size() * sizeof(double),
                        cudaMemcpyHostToDevice, p.stream), "Upload ABA targets");
  check(cudaStreamSynchronize(p.stream), "Finish ABA target upload");
}

void BatchSimulator::observe_device(std::span<float> bodies,
                                    std::span<float> joints,
                                    cudaStream_t stream) const {
  const auto &p = *impl_;
  if (!p.nodes) {
    throw std::logic_error("Device observations require Articulated");
  }
  if ((!bodies.empty() && bodies.size() != 13 * p.count) ||
      (!joints.empty() && joints.size() != 2 * p.worlds * p.model.joints.size())) {
    throw std::invalid_argument("Unexpected device observation size");
  }
  if (bodies.empty() && joints.empty()) return;
  DeviceScope scope(p.device);
  if (!bodies.empty()) check_device_pointer(bodies.data(), p.device);
  if (!joints.empty()) check_device_pointer(joints.data(), p.device);
  detail::articulated::observe(
      p.nodes, p.current, p.worlds, int(p.model.bodies.size()),
      int(p.model.joints.size()), bodies.empty() ? nullptr : bodies.data(),
      joints.empty() ? nullptr : joints.data(), stream);
  check(cudaGetLastError(), "Launch device observations");
  check(cudaStreamSynchronize(stream), "Finish device observations");
}

void BatchSimulator::set_joint_targets_device(std::span<const float> targets,
                                              cudaStream_t stream) {
  auto &p = *impl_;
  if (!p.drive_count || targets.size() != p.drive_count * p.worlds) {
    throw std::invalid_argument("Expected one device target per world and drive");
  }
  DeviceScope scope(p.device);
  check_device_pointer(targets.data(), p.device);
  auto *flag = &p.failure->solve;
  check(cudaMemsetAsync(flag, 0, sizeof(int), stream), "Clear target status");
  detail::articulated::targets(targets.data(), p.worlds, targets.size(),
                               p.targets, flag, stream);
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

void BatchSimulator::step(double dt, const Vec3 &gravity) {
  auto &p = *impl_;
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
  check(cudaMemsetAsync(p.failure, 0, sizeof(*p.failure), p.stream),
        "Clear step status");
  if (p.rows) {
    p.mark(0);
    check(detail::launch_joint_system(p.properties, p.joints, p.rows, p.current,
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
      detail::launch_integrate(p.properties, p.current, p.forces, p.candidate,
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
        check(detail::launch_dense_joint_matrix(p.properties, p.joints, p.rows,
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
      detail::launch_joint_solution(p.properties, p.joints, p.rows, active,
                                    p.options, attempt, &p.failure->solve,
                                    p.stream);
      check(cudaGetLastError(), "Reconstruct eigen impulses");
    } else {
      detail::launch_joint_warp(p.rows, p.worlds, p.options, p.ws, p.failure,
                                p.stream);
      check(cudaGetLastError(), "Launch warp joint solver");
      p.mark(3);
    }
    if (p.rows) {
      p.mark(4);
      detail::launch_joint_apply(p.properties, p.joints, p.rows, p.candidate,
                                 p.count, p.worlds, dt, p.ws, p.failure,
                                 p.stream);
      if (p.tree.count) {
        detail::launch_hinge_projection(p.joints, p.tree, p.candidate, p.count,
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
} // namespace rapide::gpu
