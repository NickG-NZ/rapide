#include "rapide/gpu/batch.hpp"
#include "rapide/gpu/kernels.hpp"
#include "rapide/gpu/packing.hpp"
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
  int *failure = nullptr;

  Impl(Model input, std::size_t world_count, int device_id)
      : model(std::move(input)), worlds(world_count),
        count(detail::batch_entries(model, world_count)), device(device_id) {
    const auto packed_model = detail::pack_model(model);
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
      allocate(properties, model.bodies.size());
      allocate(current, count * detail::state_fields);
      allocate(candidate, count * detail::state_fields);
      allocate(forces, count * detail::force_fields);
      allocate(failure, 1);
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

  ~Impl() { release(); }

  void release() noexcept {
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (stream) {
      cudaStreamSynchronize(stream);
    }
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

BatchSimulator::BatchSimulator(Model model, std::size_t worlds, int device)
    : impl_(std::make_unique<Impl>(std::move(model), worlds, device)) {}

BatchSimulator::~BatchSimulator() = default;

const Model &BatchSimulator::model() const { return impl_->model; }

std::size_t BatchSimulator::world_count() const { return impl_->worlds; }

double BatchSimulator::time() const { return impl_->time; }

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
  check(cudaStreamSynchronize(p.stream), "Finish state upload");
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
  check(cudaMemsetAsync(p.failure, 0, sizeof(int), p.stream),
        "Clear failure flag");
  detail::launch_integrate(p.properties, p.current, p.forces, p.candidate,
                           p.count, p.worlds, detail::pack_vector(gravity), dt,
                           p.failure, p.stream);
  check(cudaGetLastError(), "Launch batched integration");
  int failed = 0;
  check(cudaMemcpyAsync(&failed, p.failure, sizeof(int), cudaMemcpyDeviceToHost,
                        p.stream),
        "Read failure flag");
  check(cudaStreamSynchronize(p.stream), "Advance CUDA batch");
  if (failed) {
    throw std::runtime_error(
        "Nonfinite CUDA state; batch step was not committed");
  }
  std::swap(p.current, p.candidate);
  p.time += dt;
}
} // namespace rapide::gpu
