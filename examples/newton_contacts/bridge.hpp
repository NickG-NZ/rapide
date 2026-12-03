#pragma once
#include <cuda_runtime_api.h>

namespace rapide::gpu::experimental {
// A narrow-phase interoperability prototype, not a dynamics/contact solver.
// All pointers refer to caller-owned device memory on the current CUDA device.
// Each pair belongs to one world; caller retains world/body IDs by pair index.
// kinds: 0 plane-sphere, 1 sphere-sphere, 2 plane-box. Other values are
// invalid. geometry: 16 doubles per pair: position A[3], position B[3], size
// A[3], size B[3], quaternion B[4] (xyzw). Plane size is its unit world normal;
// sphere size.x is radius; box size is half-extents. Quaternions must be unit.
// Inputs must be finite, dimensions positive, and representable in float32:
// Newton computes geometry in float32; double output does not restore
// precision. counts: one int per pair. contacts: four slots per pair, seven
// doubles per slot (gap, midpoint xyz, normal xyz). Normal points A to B; gap <
// 0 penetrates. Only counts[pair] slots are active. All inactive slots are
// cleared each call. No allocation, host transfer, synchronization, or Python
// runtime at launch. Launch and asynchronous execution errors are reported
// through CUDA APIs.
void newton_contacts(int pairs, const int *kinds, const double *geometry,
                     double margin, int *counts, double *contacts,
                     cudaStream_t stream = nullptr);
} // namespace rapide::gpu::experimental
