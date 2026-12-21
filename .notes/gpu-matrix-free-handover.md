# Handover for a fully matrix-free maximal CUDA solver

**First deliverable** — Run an opt-in FP64 bilateral step on a GPU for a
connected mechanism with more than 1,024 scalar rows. Prove that every row
contributes, the physical residual passes, and storage grows linearly with
bodies and rows. Include a small redundant loop, a CPU reference and a
timed comparison with the existing GPU solver where both run.

This is a proposed experiment. The aim is to handle large contact sets and
arbitrary closed loops while retaining Rapide's throughput across thousands
of worlds. The open question is whether savings on assembly, factorization
and memory outweigh extra iterations, gathers and synchronization.

## Work independently

The code references below use local main at `f4d39a1`. Work in your assigned
worktree. Check `git status --short --branch` and the current limits first.
Keep new operator, workspace and tests in dedicated files where practical.
Coordinate edits to shared dispatch, report types and CMake with concurrent
work. Leave the existing `Auto` selection and small-system kernels intact
for regression tests. Make the new route explicit, e.g. `JointSolver::MatrixFree`.

The ABA/PGS work on `codex/hybrid-aba-pgs` explores articulated trees and
explicit closure constraints. This experiment keeps every joint in maximal
coordinates, including loop edges. No tree extraction or ABA dependency is
needed. Optional background from the other worktree is available with
`git show bac1654:.notes/gpu-solver-hypotheses.md`.

## What has actually been measured

* [GPU PCG](gpu-pcg.md) reads an assembled matrix. See `solve_joint_warp`
  in [kernels.cu](../rapide/gpu/kernels.cu) where `capacity == 0` still
  uses `ws.matrix`. Its small four-bar result leaves this question open.
* The [matrix-free residual trial](validation/matrix-free/protocol.md)
  kept direct factorization. The variant that read a separate Jacobian
  copy for both residual passes lost about 11% throughput on L4 and RTX
  PRO 6000. [Hinge refinement](validation/hinge-refinement/protocol.md)
  shows how to reuse body responses for the physical check.
* In [tight joint-only pairs](validation/hinge-refinement/tight.csv) at
  32,768 worlds, Rapide/Steel throughput was 1.26× on H1, 1.17× on G1
  and 1.61× on the payload on H100. The same ratios on RTX PRO 6000 were
  0.71×, 0.69× and 0.88×. Treat those short runs as controls. Neither
  topology nor a single GPU predicts the winner.

## Remove the limits end to end

Count scalar rows separately from points. The current joint limit is 128.
The coupled solver allows 224 total rows. For a 115-row G1, that leaves
36 frictional points. Even with those software caps removed, a mapping
with one thread per row and 1,024 threads per block would allow only
303 such points. A strided mapping breaks that dependency.

1. Follow [BatchSimulator](../rapide/gpu/batch.hpp) into the constructor
   in [batch.cpp](../rapide/gpu/batch.cpp). Select the new workspace before
   [pack_joints](../rapide/gpu/packing.hpp) rejects large models and before
   building pair tables, sparse schedules or matrix storage. Share geometry
   validation. Use checked sizes, wide offsets and explicit endpoint IDs.
2. Audit [joint reports](../rapide/gpu/joints.hpp) and
   [contact reports](../rapide/gpu/contacts.hpp). Both embed fixed impulse
   arrays. Provide a complete, variable-length impulse download in model
   order and preserve existing callers. Test the last impulse beyond each
   old limit. Cover reset, `reserve_contacts`, the stride clamp in
   `step_with_contacts`, dispatch and commit. Reject unsupported calls
   explicitly while developing.
3. Precompute a body-to-row incidence list with the endpoint for each
   entry. Rebuild only the contact part as points change. Keep model data
   shared and per-world geometry, work vectors, body responses and reports
   resident on device. Count all allocations including retry buffers.
   Avoid global row-pair tables, a stored Delassus matrix or a dense retry
   on this path. One dense FP64 matrix at 1,024 rows × 4,096 worlds would
   already consume 32 GiB. Also measure the current sparse solver's bytes.

## Build and validate the bilateral solve

Reuse [predict and retract](../rapide/gpu/math.hpp) and the existing
[joint_geometry and assemble_row](../rapide/gpu/joints.hpp). Freeze
geometry for a step. For predicted twist v*, joint position error g,
Baumgarte factor β, step dt and trial impulse p, use the physical equations

```text
c         = β g / dt
b         = −(J v* + c)
apply_W(p) = J [M⁻¹ (Jᵀ p)]
W λ       = b
v_next    = v* + M⁻¹ Jᵀ λ
```

1. Implement a host/device operator. Each dynamic body gathers incident
   impulses via Jᵀ, then applies inverse mass in world axes and inverse
   inertia in body axes. Static bodies contribute zero response. Each row
   projects both endpoint responses through J. Compare random products,
   RHS and reconstructed twists with an independently assembled FP64
   [CPU maximal reference](../rapide/maximal/) before tuning.
2. Start with one 128- or 256-thread block per world. Stride over bodies
   and rows, including all tails. Use block reductions and uniform barriers
   between dependent stages. Keep scratch proportional to block width.
   Avoid host round trips inside iterations. If large worlds underutilize
   the GPU, compare several blocks per world using ordered kernel launches
   for global dependencies.
3. Start with diagonally preconditioned CG. Compare block Jacobi using
   3×3 ball, 5×5 revolute/prismatic and 6×6 fixed blocks. Time setup and
   application separately. Handle singular local blocks safely. Consider
   stronger preconditioners if iteration growth dominates.
4. Redundant rows can make W positive semidefinite. Test consistent and
   inconsistent RHS, zero RHS, near dependencies, curvature breakdown,
   nonfinite values and iteration exhaustion. Keep the rigid equations.
   Report unknown rank as `-1` where appropriate. Recompute every unscaled
   FP64 row of `J v_next + c` before integration and enforce the configured
   physical tolerance (default 1e-8). A recursive CG residual alone cannot
   certify a step. Compare net body impulses and motion when λ is nonunique.
5. Stage results until every world succeeds. Inject failure into one world
   after a successful step. Verify state, time, forces and committed reports
   survive the rejection and the next valid step matches a clean run.

## Then add coupled Coulomb contact

Follow [GPU ADMM](gpu-admm.md), [contact_kernels.cu](../rapide/gpu/contact_kernels.cu)
and [contact_schur.cuh](../rapide/gpu/contact_schur.cuh). Extend J with
active contacts. Use one normal row per point when all are frictionless
and normal plus two tangent rows per point otherwise. Keep joint rows
first. Test changing counts, frames, invalid IDs, overflow and zero contacts.

Use PCG for the shifted quadratic subproblem inside ADMM. Apply the existing
scaled operator as `D apply_W(D p)` plus the appropriate diagonal shifts.
Match the RHS, normal bias, Coulomb correction, projection, penalty updates
and dual rescaling. Try 3×3 contact blocks. Track inner residuals and
iterations separately from outer iterations. Tighten inner accuracy as
needed to meet existing physical consensus, feasibility, dual change,
complementarity and friction checks. Test simultaneous contact and loop
loading. Compare projected sweeps on body twists if nested solves cost too
much.

## Evidence to return

* Follow [the CUDA build instructions](../docs/development.md#optional-cuda-backend).
  Extend [host packing tests](../test/test_gpu_packing.cpp) and the CUDA
  [joint](../test/test_cuda.cpp) and [contact](../test/test_cuda_contacts.cpp)
  suites. Run `uv run --locked ctest --preset conan-release -L cuda --output-on-failure`
  on an NVIDIA host. Record skips explicitly. A host-only pass leaves GPU
  execution unverified.
* Start with the [four-bar](../examples/models/four_bar.hpp) (20 rows,
  rank 17), [payload and inline-four](../examples/models/robots.hpp).
  Cover static endpoints in either order, rotated inertias, high-degree
  bodies and uneven batches. Sweep around 128, 224, 300, 1,024 and 2,048
  rows. Use independent sliders to isolate indexing, then a loaded chain
  of 210 hinges (1,050 rows) to expose conditioning. For contact include
  more than 1,024 active contact rows, e.g. 345 frictional points, and a
  coupled grasp or dense foot patch. Check first and last rows explicitly.
* Benchmark against Rapide direct, sparse and mixed paths where supported.
  Use a tiled assembled control to distinguish launch mapping from matrix
  removal. Compare Steel using the [paired protocol](validation/homogeneous-steel/protocol.md)
  on the same allocation, matching initial states, controls, loads, timestep,
  resets, collision cadence and synchronization. Use L4, H100 and RTX PRO
  6000 at 4,096, 16,384 and 32,768 worlds where memory allows.
* Separate cold solves, identical state/contact replays and end-to-end
  runs including detection. Repeat 50-step checks at 1 ms, then controlled
  2,000-step support, landing and locomotion, extending passing cases to
  10,000 steps. Record falls and evolving contact counts. Longer passive
  rollouts can put the engines in different workloads.
* Commit reproducible commands, revisions, raw results and a short verdict
  under `.notes/`. Report accuracy and failures before ranking throughput.
  Include drift, penetration, slip, energy, trajectory error, retries,
  iterations, peak memory, stage times, world-steps/s and p50/p95/p99 step
  latency. Identify where capacity improved and where matched-accuracy
  performance crossed over. Keep automated solver selection a separate
  decision until measurements justify it.
