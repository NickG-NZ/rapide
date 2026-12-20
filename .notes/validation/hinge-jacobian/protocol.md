# One Jacobian for grouped hinge solves, 20 December 2026

[Performance notes](../../performance.md) · [Summary](summary.csv) ·
[Matched old and new binaries](speedup.csv) · [Fusion trials](experiments.csv) ·
[Default pairs](default.csv) · [Fastest passing pairs](best.csv) ·
[Tight pairs](tight.csv) · [Recompute the tables](analyze.py)

## Implementation

The previous solver `8dc3720` wrote a component-major FP64 Jacobian
for integration. The matrix kernel wrote a second, world-major copy
for physical checks and retries. Finally integration computed the
same velocity change the last physical check had just evaluated.

In `b6dd3e3` the row kernel still loads adjacent worlds together. It
writes the exact angular coefficients directly in world, side, row
order. The FP32 matrix kernel and FP64 physical check consume the same
storage. The two kernels can use different block sizes and register
budgets. Full-batch contact steps use the original layout in the same
allocation. A contact step and a joint-only step never use these two
views simultaneously.

The final FP64 residual check already computes the angular and linear
velocity changes for every body from the corrected impulses. Save those
changes in the space the matrix occupied. Each eligible world has more
than 256 doubles there. At most 32 bodies need six doubles apiece. Each
world owns its own slice. On rejection the FP64 retry reconstructs the
matrix from the exact Jacobian, solves, checks every row and replaces
the velocity changes. If the retry fails, the batch rolls back. The
caller still receives the constraint impulses through the joint report.

This removes an allocation of 48 bytes per row per concurrently active
world. The [group policy](../world-groups/protocol.md) gives G1 with 115
rows the following savings, excluding allocator overhead.

| Device | 4,096 worlds | 16,384 worlds | 32,768 worlds |
| --- | ---: | ---: | ---: |
| RTX PRO 6000 | 21.56 MiB | 86.25 MiB | 86.25 MiB |
| L4 | 10.78 MiB | 10.78 MiB | 10.78 MiB |

Only the [existing mixed hinge path](../hinge-refinement/protocol.md)
changes. It requires at least 4,096 worlds, SM89 or SM120, revolute joints,
branch elimination, at most 32 bodies including the world, and over 256
packed entries. The four eligible models are ANYmal C, G1 arms, H1 and G1.
FR3, the bimanual payload and the inline-four are controls. Auto and the
coupled contact solve retain FP64. All paths keep maximal coordinates.

## Fusion experiments

[Probe](probe/) and [tuning](tuning/) are separate allocations. For
reproduction, start from a disposable checkout of `8dc3720`. Save its
Release `gpu_robot_benchmark` as the first control. Apply
[trial.patch](trial.patch) with `git apply --unidiff-zero`, then build
Release with native SM89 and SM120. To reproduce the tuning build apply
[second.patch](second.patch) on top of the trial patch and rebuild.
For example, use `FUSE=15 gpu_robot_benchmark poses.csv 32768 mixed` with
the first patched binary. All numeric switches exist only in these
experimental builds. The patches reproduce the exact files used.

Both experiments time the four eligible models at 4,096 and 32,768.
File prefixes give execution order, then the value of `FUSE`. Compare
with the arithmetic mean of the first and last controls per model.
All tests time three trials of 50 synchronized 1 ms steps after warmup.
The experimental benchmark checks final state against the CPU and
validates final rank and physical residual. To accelerate the search
it omits the separate replay used to count retries. Ignore the zero
retry column on experimental builds. The confirmation run restores it.

### Probe

The control is the previous executable, labeled `base`. Modes 1–7 use
one exact Jacobian and recompute body response during integration.
Adding 10 reuses the FP64 response from the last check. At 32,768 only
the reuse modes ran. Mode 11 is the basis of the production change.

| Modes | How rows reach the scaled matrix | Worlds per block | Threads |
| --- | --- | ---: | ---: |
| 1, 11 | Separate kernels, adjacent threads load adjacent worlds | 2 in matrix kernel | 512 in matrix kernel |
| 2, 12 | Fused | 1 | 128 |
| 3, 13 | Fused | 2 | 256 |
| 4, 14 | Fused | 4 | 256 |
| 5, 15 | Fused | 4 | 128 |
| 6, 16 | Fused | 2 | 128 |
| 7, 17 | Separate kernels, adjacent threads load adjacent joints | 2 in matrix kernel | 512 in matrix kernel |

At 4,096 the layout change alone gained 1.5% on RTX and 1.4% on L4.
Reusing the response raised those gains to 5.8% and 6.8%. At 32,768
mode 11 gained 11.3% and 6.0%, while the strongest fused variant on
the four-model mean, mode 15, gained 0.9% and 3.6%.

### Tuning

The control is now mode 11 in the same executable. Mode 17 here groups
adjacent loads in fours before advancing to the next joint. Modes 20–29
fuse row and matrix assembly. A joint thread either writes the FP32
angular coefficients to shared memory for other threads to compute
inertia responses in a second phase, or computes all five responses
directly while producing the rows. In both cases the warp later
checks the original FP64 Jacobian.

| Mode | Worlds per block | Threads | Register cap | Inertia response | Matrix writes |
| --- | ---: | ---: | ---: | --- | --- |
| 20 | 4 | 128 | 128 | Second phase | Interleaved |
| 21 | 4 | 128 | 96 | Second phase | Interleaved |
| 22 | 4 | 128 | 128 | Second phase | Contiguous by world |
| 23 | 4 | 128 | 128 | Direct | Interleaved |
| 24 | 4 | 128 | 128 | Direct | Contiguous by world |
| 25 | 2 | 64 | 128 | Direct | Interleaved |
| 26 | 1 | 32 | 144 | Direct | Contiguous by world |
| 27 | 4 | 128 | 168 | Direct | Interleaved |
| 28 | 2 | 64 | 128 | Second phase | Interleaved |
| 29 | 1 | 32 | 128 | Second phase | Contiguous by world |

Mode 21 ran only at 4,096. At 32,768, mode 20 was the fastest fused
variant in this sweep on both GPUs. It was 5.6% slower than mode 11 on
RTX and 1.2% slower on L4. On the same RTX run, summed prediction and
assembly time decreased by 5.5%, but the overlapping solve intervals
increased by 19.2%. Only full-step wall time determines the winner.

The original four-world fused kernel used 160 registers per thread
on [SM120](probe/rtx-pro-6000/sm_120.txt). Separate production matrix
assembly uses [40 registers](confirm/rtx-pro-6000/sm_120.txt). These
resource counts suggest competition with other streams. They do not
establish the exact cause of the change in solve intervals. The tiled
mode 17 was within 0.1% on RTX at 32,768. Its 1.6% gain on L4 was smaller
than the 3.4% difference between that run's two controls. We retained
the simpler adjacent-world load mapping.

## Confirmation against Steel

Use the [previous homogeneous protocol](../hinge-refinement/protocol.md)
with the unmodified [robot benchmark](../../../examples/gpu_robot_benchmark.cpp).
Build and save the `8dc3720` executable, then rebuild with `b6dd3e3` in
the same CUDA 12.8.1 Release image. On each of the [RTX PRO 6000
Blackwell Server Edition](confirm/rtx-pro-6000/device.txt) and
[L4](confirm/l4/device.txt) allocations, run 32,768, 4,096 and 16,384
worlds in that order.

For each size run default FP64, tuned FP64, mixed, previous mixed and
Steel on the same device. Steel 0.4.0 uses the [pinned Newton revision](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0 and NumPy
2.5.5. Each batch repeats eight starts or loads of the same model. We
exclude contacts, rendering, controllers, setup, transfers of initial
and final states, and diagnostic replays. Warm up ten steps per Rapide
preset and per Steel trial, then reset. Divide batch size times 50 by
the median of three 50-step elapsed times in seconds. Both engines
synchronize after each 1 ms step.

Compare the final poses of every moving link over the eight starts.
The standard limits are 0.1 mm anchor distance, 0.5 mm inter-engine
position difference and 5 mrad angle difference. The tight comparison
uses 0.05 mm for both distances and 0.5 mrad for angles. For each
criterion select the fastest passing Steel preset and then the fastest
compatible Rapide preset. Each engine retains its convergence settings.
Report the geometric mean of model throughput ratios with equal weight.
Performance gains over the old solver always compare the same mixed
preset. The seven-model Steel comparison also includes the three models
ineligible for the new layout.

Run `python .notes/validation/hinge-jacobian/analyze.py` with NumPy to
regenerate the summary and comparison tables. The two stages of the
experimental search have different controls. A ratio of 1.10 means
10% faster than the indicated control.

## Correctness and longer runs

[Local tests](ctest.txt) passed 23/23. The [L4](confirm/l4/test_cuda.txt),
[RTX](confirm/rtx-pro-6000/test_cuda.txt) and [H100](confirm/h100/test_cuda.txt)
each passed all 50 CUDA tests plus 16 packing and three model tests.
The H100 has no grouped mixed path and ran only the tests. The grouped
retry test now varies angular loads in successful and rejected worlds.
The contact transition test also runs an eight-hinge chain. It alternates
a grouped step, a full-batch contact step and a second grouped step on
the same buffer. [Compute Sanitizer](checks/l4/) found no errors in
memcheck, initcheck, synccheck or racecheck and no race warnings on
the three focused tests.

The primary mixed benchmark checks the final state of every world against
the FP64 CPU solver. A separate replay checks physical residual and rank
for each world at each step. The additional [trajectory check](trajectory.cpp)
runs 4,099 worlds including a short final group. It compares every step
of a 250-step run on the four eligible models with eight FP64 CPU
references. This covers 8,198,000 world-steps across [RTX](checks/rtx-pro-6000/trajectory.csv)
and [L4](checks/l4/trajectory.csv). The 50-step entries in each CSV are
checkpoints within the 250 steps. State error is the maximum over
position norm, angular distance, linear velocity norm and angular
velocity norm in their respective SI units. Impulse error is the largest
absolute difference in any row. Both are below 1e-8. This verifies
agreement with the CPU. Absolute drift requires a separate test.

For longer timings, apply [endurance.patch](endurance.patch) to the
benchmark in both builds. Repeat the same timing with 250 steps per
trial on the four eligible models. The patch removes the separate retry
replay and its counter. The final CPU, rank, residual and closure checks
remain in place. The [initial run](endurance/) stopped on a closure
failure. The [repeat](long/) uses the same binaries and records the
failure for every trial set. Record the previous, new, new and previous
executables in that order, at 32,768 and then 4,096 worlds on each GPU.
Average each build's two median rates per model before forming the ratio.
Only ANYmal C, H1 and G1 pass the longer closure check. The long comparison
in [experiments.csv](experiments.csv) excludes G1 arms and contains no
Steel timings.

### Why G1 arms fails at 250 ms

With 1 ms steps and a Baumgarte factor of 0.2, [both builds](arms.csv)
have the same maximum anchor separation of 0.1964 mm at 250 ms. The
benchmark checks individual scalar rows against 1e-4 in metres and
radians. Anchor separation in the CSV uses the Euclidean norm. The
[CPU sweep](closure.csv) reproduces the problem. Its largest translation
component reaches 0.1714 mm and the angular error reaches 1.0904 mrad.
The first scalar limit crossing is angular at 138 ms.

The same solver can produce a very small velocity residual and still
accumulate pose error during integration. A [CPU timestep sweep](closure.cpp)
at the same 0.2 stabilization factor gave the following maximum scalar
errors at 250 ms.

| Step | Position | Angle | First limit crossing |
| --- | ---: | ---: | ---: |
| 1 ms | 0.1714 mm | 1.0904 mrad | 138 ms |
| 0.5 ms | 0.0434 mm | 0.2784 mrad | 194.5 ms |
| 0.25 ms | 0.0108 mm | 0.0700 mrad | None through 250 ms |

The shorter steps are diagnostic only. All throughput comparisons use
the same 1 ms timestep and the original acceptance checks. To reproduce
the extra checks, build `trajectory.cpp` as an executable linked to
`rapide_cuda` in a CUDA Release checkout. Compile `closure.cpp` with the
project's CPU C++20 and Eigen include paths. Both programs write CSV to
standard output.
