# Mixed-precision hinge assembly, 20 December 2026

[Performance notes](../../performance.md) · [Seven-model summary](summary.csv) ·
[Default pairs](default.csv) · [Fastest passing pairs](best.csv) ·
[Tight pairs](tight.csv) · [Fixed-preset speedups](speedup.csv) ·
[Recompute the tables](analyze.py)

## What runs in each precision

The original mixed solver already factored and substituted in FP32.
It assembled the physical matrix in FP64, loaded it for scaling and
read it twice more to check the solution. The new path separates two
questions. A rounded matrix is sufficient to estimate an impulse.
The original constraints determine whether that impulse is acceptable.

1. Predict motion and build the joint geometry, Jacobian and right-hand
   side in FP64. Keep the two angular vectors for each hinge row in a
   contiguous per-world FP64 layout for the solve warp. Translation
   directions are the three coordinate axes.
2. Cast the Jacobian coefficients, inverse inertia and inverse mass to
   FP32 for matrix assembly. Compute the diagonal scales and scaled
   entries in FP32, and write a single float per packed slot. Factor
   and substitute in FP32. Accumulate physical impulses in FP64.
3. Apply the impulse to the bodies in FP64, then project their velocity
   changes back onto each original row. This computes
   `J M⁻¹ Jᵀ p − rhs` without reading the packed matrix. Evaluate every
   row including skipped pivots. Solve for one correction with the same
   FP32 factors and check the corrected impulses again in FP64.
4. Reject nonfinite or out-of-tolerance results. Reconstruct only the
   rejected worlds' physical matrices and scales in FP64 and solve again
   if fallback is enabled. A terminal failure leaves the batch uncommitted.
   Apply the accepted impulses and integrate in FP64.

This retains maximal coordinates and the rigid joint formulation. It
does not compute the pose-dependent geometry in FP32. The matrix buffer
keeps its double stride for in-place recovery. The additional angular
layout costs 48 bytes per row per active world across the streams. For
115 rows and 32,768 worlds that is 86.25 MiB on the RTX PRO 6000 and
10.78 MiB on L4. The memory cost depends on concurrently active groups.

The fast path requires grouped sparse `MixedDirect`, a branch plan, only
revolute joints, at most 32 bodies including the fixed world and over
256 packed slots. It runs on SM89 and SM120 from 4,096 worlds under
the [grouping policy](../world-groups/protocol.md). This selects ANYmal C,
G1 arms, H1 and G1 by structure. FR3 has 255 slots. The payload and
inline-four contain other joint types. All three retain FP64 assembly,
as do H100, Auto and coupled contact stepping.

## Experiment design

The [trial patch](experiments/trial.patch) is an isolated experiment
against `d256cfc`. Apply it with `git apply --unidiff-zero` in a disposable
checkout of that commit. Add [probe_check.cpp](experiments/probe_check.cpp)
as a top-level executable linked against `rapide_cuda`. Build Release for
SM89 and SM120. The patched `gpu_robot_benchmark` reads `PROBE` for mixed
runs, for example `PROBE=2 gpu_robot_benchmark poses.csv 4096 mixed`.
These switches are absent from the production solver.

| Mode | First assembly and residual | Correction policy |
| --- | --- | --- |
| 0 | Previous FP64 matrix and matrix residual | Always |
| 1 | FP64 assembly, FP32 scaled storage, FP64 body projection | Always |
| 2 | FP32 assembly, FP32 scaled storage, FP64 body projection | Always |
| 3 | Same as 2 | Skip if the first physical residual is at most 1e-8 |
| 4 | Same as 2 | Skip if it is at most 1e-11 |
| 5 | Same as 2 | Always, then force a retry in every seventh world |

Run the unmodified executable before and after the probes on each
allocation. In [experiments](experiments/) filenames start with execution
order, followed by the probe number or `base`. Compare rates with the
arithmetic mean of the two controls. At 4,096 worlds on RTX PRO 6000,
mode 1 lost 2.6% across the four larger hinge cases. Mode 2 gained 15.1%
but lost 10.5% on the payload and 21.7% on the engine. This is why the
production implementation uses a narrower structural test.

The [RTX](experiments/rtx-pro-6000/accuracy.csv) and
[L4](experiments/l4/accuracy.csv) checks cover nine worlds, all seven
models and all 50 steps per mode. Each step compares rank, CPU state
and impulse differences from mode 0. State error is the largest of
position norm, angular distance, linear velocity norm and angular
velocity norm in their respective SI units. Mode 2 stayed within
4.16e-12 of the CPU with impulse changes below 7.4e-13. Mode 5 forced
700 successful FP64 retries per GPU.

Mode 3 gained 29.8% across the four eligible models on RTX at 4,096
worlds. Its G1 residual stayed under 1e-8 while its worst intermediate
state difference reached 1.67e-8. This passed the final pose test but
missed our CPU state criterion during the rollout. Mode 4 skipped just
0.75% of ANYmal corrections and none on the other six models on RTX.
We kept a correction for every world. Only reconstruction and the full
double solve are selective.

## Paired measurements

We used the [homogeneous timing protocol](../world-groups/protocol.md)
on separate [RTX PRO 6000 Blackwell Server Edition](paired/rtx-pro-6000/device.txt),
[L4](paired/l4/device.txt) and [H100 80GB HBM3](paired/h100/device.txt)
allocations. Each GPU ran both engines at 32,768, 4,096 and 16,384
worlds in that order. The selected pair CSVs use the last paired
measurement on each platform, identified as `confirm` on RTX and
`paired` on L4 and H100 in the summary. The seven mechanisms span 35 to 115 bilateral
rows, including a rank-53 engine with 65 rows. Each homogeneous batch
repeats eight distinct starts or loads. There are no contacts, collision
detection, controllers, rendering or heterogeneous batches in this test.

CUDA 12.8.1 Release includes native SM89, SM90 and SM120. Steel 0.4.0
uses [Skild's pinned Newton revision](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0 and NumPy
2.5.5. The [developer guide](../../../docs/development.md) covers
`--study sparse --worlds 32768,4096,16384`, strict H100 selection and
the local launcher. [Modal rejected the 5090 request](5090.txt). We
had no separate 5090 host available.

- Warm up ten steps per Rapide preset and per Steel trial. Reset
  initial states and time three trials of 50 synchronized 1 ms steps.
  Steel uses captured CUDA graphs. Divide world count times 50 by
  median elapsed seconds. Timings exclude setup, compilation, transfers
  of initial state and results, and diagnostic replays. Concurrent
  stage times overlap and cannot be summed to recover wall time.
- Rapide's default FP64 preset uses Baumgarte factor 0.01. Tuned FP64
  and mixed use 0.2. Each keeps the original 1e-8 physical tolerance.
  Steel uses FP32 with defaults, tuned reuse and one iteration, and
  additional [loop settings](../closed-loops/protocol.md).
- Compare every moving link across eight sampled starts after 50 ms.
  The standard test permits 0.1 mm anchor gaps in each engine, 0.5 mm
  position difference and 5 mrad orientation difference. The tight test
  requires 0.05 mm for both distances and 0.5 mrad orientation.
  Select the fastest passing Steel preset, then the fastest compatible
  Rapide preset, separately for each test. Equal endpoint limits do
  not imply identical convergence settings, impulses or trajectories.
- Each ratio in the summary is the geometric mean of seven model
  throughput ratios, with equal weight. The default columns retain all
  seven pairs and include pass counts. A ratio of 1.10 is 10% faster.
  Run `python .notes/validation/hinge-refinement/analyze.py` with NumPy
  to regenerate all tables from timing CSVs and compressed pose files.

## Controls and accuracy

The [before sweep](before/) ran `d256cfc` with native SM90 enabled.
For the [paired sweep](paired/) save that executable, then rebuild the
solver and CUDA tests with `1ae2d33` in the same image. Use the paired
sweep's own Steel readings. The sweeps used independent allocations.
Use the same-device controls to attribute changes to the solver.

For RTX and L4 at 4,096 and 32,768 worlds run the old mixed executable
immediately after the new mixed preset, before Steel. Divide the new
rate by this control in the `paired` rows of [speedup.csv](speedup.csv).
The [RTX repeat](repeat/) uses a second allocation in old, new, new,
old order. Take the arithmetic mean of the two rates for each build
before computing the ratio. The four eligible models gained 10.3% and
9.6% respectively at 32,768 worlds, but payload lost 3.9% and 3.0%.
The engine lost 3.3% and 1.1%. These two models still take the original
FP64 assembly path, so the observed loss warrants a compiler check.

On each mixed replay the benchmark checks rank and physical residuals
for every step and world. It also checks the final state of every world
against the maximal-coordinate CPU solver. The nine selected batches per
model total 55,910,400 mixed replay world-steps across the seven models.
Of these, 21,299,200 used the new path. The worst physical residual
was 4.22e-12 or less, the largest final CPU difference was below
1.52e-12 and there were zero natural retries. These are short joint-only
rollouts. Longer horizons, extreme mass ratios and contact-rich scenes
could produce different outcomes.

[Local CPU tests](ctest.txt) passed 23/23. On [RTX](paired/rtx-pro-6000/test_cuda.txt),
[L4](paired/l4/test_cuda.txt) and [H100](paired/h100/test_cuda.txt) we ran
50 CUDA, 16 packing and three robot model tests per GPU. On L4 the
[Compute Sanitizer checks](sanitizer/) ran the grouped impulse and
skipped-pivot cases under memcheck, initcheck, synccheck and racecheck.
These include an odd final group, stream reuse, per-world recovery and
rollback with recovery disabled.

## Blackwell register use

The [compiler resource reports](resources/) come from
`cuobjdump -arch sm_120 -res-usage gpu_robot_benchmark | cu++filt`
and the equivalent SM89 command on both builds. The explicit-axis
two-world assembly kernel moved from 40 to 42 registers per thread
on SM120, and stayed at 46 on SM89. The hinge FP32 assembly kernel
uses 15,360 bytes of static shared memory on SM120, down from 27,648
for the previous FP64 version.

The [register cap experiment](capped/assembly.patch) used 40 for the
explicit-axis kernel and 255 for the other variants on SM120. It cut
the payload loss to 0.5% at 32,768, but raised the FR3 assembly kernel's
register count from 40 to 64. FR3 slowed by 3.4%. We discarded this
variant. Both scheduling experiments use the same old, new, new, old
order as the RTX repeat, with one allocation per experiment.

The [launch bounds experiment](bounded/assembly.patch) targeted three
blocks of 512 threads on SM120 for two-world assembly. At 32,768 the
eligible models gained 12.1% against the previous executable. Payload
and engine were both within 0.7% of their control. The seven-model
mean gained 6.6%. However, even specifying one block for the single-world
variants changed their register usage. We split the kernel entry points
to apply the limit only to paired launches, with a shared implementation
of the arithmetic. Both experimental patches apply to `1ae2d33` with
`git apply --unidiff-zero`.

The [confirmation sweep](confirm/rtx-pro-6000/) used `a5029b3` and
the same GPU-local controls as the paired sweep. Rebuild the CUDA
benchmark and tests with the scoped launch bounds, keeping the original
`d256cfc` control. At 32,768 worlds the four hinge cases gained 12.5%
and all seven gained 7.1%. Payload and engine were within 1% of the
control. The separately instrumented G1 matrix interval declined from
3.73 to 2.76 ms and the solve interval from 7.54 to 6.79 ms, summed
across overlapping groups. The actual wall clock step declined from
2.46 to 2.15 ms.

We reran all three GPU test executables on [L4](confirm/l4/),
[H100](confirm/h100/) and [RTX](confirm/rtx-pro-6000/). To check the
scope of the compiler change, compare the [assembly kernel instruction
streams](resources/assembly-code.csv) in the paired and confirmation
builds. Run `cuobjdump -arch sm_120 -sass gpu_robot_benchmark | cu++filt`
and likewise for SM89 and SM90. Within each function, concatenate
the hexadecimal machine words in the instruction comments, including
the `0x` prefixes, and record the SHA-256 digest. All six assembly
kernels matched on SM89 and SM90, as did the three single-world
kernels on SM120. Only the three paired SM120 variants changed among
these kernels. The L4 and H100 timing tables therefore retain the
paired sweep and the RTX table uses the confirmation sweep.

The [local runner](../../../tools/local_homogeneous.py) was checked
with mocked subprocesses and a recorded 90-pair result set. A real
5090 run remains outstanding.
