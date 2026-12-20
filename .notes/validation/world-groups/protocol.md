# Concurrent world groups, 19 December 2026

[Performance notes](../../performance.md) · [Summary](summary.csv) ·
[Rapide gains](speedup.csv) · [Repeat allocations](repeat.csv) ·
[Selected pairs](best.csv) · [Tighter limits](tight.csv) ·
[All preset pairs](pairs.csv) · [Group sweep](pilots.csv)

## Primary measurements

We used the [32,768-world protocol](../matrix-free/protocol.md) with
Rapide `ce50ef8` and its parent `30890da`. CUDA 12.8.1 Release targets
native SM89 and SM120. We saved the parent's benchmark binary, overlaid
the three changed GPU implementation files and rebuilt in the same
image. Steel 0.4.0 uses [Skild's pinned Newton version](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0 and NumPy 2.5.5.
Rapide and Steel ran sequentially on the same [RTX PRO 6000 Blackwell
Server Edition](paired/rtx-pro-6000/device.txt) or [L4](paired/l4/device.txt)
for all three sizes in the order 32,768, 4,096, 16,384.

Each batch repeats one of seven mechanisms with eight distinct starts
or loads. Five trees, a bimanual payload and a prescribed inline-four
span 35 to 115 bilateral rows. The engine has 65 rows and rank 53.
This is joint-only stepping without collision detection, contacts,
controllers, rendering or heterogeneous batches. Each step advances
all worlds by 1 ms, with host synchronization after each step.
Warm up for ten steps per Rapide preset and per Steel trial. Reset the
state and time three trials of 50 steps. Divide 50 times the world
count by median elapsed seconds to get world-steps/s. Exclude setup,
state and result transfers, compilation and the diagnostic replays.

1. Use primary Rapide presets default FP64, tuned FP64 and mixed in that
   order. Default uses Baumgarte factor 0.01. Tuned and mixed use 0.2.
   All retain the 1e-8 physical tolerance. Mixed uses FP32 factorization
   and substitution, one correction and FP64 physical residual checks.
   Auto still uses FP64.
2. Repeat mixed with the previous binary. At 4,096 worlds also repeat the
   new and previous binaries again in that order. For [fixed-preset
   speedups](speedup.csv), take the median of the one or two measured
   rates per build. Divide the new rate by the previous rate and subtract
   one. Keep the engines' primary readings for the Steel comparison.
3. Run Steel FP32 default and tuned settings and the extra [loop
   presets](../closed-loops/protocol.md). The comparison checks every
   moving link for eight sampled worlds at the end of the rollout.
   Anchor gaps must be within 0.1 mm in each engine. Allow 0.5 mm
   position difference and 5 mrad angular difference between engines.
   The tight comparison uses 0.05 mm for both distances and 0.5 mrad
   for orientation. Select the fastest passing Steel result, then the
   fastest compatible Rapide result. Apply that rule again under the
   tight limits. These tests compare endpoints. The two engines have
   different constraint formulations and impulse conventions.
4. For each GPU and world count take an equal-weight geometric mean of
   seven per-model rate ratios. Every gain in the CSVs is a fraction.
   A value of 0.10 in a gain column means 10% faster. A ratio of 1.10
   in a comparison column means 110% of Steel throughput.

[Independent repeats](repeat.csv) ran the previous executable, then the
new one, then the previous one again at 8,192 and 32,768 on a second
allocation of each GPU. Each reading still uses three 50-step trials.
Use the arithmetic mean of the two controls per mechanism. These runs
measure order sensitivity and the intermediate batch size. They do
not add any Steel results to the primary comparison.

## Scheduling

The grouped implementation is internal to sparse MixedDirect. Selection
uses device compute capability, world count and the number of packed
matrix entries, including fill. A block of 512 threads processes two
worlds, covering 256 entries per world in its first iteration.

| Architecture | Eligible batches | Group size | Streams |
| --- | --- | ---: | ---: |
| SM89 | At least 4,096 worlds, up to 256 entries | 2,048 | 2 |
| SM89 | At least 4,096 worlds, over 256 entries | 1,024 | 2 |
| SM120 | At least 4,096 worlds, over 256 entries | 2,048 | Up to 8 |
| SM120 | At least 16,384 worlds, up to 256 entries | 2,048 | Up to 8 |

On SM120 cap the stream count at the number of complete groups. The
last group can have fewer worlds. Batches above 65,535 bodies stay
on the existing path because the grouped kernels use the grid's
second dimension for bodies. We measured only the devices listed above.
Other devices with the same compute capability use this policy too.

Each stream uses one disjoint slice of the existing scratch storage.
It finishes prediction, row assembly, matrix assembly, solution, any
FP64 retries and integration for one group before reusing that slice.
Different streams can overlap those stages. Full-batch storage remains
allocated for contact solves. This reduces the working set of a stream
without lowering the reserved workspace size. We did not collect cache
hit counters. The experiment measures the combined effect of grouping,
scheduling and changes to the launch geometry.

Every stream retains terminal failure flags across groups. The primary
stream joins the others before copying all status records to the host.
The batch commits candidate states and reports only on success. Timing
events are optional. The raw stage fields sum elapsed durations over all
groups, so they include overlapping intervals and can add up to several
times wall duration. Use the unprofiled wall measurements for comparisons.

## Experiments

[The pilot table](pilots.csv) records all 49 experimental settings.
The raw CSVs under [experiments](experiments) have a run index followed
by the setting. Each sweep starts and ends with the previous executable.
Compare each setting with the mean of those controls. All non-timing
fields matched the corresponding baseline at CSV precision. All pose
files matched byte for byte within each sweep. We omitted duplicate pilot
poses and kept one common set for each independent repeat.

For a disposable checkout of `30890da`, save an unmodified benchmark
executable and apply [serial.patch](experiments/serial.patch) with
`git apply --unidiff-zero`. Rebuild the benchmark, set `VARIANT` to
the group size and run `gpu_robot_benchmark poses.csv 32768 mixed`.
The serial prototype also ran at 16,384 on L4. Apply
[concurrent.patch](experiments/concurrent.patch) on top of the first
patch and rebuild for concurrent sweeps. Use a numeric setting equal to
the stream count times 1,000,000 plus the group size. For example,
`8002048` selects eight streams of 2,048 worlds. These patches are
experimental. The integrated build selects the schedule automatically.

## Validation and reproduction

The [local CPU suite](local-ctest.txt) passed all 23 tests. The expanded
CUDA suite passed 49 cases on [RTX](checks/rtx-pro-6000/test_cuda.txt)
and [L4](checks/l4/test_cuda.txt). The two added or extended tests
exercise a 16,387-world retry and rollback case and a 4,099-world
joint/contact/joint sequence. L4 Compute Sanitizer passed
[memcheck](checks/l4/memcheck.txt), [initcheck](checks/l4/initcheck.txt),
[synccheck](checks/l4/synccheck.txt) and [racecheck](checks/l4/racecheck.txt)
on those tests. The primary benchmark image ran the earlier 48 cases
before the two test files were updated. The implementation is identical
in both images.

For each mixed result the benchmark checks every world's final state
against the CPU maximal solver and checks rank and physical residual in
every world on every step of a separate replay. The [control poses](paired)
and mixed poses matched byte for byte, and all non-timing fields matched
at CSV precision. Pose CSVs are losslessly gzip-compressed.

To repeat the primary sweep with the current build, run from the
repository root. Use the archived files to reproduce the comparison
without a GPU.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --gpu RTX-PRO-6000 --study sparse --worlds 32768,4096,16384
uv run --locked --group modal modal run -m tools.modal_homogeneous --gpu L4 --study sparse --worlds 32768,4096,16384
uv run --locked --group viewer python tools/compare_homogeneous.py .notes/validation/world-groups/paired --best
uv run --locked --group viewer python tools/compare_homogeneous.py .notes/validation/world-groups/paired --all-pairs
```
