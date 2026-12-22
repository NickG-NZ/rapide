# Contact throughput at 16,384 worlds and the cost of a wider build

[Publication review](../../technical-report/publication.md) ·
[Scorecard](../../technical-report/scorecard.html) ·
[Selected pairs](best.csv) · [All preset pairs](pairs.csv) ·
[Fixed-preset comparison](width.csv) · [Geometric means](summary.csv)

## Results on 21 December 2026

The [Modal run](https://modal.com/apps/nick-3/main/ap-tBCIut8epITFEZVL3LnL02)
used one allocation for both builds and Steel on each of
[H100](runs/checks/h100/device.txt), [RTX PRO 6000](runs/checks/rtx-pro-6000/device.txt)
and [L4](runs/checks/l4/device.txt). The first three numeric columns are
geometric means in millions of synchronized world-steps per second for
the six selected pairs. The last column uses the separate fixed-penalty
comparison in both orders.

| GPU | Steel | 224 rows | 1,024 rows | 224 / Steel | 1,024 / Steel | Paired throughput change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | 7.26 | 8.76 | 8.44 | 1.207× | 1.163× | −3.67% |
| RTX PRO 6000 | 9.55 | 6.56 | 6.24 | 0.687× | 0.654× | −4.80% |
| L4 | 2.01 | 1.26 | 1.19 | 0.624× | 0.593× | −4.57% |

Rapide / Steel with 224 rows and 1,024 rows respectively, at the same
16,384 environments. Each cell shows the two ratios in that order.

| Workload | H100 | RTX PRO 6000 | L4 |
| --- | ---: | ---: | ---: |
| G1 support | 1.410 / 1.364 | 0.828 / 0.797 | 0.720 / 0.686 |
| G1 landing | 1.235 / 1.195 | 0.676 / 0.651 | 0.653 / 0.618 |
| H1 support | 1.282 / 1.239 | 0.796 / 0.765 | 0.644 / 0.622 |
| H1 landing | 1.697 / 1.641 | 0.917 / 0.880 | 0.852 / 0.817 |
| ANYmal C support | 0.925 / 0.884 | 0.541 / 0.502 | 0.487 / 0.457 |
| ANYmal C landing | 0.883 / 0.843 | 0.477 / 0.446 | 0.469 / 0.440 |

At a fixed penalty, throughput fell on all 18 workloads. Losses ranged
from 2.94% on H100 H1 landing to 6.93% on RTX ANYmal C support. Both
orders gave the same direction in every case. Keep 224 as the default
for these workloads and offer wider builds when capacity requires them.
This experiment cannot predict throughput with hundreds of active contacts.

Both builds passed all 57 CUDA test cases on each device. The matched
sampled link poses and all 11 recorded diagnostic fields agreed at CSV
precision across widths and repeats. Maximum reported residual was
9.98 × 10⁻⁹. All 36 selected pairs passed the standard endpoint screen.
H1 support and landing missed the tight screen on each GPU. On RTX,
the selected G1 landing pair missed it too, with a 54.85 µm position
difference. Switching Steel from `i12` to `reuse12` brought that to 34.99 µm.
The [tight selection](tight.csv) contains the four passing cases per GPU
and build. The primary scorecard retains the standard selections.

## Two comparisons on each allocation

The archived run used the local solver at `f4d39a1` for all three GPUs.
The first build was unchanged. The [experimental patch](wide.patch) adapts the row setting from `0abdfea`
to this revision's templated kernels for the second build. The CMake
setting `RAPIDE_GPU_CONTACT_ROWS=1024` applies to both host and device
compilation, including the layout of the per-world impulse reports.
The assembly, recovery and solve kernels specify their template block
width with `__launch_bounds__` so full-width blocks fit the register
budget. The overflow regression scales with the build limit. No changes
to physical tolerances, ADMM penalties or contact selection.

The comparison measures the end-to-end cost of shipping this larger
budget on ordinary foot workloads. It includes any effects of the
compiler's launch bounds and extra report storage. G1, H1 and ANYmal C
reserve 139, 119 and 72 scalar rows respectively. Assembly and recovery
therefore still use 160, 160 and 96 threads. The raw impulse array grows
by 6,400 bytes per world, or 100 MiB per 16,384-world report buffer.
Actual contact counts vary during landing. In the CUDA tests, the active
row boundary case exercises the compiled maximum with frictionless rows.

* **Against Steel.** On each GPU, run the 224-row binary at penalties
  1 and 0.03, then the 1,024-row binary at the same penalties. After
  the repeats, run Steel once across its eight presets. For each build
  independently select the fastest passing Steel preset and fastest
  compatible Rapide preset from the first invocations. Use the 224-row
  result for the primary scorecard. Both builds share the same Steel
  timings and poses. The analysis mirrors the two Steel files between
  directories for compatibility with the repository comparison tool.
* **Cost of the row budget.** Hold Rapide's penalty at 0.03 and compare
  224, 1,024, 1,024 and 224 rows in that order. Compute the arithmetic
  mean of the two median rates for each build, then divide the wider
  build's rate by the standard rate for each workload. A value of 0.90
  means the wide build processes 10% fewer world-steps per second.
  Report first and reverse order separately. The GPU summary takes the
  geometric mean across the six workloads, giving each one equal weight.
  Keep the extra repeats out of preset selection.

## Timing and acceptance

As in the [earlier confirmation runs](../contact-throughput/confirm/),
each trial has 50 synchronized 1 ms steps after reset. Warm up for 10 steps
per Rapide invocation and before each Steel trial. Divide 819,200
world-steps by median elapsed seconds across three trials. Include
sphere–plane detection on Rapide and Newton detection on Steel. Exclude
setup, transfers, profiling, rendering and control. Each homogeneous batch
runs G1, H1 or ANYmal C in support or oblique landing with friction 0.6.
Landing repeats eight initial heights. The solver checks physical errors
at 1e-8. The independent diagnostic replay checks all worlds and exports
the final poses of every moving link in the first eight worlds.

The [pairing code](../../../tools/compare_homogeneous.py) checks final
anchor gaps and penetration in both engines against 0.1 mm. Inter-engine
positions must agree to 0.5 mm, orientations to 5 mrad. The tight flag
uses 0.05 mm for all distances and 0.5 mrad for orientations. These are
endpoint checks. The two builds are also compared directly at matching
penalties, including the repeated runs. See `CHECKS` and `MIXED` in
[analyze.py](analyze.py) for the diagnostic fields compared at CSV precision.

## Reproduction

Rebuild the archived tables and scorecard offline with Python 3.12 and NumPy.
These commands use the measured timings and poses in this checkout.

```sh
python3 .notes/validation/foot-16k/analyze.py
python3 .notes/technical-report/scorecard.py
```

To run a **new comparison** on the checked-out solver, the
[runner](../../../tools/modal_foot_rows.py) uses the built-in
`RAPIDE_GPU_CONTACT_ROWS` setting for both builds. The historical
`wide.patch` applies only to the original experimental revision.
The first command below uses paid GPU time. New results go under
`build/foot-16k` so the archived measurements stay intact. On builds
without mixed elimination, the two mixed-precision metrics are absent.

```sh
RAPIDE_GPU_CONTACT_ROWS=224 uv run --locked --group modal modal run -m tools.modal_foot_rows
python3 .notes/validation/foot-16k/analyze.py build/foot-16k
```
