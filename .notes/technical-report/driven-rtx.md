# Driven joint holds on RTX PRO 6000

26 December 2026 · [Protocol](../validation/driven-rtx/protocol.md) ·
[Allocation results](../validation/driven-rtx/selected.csv) ·
[H100 comparison](driven-h100.html)

**Steel led the articulated solver in all 12 driven cases on each of two
RTX PRO 6000 Blackwell Server Edition cards.** The same Rapide solver
led in 9 of 12 on H100. On RTX, G1 came closest at 4,096 worlds, with
4.71M world-steps/s against Steel's 5.64M.

## Throughput relative to Steel

Each entry divides Rapide ABA throughput by Steel throughput with the
fastest Steel setting that passed on both allocations. Values above 1×
favor Rapide. Each rate is the geometric mean of two medians of three
trials. The final column gives Steel's iteration count.

| Driven | 4,096 | 16,384 | 32,768 | Iterations |
| --- | ---: | ---: | ---: | ---: |
| FR3 | 0.63× | 0.58× | 0.55× | 1 |
| ANYmal C | 0.66× | 0.68× | 0.65× | 8 |
| H1 | 0.17× | 0.15× | 0.14× | 12 |
| G1 | 0.84× | 0.72× | 0.71× | 8 |

| Passive | 4,096 | 16,384 | 32,768 | Iterations |
| --- | ---: | ---: | ---: | ---: |
| FR3 | 0.66× | 0.60× | 0.58× | 1 |
| ANYmal C | 0.72× | 0.73× | 0.69× | 8 |
| H1 | **1.11×** | **1.10×** | **1.07×** | 16 |
| G1 | **1.03×** | 0.95× | 0.95× | 12 |

The four passive wins held on both cards. H1 is sensitive to the
accuracy threshold. At 12 Steel iterations, driven H1 reached a largest
link position difference of 0.483 mm from ABA against a 0.50 mm limit.
No H1 preset passed the tighter 0.05 mm check. FR3, ANYmal C and G1
passed the tighter check in every selected case.

## What changed between H100 and RTX

Comparing the [H100 results](../validation/driven-h100/selected.csv) with
the [RTX measurements](../validation/driven-rtx/selected.csv) at 16,384
worlds shows a shift in both engines. Rates are in millions of world-steps
per second. The Steel iteration count is the same on both GPUs for each
driven workload.

| Robot | ABA on H100 | ABA on RTX | Steel on H100 | Steel on RTX | ABA/Steel on H100 | ABA/Steel on RTX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FR3 | 104.17 | 42.87 | 51.78 | 73.47 | 2.01× | 0.58× |
| ANYmal C | 23.39 | 11.57 | 12.84 | 17.05 | 1.82× | 0.68× |
| H1 | 2.56 | 1.10 | 5.64 | 7.60 | 0.45× | 0.15× |
| G1 | 13.73 | 6.07 | 6.29 | 8.45 | 2.18× | 0.72× |

The separate [4,096-world replay](../validation/driven-rtx/trace/summary.csv)
recorded the same contact solver choices on both GPU types. It covers
eight target patterns over 50 steps for each robot with feet.

* **FR3** has no contacts. The gap here warrants profiling the articulated
  dynamics and integration kernels before changing the contact solver.
* **ANYmal C** used PGS alone on 392 of 400 observations. The sticking
  prediction handled the other eight. This fixture gives the most direct
  evidence about the performance of the full step when PGS is active.
* **G1** accepted all 400 sticking predictions and never ran PGS.
* **H1** accepted 103 sticking predictions. The other 297 observations
  ran eight PGS sweeps followed by an average of 67.1 reduced ADMM
  iterations. At least one pattern needed this fallback at every step.
  At 16,384 worlds the archived maximal solver delivered 3.37M world-steps/s,
  against 1.10M for ABA and 7.60M for Steel.

Rapide uses FP64 on this articulated path. Steel uses FP32 and replays
captured CUDA graphs. Precision and launch overhead are candidates for
profiling. These measurements do not isolate their contributions.

## Scope

The holds start at rest with fixed, uncapped PD targets. The results
include foot contact generation and per-step synchronization. They cover
50 ms of simulation and do not establish walking performance or
long-horizon stability. Each solver ran separately.
