# GPU-controlled ANYmal C walking

29 December 2026 · [Protocol](../validation/device-control/protocol.md) ·
[Per-engine measurements](../validation/device-control/summary.csv) ·
[Controller example](../../python/anymal_walk.py) · [FP32 follow-up](aba-precision.md)

**Rapide ABA led on H100. Steel 8 led on RTX PRO 6000.** All engines ran
the same FP32 PyTorch policy at 50 Hz in 4,096 environments. Each 10-second
walk comprised 10,000 physics steps. State, network evaluation and position
targets stayed on CUDA. Calls still synchronized with the host. The comparison
includes collision, stepping, observation construction, inference and applying
targets. It excludes setup and diagnostic sampling.

## Sustained throughput

Million world-steps/s over steps 501–10,000. Each column uses a single
allocation per GPU shared by all five configurations. The MuJoCo Warp
entries use Newton collision and graph replay. The 10/10 setting produced
line-search limit warnings on both GPUs.

| Engine | H100 physics | H100 combined | RTX physics | RTX combined |
| --- | ---: | ---: | ---: | ---: |
| Rapide ABA | 18.117 | **16.640** | 9.264 | 8.958 |
| Steel 8 | 7.663 | 7.382 | 10.531 | **10.185** |
| Steel 12 | 7.149 | 6.915 | 9.869 | 9.563 |
| MuJoCo Warp 100/50 | 5.919 | 5.754 | 9.560 | 9.275 |
| MuJoCo Warp 10/10 | 5.907 | 5.713 | 9.545 | 9.261 |

On H100, ABA achieved 2.25× the combined throughput of Steel 8 and 2.89×
that of MuJoCo Warp 100/50. On RTX the corresponding ratios were 0.88×
and 0.97×. Against the [earlier CPU-policy runs](aba-walk.md), ABA's
combined rate rose from 1.373M to 16.640M on H100 and from 3.038M to
8.958M on RTX. These comparisons span different allocations, host loads,
policy implementations and state adapters.

## Where the H100 advantage appears

The [archived timing windows](../validation/device-control/summary.csv) give
475 control periods over steps 501–10,000. Divide each timer by 475 and
convert to milliseconds for one policy update and 20 physics steps across
4,096 worlds. Totals use unrounded inputs.

| H100 | Physics (ms) | Control (ms) | Total (ms) |
| --- | ---: | ---: | ---: |
| Rapide ABA, FP64 | 4.522 | 0.401 | 4.923 |
| Steel 8 | 10.690 | 0.406 | 11.097 |
| MuJoCo Warp 100/50 | 13.841 | 0.395 | 14.236 |

Physics accounts for 6.169 ms of the 6.173 ms advantage over Steel.
It includes collision, dynamics, contact, integration, launches and
synchronization. MuJoCo Warp actually spent slightly less time on control.
These timers cannot assign a fraction of the lead to any particular kernel.

The [driven FR3 hold](../validation/driven-h100/protocol.md) removed foot
contacts and the policy. At 4,096 worlds ABA still reached 1.99× Steel on
H100, but only [0.63× on RTX PRO 6000](driven-rtx.md). This is a separate
robot and workload. It rules out PGS as a complete explanation across tasks.
It does not isolate the cause of the ANYmal gap.

To localize the ABA result, repeat the same robot and drive states with
no contacts, supplied contacts, then live detection. Split prediction,
factorization, contact response, iteration, integration and synchronization.
Record predictor hits and sweep counts. Keep the [maximal ADMM
experiment](joint-elimination-experiment.md) separate.

## Where the RTX gap remains

Average milliseconds per 20 physics steps and one policy update across
the sustained RTX window.

| Engine | Physics | Control | Total |
| --- | ---: | ---: | ---: |
| Rapide ABA | 8.843 | 0.302 | 9.145 |
| Steel 8 | 7.779 | 0.265 | 8.043 |
| MuJoCo Warp 100/50 | 8.569 | 0.264 | 8.833 |

Physics accounts for about 97% of the time gap to Steel 8. Removing the
entire Rapide control cost would still leave 9.264M world-steps/s versus
Steel's 10.185M including control. Collision, synchronization and the
ABA/PGS solve are the next stages to time individually on this hardware.

## Startup

Million world-steps/s over the full 10,000 steps, including startup inside
the timed loop. The first allocation on each GPU ran ABA first, followed
by MuJoCo Warp 10/10, Steel 8, MuJoCo Warp 100/50 and Steel 12.

| Engine | H100 combined | RTX combined |
| --- | ---: | ---: |
| Rapide ABA | 15.295 | 3.660 |
| Steel 8 | 7.217 | 9.265 |
| Steel 12 | 6.728 | 8.797 |
| MuJoCo Warp 100/50 | 5.634 | 8.539 |
| MuJoCo Warp 10/10 | 5.599 | 5.931 |

A [fresh RTX run](../validation/device-control/repeat/summary.csv) placed
Steel 8 first, MuJoCo Warp 100/50 second and ABA last. The large startup
cost followed the first engine. In the first 100 steps, control took
6.089 s for ABA in the original order and 0.352 s with ABA last. For
Steel 8 it took 0.391 s in the original order and 6.036 s with Steel
first. This is consistent with a shared first-use cost. The timers do
not identify which CUDA or PyTorch operation caused it.

Including startup reversed the full-window result. The repeat yielded
7.551M for ABA, 6.020M for MuJoCo Warp and 4.053M for Steel. After
step 500 the ordering was stable at 10.085M for Steel 8, 9.278M for
MuJoCo Warp 100/50 and 8.948M for ABA. Both runs used one allocation
per order, so a host difference could contribute to the variation.

## Tracking and scope

All ten primary walks completed with zero falls at every 100-step
checkpoint. Mean forward travel was 7.777 m for ABA, 7.773 m for Steel 8
and 7.725 m for MuJoCo Warp 100/50. Sustained mean absolute forward speed
error was about 0.052, 0.052 and 0.050 m/s, respectively. The largest
sampled overlaps across the two GPUs for those engines were under 0.001 mm,
about 0.315 mm and about 14.170 mm. They are sparse samples in FP32. See the
[every-step CPU-policy contact audit](../validation/aba-walk/audit/protocol.md)
for how sampling affects interpretation.

This workload uses a floating quadruped with unbounded implicit revolute
drives and four spheres on flat ground. The results apply to these solver
settings and the tested integrations. They do not establish comparable
behavior on terrain, with torque limits, self-collision or closed linkages.
