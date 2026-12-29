# Closed-loop ANYmal C walking on H100 and RTX PRO 6000

28 December 2026 · [Protocol and reproduction](../validation/aba-walk/protocol.md) ·
[Rates and diagnostics](../validation/aba-walk/summary.csv) ·
[Control timings and every-step foot gaps](../validation/aba-walk/audit/protocol.md)

**ABA led physics throughput on H100. Steel led physics throughput on
RTX PRO 6000.** With the host controller included, Steel led on H100
and MuJoCo Warp led on RTX. Each GPU ran all five configurations in a
single allocation. Small differences may reflect run order or host load.

Each run advanced 4,096 worlds for 10,000 steps of 1 ms. The same 50 Hz
neural policy drove each engine using its own live state. Eight forward
commands ranged from 0.4 to 1.1 m/s. Four spheres represented the feet
on flat ground. All ten measured walks completed with no falls at any
100-step checkpoint.

## Sustained throughput

Million world-steps/s for steps 501 through 10,000. Physics includes
collision and a synchronization every step. The combined rate adds
state download, observations, host policy execution and target upload.

| Engine | H100 physics | H100 combined | RTX physics | RTX combined |
| --- | ---: | ---: | ---: | ---: |
| Rapide ABA | **17.393** | 1.373 | 9.303 | 3.038 |
| Steel 8 | 7.628 | **1.930** | **10.533** | 3.165 |
| Steel 12 | 7.081 | 1.925 | 9.861 | 3.123 |
| MuJoCo Warp 100/50 | 5.874 | 1.877 | 9.590 | **3.258** |
| MuJoCo Warp 10/10 | 5.850 | 1.832 | 9.464 | 3.219 |

Against Steel 8 and MuJoCo Warp 100/50, ABA achieved 2.28× and 2.96×
their physics rates on H100, and 0.88× and 0.97× on RTX. The MuJoCo
Warp runs used Newton's explicit collision pairs. The smaller 10/10
budget produced line search limit warnings on both GPUs. The larger
budget is the primary comparison. The numbers after the engine names
give Steel iterations or MuJoCo solver and line search limits.

Over this window, ABA spent 92% of its measured H100 time and 67% of
its measured RTX time in the host control path. For a 100-step interval,
the median time for all five controller updates on H100 was 274 ms
for ABA, 160 ms for Steel 8 and 147 ms for MuJoCo Warp 100/50. The engines
share the network implementation but differ in state transfers, conversion
and uploads. The timers do not separate these costs from inference or
host scheduling. The [GPU controller follow-up](device-control.md) compares
all five configurations with the same PyTorch policy on CUDA.

## Full 10-second walk

Million world-steps/s including steps 1 through 500. Model setup, graph
compilation and diagnostic downloads are outside both timers. The first
100 RTX ABA steps cost 607 ms, compared with 55 ms for the next 100.

| Engine | H100 physics | H100 combined | RTX physics | RTX combined |
| --- | ---: | ---: | ---: | ---: |
| Rapide ABA | 17.214 | 1.372 | 8.195 | 2.908 |
| Steel 8 | 7.598 | 1.931 | 10.510 | 3.168 |
| Steel 12 | 7.046 | 1.922 | 9.834 | 3.126 |
| MuJoCo Warp 100/50 | 5.850 | 1.874 | 9.552 | 3.252 |
| MuJoCo Warp 10/10 | 5.824 | 1.831 | 9.427 | 3.214 |

## Task agreement and contact differences

| Engine | H100 mean travel (m) | RTX mean travel (m) | H100 peak depth (mm) | RTX peak depth (mm) |
| --- | ---: | ---: | ---: | ---: |
| Rapide ABA | 7.777 | 7.777 | 0.000 | 0.000 |
| Steel 8 | 7.774 | 7.774 | 0.301 | 0.284 |
| Steel 12 | 7.772 | 7.774 | 0.356 | 0.375 |
| MuJoCo Warp 100/50 | 7.725 | 7.725 | 14.170 | 14.170 |
| MuJoCo Warp 10/10 | 7.725 | 7.725 | 14.170 | 14.170 |

Travel measures the base origin's forward displacement. Depth measures
the greatest positive foot penetration over the sampled checkpoints.
Zero means that no penetration was observed at those instants. It gives
no bound on the distance above the ground or the penetration between
samples. MuJoCo uses soft contacts. Similar walking performance here
does not establish equal contact accuracy.

The [H100 holds](../validation/driven-h100/protocol.md) and
[RTX holds](driven-rtx.md) used static targets and 50 steps. The present
walk establishes performance for one quadruped with moving targets.
It does not cover humanoids, self-collision, effort limits or terrain.
