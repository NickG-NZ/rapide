# Walking throughput and contact accuracy

29 December 2026 · [Protocol and run records](../validation/contact-accuracy/protocol.md) · [Measurements](../validation/contact-accuracy/accuracy.csv) · [Timings](../validation/contact-accuracy/summary.csv)

**Rapide FP32 achieved 13.35 million world-steps/s including control on RTX PRO 6000.** This was 29% ahead of Steel 8 and 43% ahead of MuJoCo Warp 100/50 on this flat-ground ANYmal C walk. On eight prescribed robot states it also had smaller link-velocity and net ground-impulse errors against an independently assembled rigid Coulomb reference. The analytical tests show much closer agreement between engines on sustained loads and sliding distance.

![Sustained walking throughput against peak overlap and single-step impulse error](figures/contact-accuracy.png)

The same seven solver configurations appear in both panels. Each throughput point uses a 4,096-world timing run. The horizontal axes use separate, untimed measurements. The left panel samples every physics step during eight live walks. The right panel compares one step from eight specified initial states. Both horizontal axes are logarithmic. A soft-contact model can spread impulse over many steps.

## Live walking

All controllers used the same PyTorch policy at 50 Hz, with an independent feedback trajectory in each world. Throughput covers steps 501–10,000 on one allocation and includes observation, network evaluation, target upload, collision and physics. The diagnostic replay uses 10,000 steps at 1 ms for each of the eight commands from 0.4 to 1.1 m/s. No falls were observed. Each configuration has one timing run.

| Engine and setting | M world-steps/s | Peak overlap (mm) | Mean near-ground slip (mm/s) | 99th percentile vertical reaction (body weights) |
| --- | ---: | ---: | ---: | ---: |
| Rapide FP32, 1e-4 | **13.347** | <0.001 | 16.38 | 8.16 |
| Rapide FP64, 1e-4 | 9.279 | <0.001 | 16.45 | 8.15 |
| Rapide FP64, 1e-8 | 8.951 | <0.001 | 16.60 | 8.15 |
| Steel 8 | 10.354 | 1.651 | 18.03 | 8.18 |
| Steel 32 | 7.494 | 1.680 | 17.15 | 7.99 |
| MuJoCo Warp 10/10 | 9.322 | 18.657 | 30.85 | 2.35 |
| MuJoCo Warp 100/50 | 9.315 | 18.657 | 30.85 | 2.35 |

**Depth.** We reconstructed all four sphere bottoms from observed poses. Rapide's penetration readings are close to the FP32 observation precision. Treat the three values as below 0.001 mm. Steel 8 exceeded 0.1 mm in 0.70% of world-steps and Steel 32 in 0.53%. Increasing the sweep count lowered the 99th percentile from 0.060 to 0.035 mm despite the slightly higher single worst overlap.

**Slip.** We used the speed of the material point at the bottom of each sphere, including its angular motion, whenever the signed gap was at most 0.1 mm. This includes brief impacts and departures. With a 0.5 mm cutoff, the means for Rapide FP32, Steel 8 and Warp 100/50 become 36.13, 37.72 and 36.65 mm/s. The apparent advantage is sensitive to how stance is defined. The archive includes a three-consecutive-sample check.

**Force.** Net vertical reaction inferred from momentum averaged within 0.1% of body weight for every solver. The largest 1 ms averages were 23.61 body weights for Rapide FP32, 24.86 for Steel 8 and 3.03 for Warp 100/50. Real foot compliance and measured force traces would be needed to judge these peaks. The 10/10 setting issued line-search limit warnings. We use 100/50 as the primary Warp comparison.

**Startup.** Including all 10,000 steps changes the ordering. Rapide FP32 achieved 6.69M, Steel 8 achieved 4.07M and Warp 100/50 achieved 8.55M. Steel 8 ran first. The [previous order check](device-control.md) found large first-use costs. The sustained result applies to long-running workloads.

## What each solver does from the same robot state

The [eight starts](../validation/contact-accuracy/one-step.csv) use one stance, six initial velocity combinations with feet on the plane, one closing gap and one free-flight step. We independently form the 18-coordinate mass matrix and a 12-row contact response in NumPy FP64. Each velocity error below is the root mean square of 104 vector differences across 13 moving links and eight worlds. Impulse is the RMS of eight net vector differences. All three errors use a rigid, perfectly inelastic reference.

[Appendix C](rapide.md#c--rigid-contact-reference-and-limitations) describes the reference and its limitations. A separate [Pinocchio 3.8.0 calculation](../validation/contact-accuracy/pinocchio.csv) agreed with the NumPy net impulse vectors within 4.01e-12 N·s across all eight starts. Both implementations use the same rigid contact assumptions.

| Engine and setting | COM velocity (m/s) | Angular velocity (rad/s) | Net impulse (N·s) |
| --- | ---: | ---: | ---: |
| Rapide FP32, 1e-4 | 4.76e-6 | 1.55e-5 | 8.02e-5 |
| Rapide FP64, 1e-4 | 4.99e-6 | 1.62e-5 | 8.02e-5 |
| Rapide FP64, 1e-8 | 2.40e-6 | 6.20e-6 | 6.97e-5 |
| Steel 8 | 1.31e-3 | 2.31e-3 | 2.90e-2 |
| Steel 32 | 7.13e-4 | 3.07e-4 | 1.10e-2 |
| MuJoCo Warp 10/10 | 0.385 | 1.01 | 10.83 |
| MuJoCo Warp 100/50 | 0.385 | 1.01 | 10.83 |

These values include differences in model, collision, input rounding, solver convergence and state output. The largest initial gap difference from nominal was 0.094 µm or less. Recomputing only the reference normal bias from each engine's starting geometry changed Steel 8 impulse error from 0.02902 to 0.02883 N·s. For Rapide FP64 at 1e-8 the closing-gap case dominates. On the six touching starts its impulse RMS error was 5.45e-9 N·s. The common reference has zero gap allowance and Rapide allows 1e-8 m.

## Four analytical checks

The sphere and block each weigh 9.81 N. All engines use a 1 ms step and a friction coefficient of 0.75. Values below refer to Rapide FP32 at 1e-4, Steel 8 and MuJoCo Warp 100/50.

| Test | Analytical target | Rapide | Steel | MuJoCo Warp |
| --- | ---: | ---: | ---: | ---: |
| Static support, last 100 ms (N) | 9.81 | 9.81 | 9.81 | 9.81 |
| Static penetration (mm) | 0 | 0 | 0 | 0.367 |
| Drop impulse at 5 ms after nominal impact (N·s) | 1.962 | 1.962 | 1.962 | 0.847 |
| Drop impulse at 200 ms after nominal impact (N·s) | 1.962 | 1.962 | 1.962 | 1.962 |
| Sliding distance (mm) | 147.150 | 146.415 | 146.415 | 146.485 |
| Onset of sustained slip (degrees) | 36.870 | 36.85–36.90 | 36.85–36.90 | 36.85–36.90 |

The drop impulse excludes support after nominal touchdown. Warp takes longer to transfer it, consistent with its [soft contact model](https://mujoco.readthedocs.io/en/stable/computation/index.html#soft-contact-model). The controller tests and rigid reference do not establish real-world force fidelity.

Warp came closest to the continuous sliding distance. A semi-implicit Euler calculation at 1 ms predicts 146.41425 mm. Rapide and Steel were within 0.002 mm of that discrete prediction. On the [incline sweep](../validation/contact-accuracy/inclines.csv), using thresholds of 0.5, 1 and 2 mm/s gave the same brackets.

**Strict-tolerance exception.** Rapide FP64 at 1e-8 rejected the first step at 36.90° after 2,000 sweeps. The other 20 angles completed separately, leaving a bracket of 36.85–36.95°. The failed load stays in the results. Both Rapide modes at 1e-4 completed the full sweep. The [precision study](aba-precision.md) also records failures of FP32 at tighter tolerances on long walks.
