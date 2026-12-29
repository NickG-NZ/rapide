# Contact accuracy protocol

29 December 2026 · [Report](../../technical-report/contact-accuracy.md) · [Summary](accuracy.csv) · [Timing windows](summary.csv) · [Per-angle results](inclines.csv) · [One-step results](one-step.csv)

## Runs

Rapide's solver is at `f12789a` with the controller and timing harness from `397ae1a`. The only change in the previous Newton walking adapter extracts its existing solver setup into a shared function. Both allocations used the same [Newton revisions](rtx/revisions.txt), friction 0.75, gravity 9.81 m/s², no explicit bounce, a 1 ms step, sphere-plane collision and a nominal 5 mm detection range. Newton uses explicit pairs, a 2.5 mm gap per shape and eight contact slots per world. Rapide uses its direct detector with a 5 mm margin. Its default position slop is 1e-8 m. The environments have no terrain or self-collisions.

| Archive key | Solver |
| --- | --- |
| aba | Rapide FP64, tolerance 1e-8 |
| aba64 | Rapide FP64, tolerance 1e-4 |
| aba32 | Rapide FP32 solve, FP64 integration and acceptance, tolerance 1e-4 |
| steel8, steel32 | Steel with 8 or 32 iterations, kinematic reuse, augmented drives, Baumgarte 0.2 |
| mjw10, mjw100 | Newton MuJoCo Warp 4.1.0, elliptic cone, 10/10 or 100/50 iteration and line-search limits |

* [RTX timing allocation](https://modal.com/apps/nick-3/main/ap-OrayRxpbt28Xl6RvkQdaka) ran Steel 8, Rapide FP32, Warp 100/50, Rapide FP64 1e-8, Steel 32, Rapide FP64 1e-4 and Warp 10/10 in order, one process per engine. Each row in [the timing archive](rtx/) covers 100 physics steps and records cumulative clocks. See the [GPU controller protocol](../device-control/protocol.md) for phase boundaries. The headline window uses steps 501–10,000. The CSV also includes the first 2,000 and all 10,000. No individual phase or solver was retimed selectively.
* [RTX accuracy allocation](https://modal.com/apps/nick-3/main/ap-RC5SaKy1apjhQANdb5COWs) used the same order in a separate replay. The [compressed arrays](replay/) contain all six fixtures and the logs include iteration warnings and rejected loads. The 10/10 setting emitted line-search warnings. Execution time on the instrumented path does not enter the throughput results.
* During development the [first replay](https://modal.com/apps/nick-3/main/ap-QEVz1LbZJmkeq4Cxz2AHHy) encountered an out-of-bounds index in the Python block result check. The [corrected block replay](https://modal.com/apps/nick-3/main/ap-cJUcRQJKqOwXUg7rUcfQpT) and [single-load isolation](https://modal.com/apps/nick-3/main/ap-P2nSWFlakXxXC2SDfgaTRh) exposed a separate rejection at 36.90°. The final replay includes both fixes to the harness. No solver tolerance changed in response.

## Analytical fixtures

The [shared inputs](../../../tools/driven/contact_accuracy.py) specify initial height, horizontal and vertical velocities and additional horizontal and vertical COM forces. Rapide's [untimed executable](../../../tools/driven/contact_probe.cpp) and the Newton adapter receive the same arrays. The per-case archives store the rows, diagonal inertia for primitive bodies, sphere geometry and state at time zero and every subsequent step. The final axis is COM position, orientation xyzw, world COM velocity and world angular velocity. The analyzer converts observations to FP64 before differencing.

1. **Loaded contact.** A 1 kg solid sphere of radius 0.125 m starts at rest with its bottom on the plane. After 400 steps, report depth and the mean and RMS error of the inferred vertical force over the last 100 steps. With no other external load, $F_z=m(\Delta v_z/h+g)$. This checks support and momentum balance. It cannot identify the force distribution across multiple contacts.
2. **Drop.** A second identical sphere falls 0.1962 m from rest. Perfectly inelastic impact at 0.2 s gives $J=m\sqrt{2gd}=1.962$ N·s. At 205 and 400 ms, compute $m(v_z(t)-v_z(0)+gt)$ less $mg(t-0.2)$. Both samples include the same nominal impact and subtract the weight carried since touchdown. Reporting the short window separately reveals delayed transfer. In the long window any body at rest will necessarily be near the target.
3. **Slide.** A 1 kg block has box inertia, half dimensions (0.125, 0.09375, 0.0625) m and four 0.03125 m radius corner supports. It starts at 1.4715 m/s along x. Report travel at step 500 and verify terminal speed below 0.1 mm/s. The continuous stopping distance is $v_0^2/(2\mu g)$. For semi-implicit Euler, sum $h\max(v_0-i\mu gh,0)$ over steps $i=1$ through 500.
4. **Incline.** Start the block at rest and apply a constant COM load equivalent to rotating gravity into plane coordinates, giving net acceleration $(g\sin\theta,0,-g\cos\theta)$ before contacts. This keeps the collision geometry identical. Use 21 angles from 0° to 50° and 500 steps each. The rigid threshold is $\arctan(0.75)=36.8698976°$. Bracket it with the last angle below and first angle above 1 mm/s absolute mean downslope speed over steps 251–500. Repeat at 0.5 and 2 mm/s. This measures sustained motion and can mask slow creep. The CSV also gives late acceleration and the ideal sliding acceleration. When a rejected world stops the whole batch, each load is rerun in isolation at the same settings. Missing states from a rejection are NaN. No interpolation or automatic relaxation is used.

## Controlled walking

One world per command from 0.4 through 1.1 m/s ran for 10 s. The controller and robot match the timed walks. Rapide outputs body-origin velocities and Newton outputs COM velocities. We transform Rapide velocities using $v_{COM}=v_o+\omega\times Rr_{COM}$. We read alternating Newton buffers after odd and even steps. The script checks finite observations, upright orientation and base height at every step.

The walk archives contain 10,001 frames of signed gap, horizontal slip magnitude, total momentum, total mass and final travel. The time-zero frame is excluded from depth and slip statistics. Depth is the negative part of the smallest gap among all four feet per world-step. Near-ground slip uses the instantaneous sphere-bottom material velocity $v_{COM}+\omega\times(r_{bottom}-r_{COM})$ projected onto the plane. We count each foot with gap at most 0.1 mm, including penetrations. The sensitivity checks use a 0.5 mm cutoff and three consecutive near-ground samples. Different trajectories have different denominators. Static friction and actual normal load cannot be inferred from this mask alone.

For the whole robot $F=(P_{k+1}-P_k)/h-Mg_{vector}$. The output is a 1 ms average in body weights. There are no external forces besides gravity and ground contact. This estimator also includes any integration drift, output rounding and momentum imbalance. Mean vertical load close to body weight follows from a small change in vertical momentum. There is no independent experimental force trace.

## Prescribed ANYmal steps

The [dense reference](../../../tools/driven/contact_reference.py) parses the link inertias and joint frames directly, constructs standing forward kinematics and maps 18 generalized speeds to all 13 COM twists. The base orientation is identity. Hip and knee angles match the standing targets. All initial angular velocities and joint rates are zero. The eight prescribed translations and gaps appear in [one-step.csv](one-step.csv). Each engine starts with fresh solver state for this test. There is no preceding policy trajectory.

With $V_i$ and $W_i$ the COM linear and angular Jacobians, sum $m_iV_i^T V_i + W_i^T R_i I_i R_i^T W_i$ over links. Add $0.06 + h(5 + 150h)$ to each hinge diagonal for rotor inertia and implicit PD. Gravity is a free translation at these starts. The four sphere-bottom Jacobians form $J$. Solve the dense system $M X=J^T$ in FP64 and form $D=JX$. The model uses zero restitution, zero gap allowance and Coulomb friction.

The reference projects all four normal impulses simultaneously onto the nonnegative half-line and tangential impulses onto disks of radius $\mu p_n$, using a step of $0.8/\lambda_{max}(D)$. The stopping criterion is maximum fixed-point change divided by step size below 2e-13. Separate checks enforce nonnegative normal speed with gap bias, complementarity, friction bounds, sliding dissipation and agreement between summed impulse and momentum change. Initializing each normal impulse to 0 and 1 N·s produced component differences below 1e-9 N·s. These are numerical checks for these starts, with no general uniqueness claim.

Primary errors use nominal common gaps. The secondary calculation substitutes each engine's observed initial gaps into the reference normal bias, allowing closure of a positive gap in one step and correcting 20% of any initial overlap. The Jacobian and inertia stay fixed. This quantifies sensitivity to initial geometry alone. Full results include a separate six-touching-state subset. Net impulse is total COM momentum change minus gravity. Velocity RMS uses Euclidean vector differences with equal weights across links and starts. Impulse RMS weights each start equally. A compliant engine is expected to depart from an instantaneous rigid impulse.

## Reproduce

The first two commands use paid RTX PRO 6000 allocations. The last two operate entirely on the saved data with Python, NumPy and Matplotlib.

```sh
uv run --locked --group modal python -m modal run -m tools.modal_contact_accuracy::time_walks
uv run --locked --group modal python -m modal run -m tools.modal_contact_accuracy::run
python3 tools/driven/analyze_contact_accuracy.py .notes/validation/contact-accuracy
python3 tools/driven/plot_contact_accuracy.py .notes/validation/contact-accuracy/accuracy.csv .notes/technical-report/figures/contact-accuracy.png
```

## External reference check

The [Pinocchio check](../../../tools/driven/check_pinocchio.py) loads the eight input rows from the saved fixture. It builds a floating base and 12 revolute joints in Pinocchio 3.8.0 from the same authored inertias, offsets and frame rotations. It uses CRBA and world-aligned frame Jacobians. Only the inputs and physical assumptions are shared with the dense implementation. Each model computes its own contact response. The comparison checks both responses, all 12 impulse components, net impulse and the 13 COM twists. The independent PGS run starts at zero, uses relaxation 0.5, absolute and relative tolerances 1e-14 and a 50,000-iteration limit. The script rejects nonconvergence or differences above 1e-9 in velocities or impulses. The [per-start differences](pinocchio.csv) refer to the reference calculation alone. The engine scores in this report still use the original NumPy reference.

The check ran locally on Apple silicon with Python 3.12. It needs no GPU or changes to the project environment. Use the optional packages below from the repository root.

```sh
uv run --no-project --python 3.12 --with pin==3.8.0 --with numpy==2.3.5 --with scipy==1.18.1 --with cmeel-urdfdom==4.0.1 --with cmeel-tinyxml2==10.0.0 python tools/driven/check_pinocchio.py .notes/validation/contact-accuracy
```
