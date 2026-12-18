# Maximal-coordinate throughput at 4,096 worlds

2026-12-18. One L4 per run. Two separate tests cover a tilted closed four-bar
without collisions and a falling box on a two-triangle floor including collision.
The box uses one explicit pair per world, without automatic pair discovery.
A result here cannot predict a humanoid or 20-task throughput ratio.

See the [follow-up measurements](../performance.md) for the faster direct
solver, shared assembly and contact warm starts. The tables below preserve
the PCG and cold contact baselines.

## Results

Median world-steps/s over three trials at 4,096 worlds, synchronized per step.
The joint and box rows have different timesteps and different work per step.
These are local experiments, independent of Skild's published results.

| Workload | Rapide before | Rapide after | Change | Steel 0.4.0 | Steel / Rapide |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four-bar, 1 ms | 1,572,248 | 1,655,509 | 1.05× | 24,199,802 | 14.62× |
| Box, 5 ms, friction 0 | 74,579 | 433,866 | 5.82× | No passing run | — |
| Box, 5 ms, friction 0.6 | 25,896 | 142,062 | 5.49× | 3,195,097 | 22.49× |

The four-bar baseline uses the earlier L4 PCG measurement. It predates the
independent angle check. Its CPU parity error was within 1.24e-9. The contact
baseline was rerun for this comparison. Runs used separate cloud instances of
the same GPU model. A small timing difference such as the PCG change needs
confirmation in an interleaved test. No peak memory or maximum batch was
measured here.

- The new four-bar took 2.474 ms per batch vs Steel's 0.169 ms. Steel's
  largest final closure gap was 0.915 µm and angle error was 3.60e-6 rad or
  less. Rapide passed the same thresholds and its CPU parity check (largest
  state error 1.24e-9). The default eigen solver is still available and took
  46.89 ms per step. Use `JointSolver::PCG` for the fast joint configuration.
- With friction the optimized box took 28.83 ms per batch vs 1.282 ms for
  Steel at 12 iterations. Steel also passed at 32 iterations (2.217M/s).
  Both pipelines reported seven contacts per box on average on the final step.
  Rapide's largest final vertical speed was 4.58e-8 m/s or less, compared
  with 1.29e-5 m/s or less for Steel at 12 iterations. Steel had the smaller
  final height error (under 0.4 µm vs under 9.83 µm with Rapide's 10 µm slop).
- Without friction Rapide took 9.44 ms per batch. Steel reached 3.571M/s
  and 2.699M/s at 12 and 32 iterations respectively, but the largest final
  vertical speed in each trial was 0.356–0.545 mm/s. All six trials exceeded
  the existing 0.2 mm/s limit. Other Steel configurations may pass.
- The intermediate warp implementation reached 217,847 and 60,310 steps/s
  without and with friction. It used division per pivot and zero initialization.
  The final run also uses reciprocal multiplication and enables the optional
  sticking predictor. Their individual contributions were not isolated.
  The predictor can cost extra if contacts slide. The final frictional step
  still averaged 243 ADMM iterations vs 238 before. These are final-step
  diagnostics only. Every Rapide contact trial passed the physics checks.

### Raw results

- [Baseline contacts](../validation/steel-l4/baseline/contact-benchmark.csv)
  and [intermediate warp solve](../validation/steel-l4/warp/contact-benchmark.csv)
- [Final contacts](../validation/steel-l4/optimized/contact-benchmark.csv),
  [four-bar](../validation/steel-l4/joints/benchmark.csv),
  [CUDA tests](../validation/steel-l4/optimized/cuda.txt) and
  [packing tests](../validation/steel-l4/joints/packing.txt)
- [Steel 0.4.0 contacts](../validation/steel-l4/steel/steel.csv) and
  [direct loop solve](../validation/steel-l4/steel/four-bar.csv)

## Where to spend the next profiling pass

1. Target the joint system as a whole. The instrumented Rapide iteration
   and fallback stage takes 1.635 ms, but row and matrix assembly alone take
   0.347 and 0.425 ms. Even a free linear solve would miss 0.169 ms. For the
   replicated mechanism, precompute the joint/body sparsity pattern once,
   reuse body predictions and fuse assembly and solve. Test a block-sparse
   factorization of the maximal velocity and impulse equations, handling
   dependent hinge rows explicitly and retaining the physical residual check.
   The link poses and twists can remain independent throughout.
2. Profile the ADMM loop on moving and resting manifolds. Solve and integration
   still take 99.25% of the frictional step. Try persistent impulse guesses
   matched by feature and a matrix-free projected contact sweep applying
   impulses directly to both body twists. Validate contact residuals, slip,
   energy and penetration before comparing throughput. The dense solver's
   32 joint and 128 total row limits also rule out many larger robots.
3. Measure equal hardware at 4,096 and sweep larger counts. Include an
   articulated landing with both loops and contacts. Add a separate 60 Hz
   graph-replay test with accuracy targets over the whole trajectory. First
   match scene, duration and collision cadence, then tune substeps. Track
   GPU memory and saturation along with the fastest qualifying result.

## What to measure

- [Skild's original measurement notes](https://skild.ai/blogs/steel) use
  simulation throughput on one RTX PRO 6000 Blackwell. Single-task timing
  synchronizes each physics step and excludes observations, rewards and resets.
  Its 3.8× over PhysX is the geometric mean of ratios of independently measured
  peaks across 20 tasks. In its heterogeneous suite one environment step is
  5 ms of physics. The 20-task 3.90M steps/s result is at 245,760 worlds.
  At 61,440 worlds Steel reported 3.61M steps/s and about 11 GiB.
- [Loops of Steel](https://skild.ai/blogs/loops-of-steel) uses 1/60 s frames
  with potentially different substep counts for each solver. It averages CUDA
  graph frame times over three runs and takes the highest world-frames/s among
  batch sizes that meet the scene's accuracy targets. This rewards integrators
  that can take larger steps. Check closure drift, trajectory error,
  penetration and impact energy where applicable.
- For Rapide, lead with the median **4,096 × measured steps / elapsed seconds**
  across three trials and batch ms/step. Also report step size, simulated
  seconds per wall second, peak memory, and the largest passing batch when
  sweeping. Separate fixed-batch scores from best-batch scores. Keep pure
  solver microbenchmarks separate from collision-inclusive rollouts.

## Box on a mesh

The [existing protocol](gpu-contacts.md) uses 20 warmup steps and 200 timed
steps at 5 ms, three fresh starts, a 1 kg unit cube with initial horizontal
speed 0.2 m/s, 17 drop heights and friction 0 or 0.6. Each step returns to
the host. Construction, compilation, setup and final downloads are untimed.
The final box must be within 0.3 mm of resting height, with normal speed
below 0.2 mm/s and horizontal speed within 0.2 mm/s of the target.
Those final checks do not establish parity during impact.

- Rapide before and after uses the same FP64 maximal dynamics and ADMM
  tolerances (1e-7), FP32 Newton geometry and explicit mesh pair. The
  benchmark checks convergence on every step. It includes three synchronization
  points, at pose export, contact packing and step commit.
- The [Steel reference](../../examples/newton_contacts/steel_benchmark.py)
  uses the [Steel 0.4.0 release pin](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
  for skild-ai/newton (4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b) and Warp
  1.20.0. Rapide's geometry stays on Newton 31c3d9bbf from uv.lock. A
  [preliminary box run](../validation/steel-l4/preliminary/steel.csv) with
  the latter solver is excluded from the comparison. Steel 0.4.0 uses
  matching geometry, gravity, inertia, start states and wall timing, FP32
  dynamics, Newton's explicit collision pipeline with reduction disabled,
  96 free-body rows per world, and 12 or 32 fixed PGS iterations. It replays
  one captured CUDA graph and synchronizes once per step. Constraint overflow
  and the common final checks are recorded per trial. Contact generation,
  bias, friction and stopping criteria differ. Neither solver sleeps.

## Tilted four-bar

Both runs use the three moving links in [four_bar.hpp](../../examples/models/four_bar.hpp),
a fixed mount rotated by the exponential map of (0.7, −0.2, 0.3), gravity,
129 initial angles and 129 constant crank torques repeated across 4,096
worlds. Ten warmup steps precede a reset and 50 measured 1 ms steps.
Both synchronize each step. Use stepping time alone for both. The existing
Rapide joint CSV includes transfer time in its throughput column, so use
204,800,000 divided by the median `wall_ms` for the 4,096-world score.

Rapide uses the 20 maximal-coordinate bilateral rows (rank 17) with PCG
and eigen fallback. Steel uses three tree hinges and one out-of-tree hinge,
`closure_direct_factor="sparse"`, one direct solve, epsilon 1e-4, and
kinematics reuse requested. Steel captures each step in a CUDA graph.
Neither run includes collision. The common final checks are a closure gap
below 0.1 mm at the follower base and crank-angle error below 1e-4 rad
against an independent symplectic Euler integration of the single-DOF
parallelogram. These are our thresholds, separate from Skild's tier H.

The reference uses effective inertia 8/3 (two unit rods about their ends
and a translating 2 kg coupler). With gravity in the mount frame, its torque
is the drive torque plus 3 times the projection of gravity along the crank
tangent. A local FP64 CPU maximal run over all 129 starting conditions gave
a maximum closure gap of 4.89e-8 m and angle error of 3.87e-10 rad or less.
Rapide also compares all GPU body states with the CPU maximal solver to 1e-8.

## Reproduction

The first two commands run the native benchmarks. The third runs Steel
in an isolated Python environment. All three use billed Modal L4 compute.
The native contact baseline is e37ca97. The earlier joint baseline is
[the original PCG run](gpu-pcg-l4.csv).

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --benchmark --output-dir build/modal-contacts
uv run --locked --group modal modal run tools/modal_cuda.py --benchmark --output-dir build/modal-joints
uv run --locked --group modal modal run tools/modal_steel.py
```
