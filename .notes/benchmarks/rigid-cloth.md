# Coupling rigid bodies and cloth in Rapide

19 December 2026 · CPU research branch based on `9c22ece` · [Code and measurements](../validation/rigid-cloth/)

**Start with full-surface contact and a small, tightly coupled reference solver.**
A sphere can overlap a coarse sheet by nearly 8 mm while every vertex is
within 0.08 mm of satisfying its contact constraint. On the same mesh,
switching only the contact geometry in our reference reduced this overlap
to 0.084 mm. A barrier and swept check kept the sphere outside the sheet
throughout the test. A tuned Steel + VBD proxy recovered almost the same
ball trajectory. This leaves little evidence for replacing an existing
solver on the basis of rebound speed alone.

The more interesting test for Rapide is whether a **jointed gripper** can
hold and slide a thin sheet with predictable reaction forces, slip and
clearance while its rigid joints remain accurate. That requires torque,
friction and multiple simultaneous contacts. This experiment isolates
one ingredient, a two-way normal impact. All code lives under
`.notes/validation`. No production stepping path changed.

![Height of the sphere and signed clearance over 250 ms for two Steel couplings and the Rapide prototype](../validation/rigid-cloth/impact.png)

## What already exists

| Approach | What to borrow or compare |
|---|---|
| [Steel](https://steel.skild.ai/guides/coupling/) and [Newton coupling](https://newton-physics.github.io/newton/stable/concepts/coupling.html) | Steel advances the rigid system. With a proxy the deformable solver sees a copy and feeds a reaction back. [Staggered and lagged updates](https://steel.skild.ai/tutorials/coupling-xpbd/) have different feedback timing. Newton also has an experimental ADMM interface that iterates between owners. Test both before attributing an error to partitioning. |
| [Newton VBD](https://newton-physics.github.io/newton/stable/solvers/vbd.html) | Already solves rigid bodies, joints and deformables together using implicit block updates. Rigid joints use a compliant augmented Lagrangian. The [collision pipeline](https://newton-physics.github.io/newton/stable/concepts/collisions.html) and contact settings matter as much as which solver is selected. |
| [STARK](https://github.com/InteractiveComputerGraphics/stark) and its [ICRA paper](https://animation.rwth-aachen.de/publication/0588/) | Closest strong-coupling precedent for rigid mechanisms, shells, elastic solids and frictional barrier contact. An important independent baseline for a follow-up with torque. |
| [C-IPC](https://ipc-sim.github.io/C-IPC/) and [rigid IPC](https://ipc-sim.github.io/rigid-ipc/) | Use thickness offsets and conservative advancement. Rotation makes the contact trajectory curved, so a linear sweep of an end-effector's endpoints is insufficient. |
| [Han, Masterjohn and Castro](https://arxiv.org/abs/2303.08912) | A convex frictional formulation couples compliant contact to corotational FEM. Condensing the interior response to the contact interface is attractive when only a few nodes touch a robot. |
| [MuJoCo flex](https://mujoco.readthedocs.io/en/stable/XMLreference.html#flexcomp) and [StiffGIPC](https://arxiv.org/abs/2411.06224) | Flex offers a robotics baseline with 2D and 3D elements. StiffGIPC is useful for GPU assembly and preconditioning ideas. Its stiff affine representation has different degrees of freedom from a rigid mechanism. |

Only the Rapide prototype and the [pinned Newton build](https://github.com/newton-physics/newton/tree/31c3d9bbfee3068c5315f74d7f3b11084db5fd22)
including Steel were run here. Strong coupling itself is established.
Rapide's opportunity is the combination of measured cloth mechanics,
finite thickness and rigid bilateral constraints with independently
checked residuals, at a cost suitable for robotics.

## A controlled impact

A 100 g sphere of radius 70 mm moves straight down at 1 m/s. The center
starts 91 mm above a horizontal 400 × 400 mm sheet. We use a 1 mm cloth
offset, so the initial clearance is 20 mm. The entire rim is pinned.
The sphere is dynamic, and the sheet pushes back. Gravity, air, material
damping, restitution impulses and friction are absent. We simulate 250 ms.
This synthetic problem differs from the [Oxford funnel](gauge-drop.md),
which uses a free textile, a board and a much heavier ball. There is no
experimental ground truth for this impact.

All main comparisons use the same alternating triangle grid, 0.9 kg/m²
lumped by triangle area, and one 300 N/m extension spring per unique mesh
edge, with no bending. This keeps the material model available to XPBD,
VBD and the prototype. An 8 × 8 **cell** grid puts a vertex under the
sphere. A 9 × 9 grid puts a shared diagonal there, with 100 vertices,
64 free vertices and 162 faces. Changing the grid also changes the
discrete mechanics, so the cleanest comparisons keep the mesh fixed.
The separate `shell` run replaces springs with Rapide's orthotropic shell
using the [Oxford inputs](gauge-shear.md) (1.76818 kg/m², E and G both
2904.55425 N/m, Poisson ratio 0.3, bending rigidity 4.77659e−5 N m).
It checks that the algorithm works with the actual material implementation.

### How the prototype works

[impact.cpp](../validation/rigid-cloth/impact.cpp) solves simultaneously
for all free vertex positions and three translations of the ball.
A frictionless normal passes through the sphere center, making its rotation
irrelevant here. The backward Euler objective for step size h is

```text
sum_i m_i / (2 h²) |x_i − x_i_old − h v_i_old|² + U_sheet(x) + U_contact(x).
```

We assemble mixed ball–sheet Hessian blocks, solve with sparse LDLT,
retry a non-positive factorization with projected curvature and backtrack
on energy. The accepted free force residual must be below 1e−7 N in every
component. Pins are eliminated. No separate post-impact impulse is applied.
The three contact options isolate geometry from the force law.

* `node` uses a 20 kN/m unilateral quadratic penalty at each vertex.
* `triangle` uses that penalty at the closest point of each triangle,
  including edges and vertices. The reaction distributes to the vertices
  through the gradient of Rapide's point–triangle distance.
* `surface` and `shell` use that geometry with the log barrier
  −k(g−d)² log(g/d) for radial clearance 0 < g < d, d = 0.5 mm, k = 20 kN/m.
  A conservative sweep checks the predictor, line-search moves and the
  final straight timestep. For any barycentric point, the maximum relative
  vertex displacement bounds radial closure. Advance by 90% of the safe
  distance and reject uncertain segments after 256 iterations or at a
  gap of 1e−12 m. This covers the translating sphere and piecewise-linear
  sheet motion in this experiment.

The barrier creates a small positive stand-off. Summing one term per
triangle can count a shared feature more than once and changes effective
stiffness with tessellation. All triangles are scanned, sparse structures
are rebuilt, and there is no cloth self-contact. This is a reference for
the specified discrete model, without general-purpose rigid CCD, contact
manifolds, articulated dynamics or a CUDA implementation.

### What we measured

[score.py](../validation/rigid-cloth/score.py) recomputes distances from
saved states using plane projections and clamped edges, independently of
all solvers. Gap is minimum center-to-triangle distance minus 71 mm. A
negative gap is overlap with the offset surface. Depth is 71 mm minus
minimum center height above the original plane. Both are sampled at step
boundaries. Only the guarded prototype also checks the intervening sweep.
Final vertical velocity is measured at 250 ms, positive upward. It can
include ongoing contact and should not be interpreted as restitution.

**9 × 9 cells, 960 Hz.** Newton uses 10 inner iterations unless indicated.
Nominal contact stiffness is 20 kN/m where applicable. The 2 kN/m variants
were tried after observing sensitivity at 20 kN/m. The methods use
different contact laws, so identical numerical settings need not deliver
equal compliance.

| Solver and geometry | Min gap, mm | Max depth, mm | Final vertical speed, m/s |
|---|---:|---:|---:|
| Rapide vertex penalty | −7.922 | 54.76 | 0.7414 |
| Newton VBD, vertices | −7.922 | 54.76 | 0.7413 |
| Newton XPBD, vertices | −7.891 | 54.76 | 0.7407 |
| Steel + XPBD, staggered, vertices | −8.383 | 54.76 | 0.7407 |
| Steel + VBD, staggered, vertices | −8.408 | 54.76 | 0.7414 |
| Steel + VBD, lagged, vertices | −7.932 | 55.07 | 0.7627 |
| Steel + VBD, scaled ADMM, vertices | −8.258 | 54.83 | 0.7416 |
| Steel + VBD, staggered, surface, 2 kN/m | −0.887 | 47.53 | 0.7383 |
| Steel + VBD, lagged, surface, 2 kN/m | −0.513 | 47.85 | 0.7594 |
| Newton VBD, surface, 2 kN/m | −0.488 | 47.53 | 0.7383 |
| Newton VBD, surface + DAT, 2 kN/m | −0.422 | 47.56 | 0.7399 |
| Rapide triangle penalty | −0.084 | 47.24 | 0.7372 |
| Rapide guarded surface | +0.388 | 46.77 | 0.7374 |
| Rapide guarded Oxford shell, different material | +0.352 | 23.72 | 0.5826 |

**Geometry dominates the large overlap.** On the initially flat 9-cell
mesh, the nearest vertex is displaced horizontally by √2 × 200/9 mm.
A vertex test first detects the ball 71 − √(71² − 2(200/9)²) = 7.33 mm
late. During the simulation VBD's worst vertex overlap is only 0.071 mm,
while the triangle overlap reaches 7.922 mm. Raising VBD from 10 to 40
iterations leaves this value unchanged to three decimals. Rapide's
vertex penalty gives 4.37 mm overlap on 8 cells and still 2.47 and
2.21 mm on 16 and 17 cells. The guarded runs stay separated on all four.

**The interface can still matter for force estimates.** With staggered
and lagged Steel + VBD at 2 kN/m, the final speed changes by 0.021 m/s
on the same surface model. As a diagnostic we subtract h times the
end-of-step vertical spring force from the change in total vertical
momentum of the free system. At 960 Hz the maximum absolute defect is
0.00214 N s for both surface proxy runs, 4.91e−7 N s for standalone
surface VBD and 7.74e−15 N s for the guarded spring reference. The
initial momentum magnitude is 0.1 N s. This diagnostic assumes backward
Euler support timing. A delayed impulse or a different integration rule
can produce a transient defect even when long-term momentum is correct.

## Sensitivity and failures

[All 170 cases](../validation/rigid-cloth/metrics.csv) include 44 Rapide
runs, 112 standalone or proxy Newton runs and 14 ADMM runs, of which
four are contact-buffer diagnostics. A status of `ok` means a complete
finite trajectory inside the 1 m coordinate limit. It does **not** imply
a physically credible result. Seven XPBD cases stopped early, all six
240 Hz combinations and lagged Steel + XPBD on 9 cells at 480 Hz.
At 480 Hz standalone XPBD on that grid finished but reached 442 times
the initial energy. We track ball and sheet kinetic energy plus spring
stretch, excluding contact energy. Exceeding the initial 0.05 J by that
much is a clear failure even with that omission. The spring energy
diagnostic does not apply to `shell`.

* **VBD surface settings.** At 20 kN/m on 9 cells, 960 Hz, standalone
  surface VBD reached 4.90 times the initial energy, 10.73 mm overlap
  and 1.038 m/s final speed. At 40 iterations the energy ratio was 5.16.
  Enabling Divide and Truncate (DAT) at 10 iterations reduced overlap to
  1.00 mm but left the ball nearly stationary at 0.004 m/s. The log
  option with DAT gave 0.400 m/s. At 2 kN/m all three gave 0.738–0.740
  m/s and at most 0.49 mm overlap. These are specific parameter trials.
  The lower stiffness was selected after inspecting the first results.
* **ADMM wiring.** ADMM builds its own inter-solver contacts. In the
  initial `vbd-admm` and `vbd-admm-damped` runs I also passed a global
  buffer into the subsolvers. At step 17 on 9 cells the sheet moved about
  51 mm before geometric impact. Removing that buffer eliminated the jump.
  The four original runs are retained for diagnosis and excluded from
  solver comparisons. Proxy runs use a private collision pipeline too.
* **ADMM tuning.** With only internal detection, 5 iterations and default
  ρ = 1 (`vbd-admm-private`), the sphere still went through the 9-cell
  sheet. The [force update](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/_src/solvers/coupled/admm_utils.py)
  multiplies a velocity difference by reduced mass and ρ. Scaling ρ with
  1/h therefore makes sense for an impulse over h. At ρ = 0.5/h,
  Baumgarte factor 0.2 and 5 iterations (`vbd-admm-scaled`), both grids
  caught the sphere. Varying ρ alone (`vbd-admm-rho`) gave 8.47 mm
  overlap and 0.742 m/s on 9 cells. Varying only the Baumgarte factor
  (`vbd-admm-bias`) gave 27.37 mm overlap, 0.901 m/s and peak energy
  22% above the starting value. The separate `vbd-admm-proximal` trial with ρ = 1/h, γ = 1, factor 0.2 and 10
  iterations injected energy. No general stability boundary follows.

**Time resolution still changes apparent damping.** On 9 cells the
guarded sphere's final upward speed in m/s was

| Sheet | 240 Hz | 480 Hz | 960 Hz | 1,920 Hz | 3,840 Hz |
|---|---:|---:|---:|---:|---:|
| Springs | 0.624 | 0.690 | 0.737 | 0.770 | 0.792 |
| Oxford shell | 0.434 | 0.515 | 0.583 | 0.632 | 0.666 |

Even the last doubling changes the shell speed by 0.034 m/s. Numerical
dissipation is large enough to contaminate identification of physical
damping. Measure timestep and mesh convergence before fitting rebound.

## CPU step cost

[Serial trials](../validation/rigid-cloth/timing.csv) on macOS arm64,
9 cells, 960 Hz, 240 steps per trial. Each path ran one full warmup and
three measured trajectories in shuffled order, seed 43. We measure the
mean wall time per step within each trajectory and report the median and
range across trials. Timings include collision, dynamics and host dispatch.
They exclude initialization, compilation, history copying and file I/O.

| Method | Median ms/step | Trial range, ms |
|---|---:|---:|
| Rapide vertex penalty | 0.466 | 0.466–0.467 |
| Rapide triangle penalty | 0.543 | 0.542–0.544 |
| Rapide guarded surface | 0.616 | 0.614–0.839 |
| Rapide guarded Oxford shell | 2.998 | 2.982–3.164 |
| Newton XPBD | 3.804 | 3.265–3.825 |
| Newton VBD | 4.432 | 4.404–4.501 |
| Newton VBD surface, 2 kN/m | 4.655 | 4.631–5.976 |
| Newton VBD surface + DAT, 2 kN/m | 6.427 | 6.316–6.441 |
| Steel + XPBD, staggered | 5.997 | 5.727–6.026 |
| Steel + VBD, staggered | 8.384 | 8.228–8.579 |
| Steel + VBD, staggered surface, 2 kN/m | 8.553 | 8.539–8.557 |
| Steel + VBD, scaled ADMM | 16.402 | 16.332–18.728 |

In this C++ prototype the triangle penalty cost about 16% more than
the vertex penalty. Adding the barrier and sweeps cost a further 13%
over triangle contact. Changing from springs to the shell had a much
larger cost. At 960 Hz the per-step real-time budget is 1.042 ms.

Newton ran through Python and Warp CPU launches with one small scene,
while Rapide used native C++ and Eigen. CPU dispatch, floating-point
precision, solver tolerances and contact laws differ. These times cannot
establish a solver speedup or predict batched GPU performance. Host
conditions also varied. An [earlier timing pass](../validation/rigid-cloth/timing-initial.csv)
with redundant outer collision work on proxy runs gave 1.029 ms for the
guarded C++ spring case and 6.394 ms for the shell. Both are substantially
slower even on code paths unaffected by that extra work. Use within-run
comparisons and remeasure on a controlled host before budgeting.

## Where to take Rapide

1. **Reference with torque.** Extend the small CPU problem to a hinged
   bar with a spherical tip offset from its center of mass. Measure the
   hinge reaction, tip moment, support impulse, minimum gap and joint
   residual against a one-angle reference and a timestep sweep. Rotate
   through a grazing contact whose endpoints are clear. Check the curved
   trajectory and exercise redundant joint rows. Retain the existing
   sphere and centered-vertex controls.
2. **One constrained update.** Combine six-dimensional rigid increments
   and cloth positions with bilateral Lagrange multipliers. Differentiate
   each gap with respect to both sides. The rigid derivative includes the
   moment arm, while the cloth receives the opposite barycentric impulse.
   Reuse [joint responses](../../rapide/maximal/backend.hpp) and
   [contact Jacobians](../../rapide/maximal/contact.hpp) alongside the
   [shell assembler](../../rapide/deformable/assembly.hpp) and
   [line search](../../rapide/deformable/simulator.hpp). Validate all
   original joint rows, including dependent ones. Recheck clearance after
   any projection, then commit both states together. Do not let a second
   contact solver apply the same reaction.
3. **Reduce the solve if profiling warrants it.** For a fixed
   linearization in common displacement and force units, the normal
   compliance at the interface is
   `Jr Pr Jrᵀ + Jc Hc⁻¹ Jcᵀ`, where Pr is the rigid response projected
   through the bilateral constraints and Hc is the cloth tangent with
   inertia. This is the response before adding contact curvature.
   Apply it through solves, without explicitly inverting the matrices.
   Compare against the full constrained system. Cache fixed sparsity,
   cull swept triangle candidates and account for duplicated shared
   features before considering GPU assembly.
4. **Test friction on a real manipulation task.** Pinch a strip between
   two instrumented jaws, vary normal load and pull speed, then release.
   Compare force versus displacement, slip onset, steady pull force and
   residual deformation at matched resolution and accuracy. Use the
   tuned full-surface VBD and Steel proxy cases as controls, plus STARK
   where possible. A physical pull test or independent measurements
   are needed to decide which prediction is more accurate. Include
   self-contact before moving to folded cloth.

## Reproduction

From the worktree root, use Apple Clang 17 with Eigen headers, Python
3.12.10, NumPy 2.5.5, Warp 1.20.0 and Newton 1.9.0.dev0 at
`31c3d9bbfee3068c5315f74d7f3b11084db5fd22` including Steel. The plot uses
Pillow and Arial or DejaVu Sans. Set `EIGEN_INCLUDE` to the directory
containing `Eigen/Core`.

```sh
set -e
src=.notes/validation/rigid-cloth
out=build/rigid-cloth
mkdir -p "$out"
export WARP_CACHE_PATH="$PWD/$out/warp"
c++ -I. -isystem "$EIGEN_INCLUDE" -std=c++20 -DNDEBUG -O3 -Wall -Wextra \
    "$src/impact.cpp" -o "$out/impact"
python "$src/rapide_runs.py"
python "$src/newton_runs.py" vbd xpbd vbd-staggered xpbd-staggered \
    vbd-lagged xpbd-lagged vbd-surface vbd-dat vbd-log --hz 240 480 960 1920
python "$src/newton_runs.py" vbd-surface vbd-dat vbd-log --soft --hz 240 480 960 1920
python "$src/newton_runs.py" vbd vbd-surface vbd-dat vbd-log --iterations 40
python "$src/newton_runs.py" vbd-surface-staggered vbd-surface-lagged
python "$src/newton_runs.py" vbd-surface-staggered vbd-surface-lagged --soft
python "$src/newton_runs.py" vbd-admm vbd-admm-damped vbd-admm-private \
    vbd-admm-rho vbd-admm-bias vbd-admm-scaled vbd-admm-proximal
python "$src/timing.py"
python "$src/score.py"
python "$src/plot.py"
```

[rapide_runs.py](../validation/rigid-cloth/rapide_runs.py) first runs
directional finite differences of contact gradients and Hessians, net
force and torque checks, and a swept crossing with clear endpoints. All
44 [reference runs](../validation/rigid-cloth/convergence.csv) completed.
Worst accepted residual was 9.993e−8 N or less and internal force imbalance
was below 1.1e−14 N. Use the serial timing file for cost, since the
accuracy sweep ran alongside other jobs.

[newton_runs.py](../validation/rigid-cloth/newton_runs.py) uses a 10 mm
query margin on the explicit collision pipelines, zero friction and
contact damping, one proxy pass, and no CPU tile solve. ADMM owns a
separate internal contact pipeline. The CSV iteration field refers to
the inner Newton Physics solver, with 0 denoting residual-based Rapide
iterations. Raw step histories are generated under `build/rigid-cloth`.
The per-run metrics, convergence results, serial timings and figure are
tracked here.
