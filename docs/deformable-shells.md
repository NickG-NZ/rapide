# Cloth and thin shells

`rapide::deformable::ShellSimulator` advances a triangle mesh on the CPU
using double precision. It runs independently of the rigid-body simulator.
Use it to drape a sheet under gravity, drive vertices along prescribed
paths or simulate folds with frictionless self-contact.

| `ShellOptions::solver` | How it solves a step | Self-contact |
|---|---|---|
| `ShellSolver::Newton` (default) | Sparse direct factorization on the free vertices | Yes |
| `ShellSolver::NewtonCG` | Conjugate gradients with block Jacobi or optional multigrid | Yes |
| `ShellSolver::BlockDescent` | Local Newton updates on vertices or patches in color order | No |

All three minimize the same implicit Euler potential for a given set of
forces. Start with direct Newton as a reference. See
[Solving the timestep](deformable-solvers.md) for the linear solvers and
[cloth examples](examples.md#cloth-and-thin-shells) for comparisons and recordings.

| Drop onto a hammock | Wringing | Folding |
|---|---|---|
| [![drop](media/cloth-drop.png)](media/cloth-drop.mp4) | [![twist](media/cloth-twist.png)](media/cloth-twist.mp4) | [![fold](media/cloth-fold.png)](media/cloth-fold.mp4) |

Click a still to compare the same motion with and without self-contact.
These examples use the isotropic material in
[`cloth_record.cpp`](../examples/cloth_record.cpp). The
[Oxford hammock replay](examples.md#oxford-hammock) uses different material
parameters, a finer mesh and an experimental friction model.

## Usage

This C++20 example releases a horizontal sheet held at two corners. The
reported force is the largest imbalance at any free vertex.

```cpp
#include "rapide/deformable/simulator.hpp"
#include <iostream>

int main() {
  using namespace rapide::deformable;
  auto mesh = rectangle_sheet(0.4, 0.3, 8, 6);
  ShellMaterial cloth{0.15, 2000., 500., 2e-5};  // kg/m², μ, λ, D
  ShellOptions options;
  options.contact_distance = 0.003;             // 3 mm activation distance
  ShellSimulator sim(Shell(mesh, cloth), mesh.vertices, options);
  sim.pin(0);
  sim.pin(8);                                   // second corner at y = 0
  for (int k = 0; k < 12; ++k) {
    const auto report = sim.step(1.0 / 120);
    std::cout << report.iterations << " iterations, "
              << report.force_residual << " N\n";
  }
}
```

### Mesh and state

- `TriangleMesh::vertices` is a 3×N matrix in metres, one column per vertex.
  Each triangle is a triple of zero-based indices. Use consistently wound,
  nondegenerate faces with at most two faces per edge. Every vertex must
  belong to a triangle.
- `rectangle_sheet(width, height, nx, ny)` splits each rectangular cell into
  two triangles with alternating diagonals. Index $(i,j)$ is $j(n_x+1)+i$.
  `equilateral_sheet(width, height, spacing)` uses staggered rows and rounds
  the dimensions to whole cells. Both start in the XY plane.
- `Shell` compiles the **rest** geometry and a single material. Each triangle
  contributes a third of its rest mass to each corner. Disconnected pieces in
  one mesh can contact one another. They share the material and air settings.
- The simulator takes a separate matrix of **initial** positions in the same
  vertex order. Use `positions()` and `velocities()` to read the state.
  Velocities start at zero. `set_velocities(v)` accepts a finite 3×N matrix
  in m/s and clears the acceleration history. Gravity defaults to
  `{0, 0, -9.81}` m/s².
- `pin(i)` fixes a vertex where it is. `pin(i, target)` prescribes its position
  at the end of the next solve. The target persists until updated or released
  with `unpin(i)`. During a dynamic step the pin velocity follows its displacement.

Choose the solver, contact mode, multigrid and patch layout **before
construction**. The constructor validates the options and builds the
required topology. Changing `sim.options()` later does not repeat this
setup. You can adjust the step tolerances, iteration budgets and air
parameters between steps.

### Dynamics and static equilibrium

`step(h)` takes a finite, positive timestep in seconds. The default
`ShellOptions::initial_guess` is `InitialGuess::Inertial`, which starts at
$x_n + h v_n$. `Previous` starts at $x_n$. `Adaptive` adds $h^2$ times
the previous acceleration along gravity to the inertial guess, clamping
that component to $[0,\lVert g\rVert]$.
The choice affects convergence and can change the motion under a fixed
iteration budget. The inertial term always uses $x_n + h v_n$.

`solve_static()` starts at the current positions with pin targets applied.
It balances gravity, elasticity and any enabled contact barrier, omitting
inertia, membrane damping and air response. It clears velocities and
acceleration on success. Constrain the sheet enough to remove rigid
motion and start from a feasible shape. For slack cloth a small downward
sag can help the solve find the hanging equilibrium. Static solves apply
new pin targets directly. Use dynamic steps for collision-checked pin motion.

### Reading a solve report

Both calls return a `ShellStepReport`. `sim.report()` gives a reference to
the simulator's latest report.

| Field | Meaning |
|---|---|
| `converged`, `iterations` | Whether a stopping test passed and the number of Newton iterations or block sweeps |
| `update_norm` | Largest proposed Newton displacement before line search or CCD, or largest local update in the last sweep before extrapolation. Dynamic solves divide by $h$ (m/s). Static solves report metres. |
| `force_residual` | Maximum Euclidean norm of the final free-vertex potential gradient (N), excluding pin reactions |
| `elastic_energy` | Stored membrane and hinge energy (J) |
| `contact_pairs`, `min_distance` | Final pairs strictly inside the barrier and minimum distance (m) over all broad-phase candidates. The distance is infinite with no candidates or contact disabled. |
| `projected_iterations` | Direct Newton iterations that retried with projected membrane Hessians |
| `cg_iterations`, `negative_curvature`, `multigrid_builds` | Total CG iterations, CG solves stopped on nonpositive curvature and full hierarchy builds during this solve |
| `chebyshev_restarts` | Rejected extrapolations during block descent |

The default `velocity_tolerance` is $10^{-6}$ m/s for dynamics and
$10^{-6}$ m for statics. By default `require_convergence` is true.
The outer iteration caps are `max_newton_iterations = 100` and
`max_block_iterations = 20000`. Exhausting the budget throws before
positions and velocities change. The report can describe the failed
attempt. With `require_convergence = false` a finite last iterate is accepted
even when `converged` is false. Check the residual as well as the update,
especially for stiff cloth. This switch leaves other errors, such as
unsafe pin motion or a failed direct factorization, in effect.

## 1. A timestep is a minimization

Let $x$ stack the 3D positions of all vertices, $v$ their velocities, $M$ the
lumped vertex masses and $h$ the timestep. Backward (implicit) Euler is

$$
x_{n+1} = x_n + h\,v_{n+1}, \qquad
M\,\frac{v_{n+1} - v_n}{h} = -\nabla E(x_{n+1}) + M g .
$$

Eliminating $v_{n+1}$ shows that $x_{n+1}$ is a stationary point of the
**incremental potential**

$$
\Phi(x) = \sum_i \frac{m_i}{2h^2}\,\lVert x_i - \hat x_i \rVert^2
\;+\; E(x) \;-\; \sum_i m_i\, g\cdot x_i,
\qquad \hat x = x_n + h\,v_n ,
$$

where $\hat x$ is the force-free prediction. The first term acts like a
spring of stiffness $m_i/h^2$ pulling each vertex toward that prediction.
Here $E$ includes stored elastic energy, any enabled contact barrier and
the optional air and membrane damping potentials below. The dynamic terms
use history frozen at the start of the step.
`sim.potential(y)` evaluates the full objective at trial positions $y$
using the prepared data for the current solve.

![Contours of the incremental potential for one particle on a spring](assets/deformable/timestep.svg)

The solver minimizes $\Phi$ over the free vertices with pins at their
targets, then sets $v_{n+1} = (x_{n+1} - x_n)/h$. Folds can give several
local minima. Line search controls the change in $\Phi$ during a solve.
It cannot guarantee a unique fold or stable motion after a truncated solve.
Implicit Euler also introduces numerical damping, particularly in fast
wrinkles. Refine the timestep before attributing decay to the material.

### Optional aerodynamic drag

`ShellOptions::air_drag` models a thin sheet in still air or a uniform
wind. All three response terms default to zero. Changes apply at the next
dynamic step. Static solves ignore airflow. Setting the density to zero
disables all three terms. The default wind is zero and the default density
is 1.2 kg/m³. Inputs must be finite, with nonnegative density, coefficients
and damping rate.

```cpp
rapide::deformable::ShellOptions options;
auto &air = options.air_drag;
air.coefficient = 1.2;          // dimensionless quadratic Cd
air.density = 1.2;              // kg/m³
air.velocity = {2., 0., 0.};    // m/s in world coordinates
air.added_mass_ratio = 0.5;     // added normal inertia / dry mass
air.normal_damping_rate = 2.;   // linear drag / dry mass, 1/s
```

These are illustrative inputs. The last two are effective coefficients
specified at a reference density of 1.2 kg/m³. Both scale with the density
ratio $r = \rho / \rho_{ref}$. They can be used independently of quadratic
pressure. A fitted ratio can absorb errors in mass, geometry, or boundary
conditions and should be checked across different motions.

Freeze each face's area $A$ and unit normal $n$ at the start of the step.
Each corner has dry mass $m$ equal to one third of its triangle's **rest**
area times the areal density. Write $s=n\cdot(v_{n+1}-u)$ for the speed
relative to the wind and $a=n\cdot(v_{n+1}-v_n)/h$ for the acceleration.
For damping rate $b$ and added mass ratio $f$, the corner force is

$$
F = -\left(\frac{\rho C_d A}{6}|s|s + r m b s + r m f a\right)n.
$$

The first two terms dissipate energy relative to the air. The third resists
changes in normal velocity without adding gravitational load. The
[quadratic drag law](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/)
uses the **current** face area. Reversing winding leaves all forces
unchanged. Tangential motion on a flat sheet produces no force.
This local approximation omits shielding by other layers, wakes, fluid
coupling between distant faces and skin friction.

`drag.hpp` adds the following potential per corner to the step.

$$
\frac{h\rho C_d A}{18}|s|^3 + \frac{h r m b}{2}s^2
 + \frac{h^2 r m f}{2}a^2.
$$

The Hessian contribution is a positive semidefinite 3×3 block at each
vertex. Newton, Newton-CG and block descent use these terms in their
derivatives and line searches. The elastic energy in `ShellStepReport`
excludes all three.

## 2. Stretching: the membrane energy

Each triangle stores its rest shape in a 2×2 matrix $D_m$. Its columns
are two rest edges expressed in the triangle's plane. In the current
configuration the same two edges form a 3×2 matrix $D_s$. The
**deformation gradient**

$$
F = D_s D_m^{-1} \qquad (3\times 2)
$$

maps rest-plane directions to their deformed 3D directions. It is constant
over the triangle (a "constant-strain" element).

![Rest triangle and deformed triangle related by F](assets/deformable/membrane.svg)

Rigid motion does not change $F^\mathsf{T}F$, so strain is measured by the
**Green strain**

$$
\varepsilon = \tfrac12\left(F^\mathsf{T} F - I\right) \qquad (2\times 2),
$$

and the isotropic St. Venant–Kirchhoff energy of a triangle with rest area $A$ is

$$
E_\text{membrane} = A\left(\mu\,\lVert\varepsilon\rVert_F^2
+ \tfrac{\lambda}{2}\,(\operatorname{tr}\varepsilon)^2\right).
$$

$\mu$ and $\lambda$ are thickness-integrated Lamé parameters in N/m.
`ShellMaterial::plate(E, nu, t, rho)` derives them from Young's modulus,
Poisson ratio and thickness using plane stress.

$$
\mu = \frac{E\,t}{2(1+\nu)}, \quad
\lambda = \frac{E\,t\,\nu}{1-\nu^2}.
$$

For `plate`, supply $E$ in Pa, $0 \le \nu < 0.5$, $t$ in metres and
volumetric density $\rho$ in kg/m³.
The resulting `area_density` is $\rho t$. To specify cloth directly, set
a positive `area_density` in kg/m² and nonnegative `stretch_mu`,
`stretch_lambda` and `bending_stiffness`. The example above uses
$0.15$ kg/m², $2000$ N/m, $500$ N/m and $2\times10^{-5}$ N·m.

The first Piola–Kirchhoff stress is
$P = F(2\mu\varepsilon + \lambda\operatorname{tr}(\varepsilon) I)$.
The solver distributes $\partial E/\partial D_s = A\,P\,D_m^{-\mathsf T}$
to the three vertices. `membrane_hessian` is the exact 9×9 second derivative.

> **Mesh resolution.** A coarse mesh can appear too stiff in bending because
> a fold also strains the triangles. Try halving the spacing while preserving
> rest geometry, mass and pin locations before tuning $D$. With contact,
> refinement also changes the density of barrier pairs. The
> [Oxford drop comparison](../.notes/benchmarks/hammock-sensitivity.md)
> illustrates how to separate mesh, mass and bending changes.

### Woven materials

An orthotropic membrane can stretch differently along warp and weft and
has an independent in-plane shear modulus. Specify the two uniaxial
stiffnesses and shear in N/m. The dimensionless Poisson ratio $\nu_{12}$
is the negative weft strain divided by the warp strain in a uniaxial warp
test with free transverse edges. The following values are illustrative.

```cpp
using namespace rapide::deformable;
auto mesh = rectangle_sheet(0.5, 0.4, 10, 8);
ShellMaterial fabric{.area_density = 0.15, .bending_stiffness = 2e-5};
fabric.orthotropic = OrthotropicStiffness::from_moduli(
    600., 150., 0.32, 3.);  // warp, weft, nu12, shear
Shell sheet(mesh, fabric, rapide::Vec3::UnitX());
```

When only one stretch response is known, keep the axial stiffness and
Poisson coupling of an isotropic material and replace its shear modulus.
`with_shear_modulus` returns an orthotropic copy and preserves mass,
bending and damping. An already orthotropic input keeps its normal block.

```cpp
ShellMaterial base{0.15, 2000., 500., 2e-5};
Shell woven(mesh, base.with_shear_modulus(120.), rapide::Vec3::UnitX());
```

The third argument to `Shell` is a warp direction in the **rest mesh**.
Supply one vector for the whole sheet or a `std::span<const rapide::Vec3>`
with one vector per triangle in mesh order. The constructor projects each
vector into its triangle plane, normalizes it, and takes the perpendicular
in that plane as the weft. These axes define the rows of $D_m$ and remain
attached to the material as it deforms. Each direction must be finite,
nonzero and have a tangential component larger than $10^{-12}$ times its
length. The shell consumes the directions at construction. Isotropic
materials need no directions.

With $K_1$ and $K_2$ the axial stiffnesses and $G$ the shear modulus, set
$\nu_{21}=\nu_{12}K_2/K_1$ and $d=1-\nu_{12}\nu_{21}$. The normal stiffness
entries are $C_{11}=K_1/d$, $C_{22}=K_2/d$ and $C_{12}=\nu_{12}K_2/d$.
The energy per rest area in the material axes is

$$
W(\varepsilon) = \tfrac12 C_{11}\varepsilon_{11}^2
 + C_{12}\varepsilon_{11}\varepsilon_{22}
 + \tfrac12 C_{22}\varepsilon_{22}^2 + 2G\varepsilon_{12}^2.
$$

You can also set `OrthotropicStiffness{c11, c22, c12, shear}` directly.
The normal block must be positive definite and shear strictly positive.
Leave `stretch_mu` and `stretch_lambda` at zero when setting
`orthotropic` directly. Choosing $C_{11}=C_{22}=2\mu+\lambda$,
$C_{12}=\lambda$ and $G=\mu$ recovers the isotropic law. The hinge model
still uses a single bending stiffness.

### Optional internal damping

`ShellMaterial::membrane_damping_time` sets the ratio of in-plane
viscosity to elastic stiffness, $\tau$ in seconds. It must be finite and
nonnegative and defaults to zero. Set it before building the shell. This
example uses an illustrative 1 ms.

```cpp
rapide::deformable::ShellMaterial sheet{0.15, 2000., 500., 2e-5};
sheet.membrane_damping_time = 0.001;
```

Let $W$ be the selected isotropic or orthotropic strain energy per rest
area. The implicit Kelvin–Voigt model adds the following term to the
incremental potential alongside the ordinary elastic energy.

$$
A_{rest}\,\frac{\tau}{h} W(\varepsilon_{n+1}-\varepsilon_n)
$$

The previous strain comes from the last accepted positions, including
the previous positions of prescribed vertices. All Newton iterations and
block updates use the same history. The stress resists changes in stretch
and shear. Translating or rotating an already strained triangle leaves
its Green strain unchanged, so it adds no viscous force. A fold that
preserves each triangle's shape also has no membrane dissipation.
Bending remains elastic.

The viscous term affects dynamic steps only. `Shell::energy(x)` and
`ShellStepReport::elastic_energy` report stored energy alone. Use
timestep refinement when fitting $\tau$ from a relaxation test, since
implicit Euler also dissipates energy. A wind-relative drag parameter
and this material time describe different mechanisms.

## 3. Bending: the hinge energy

Bending lives on interior edges. Each edge $e$ with its two adjacent
triangles forms a **hinge** stencil $(v_0, v_1, v_2, v_3)$. The edge joins
$v_0$ and $v_1$, and $v_2$ and $v_3$ are the opposite vertices.

![A hinge: two triangles sharing an edge, folded by the dihedral angle](assets/deformable/hinge.svg)

The fold is measured by the signed dihedral angle $\theta$ between the
triangle normals, computed robustly with `atan2`. The energy is

$$
E_\text{bend} = \frac{D}{2}\,(\theta - \theta_0)^2\,\frac{\lvert e\rvert^2}{A_1 + A_2},
$$

where the angle difference is wrapped modulo $2\pi$ to the shortest
rotation. The edge length, areas and rest angle $\theta_0$ come from the
rest mesh, so curved rest shapes are supported. The bending stiffness $D$
has units of N·m. For a plate, $D = E t^3 / [12(1-\nu^2)]$.

**Calibration.** On equilateral meshes wrapped onto a cylinder of curvature
$\kappa$, the measured sum of $(\theta-\theta_0)^2\lvert e\rvert^2/(A_1+A_2)$
per unit rest area approaches $\kappa^2$. This gives the Kirchhoff bending
energy density $D\kappa^2/2$. On spheres the corresponding limit is
$4\kappa^2/3$, equivalent to a bending Poisson ratio of $-1/3$. This discrete
hinge model has one scalar stiffness even for woven materials. Right-triangle
grids have directional bias, so prefer `equilateral_sheet` for bending tests.

The gradient uses the standard closed form for $\partial\theta/\partial x$.
Writing the energy as $k(\theta-\theta_0)^2$ with
$k = D\lvert e\rvert^2 / [2(A_1+A_2)]$, the solver uses the
Gauss–Newton approximation
$2k\,\nabla\theta\,\nabla\theta^\mathsf{T}$, which is always positive
semidefinite.

## 4. Newton's method (reference solver)

At each iteration Newton computes a direction on the free vertices,

$$
H\Delta x = -\nabla\Phi(x), \qquad
H = M/h^2 + H_\text{membrane} + H_\text{bend} + H_\text{air} + H_\text{contact}.
$$

The gradient includes all enabled terms. The membrane Hessian includes
strain damping when active. Bending uses Gauss–Newton, air contributes
positive semidefinite (PSD) diagonal blocks and each contact Hessian is
projected to PSD. The inertia and dynamic terms drop out for static solves.

**Projection on demand.** Compressed triangles can give the membrane
Hessian negative curvature. Direct Newton first factors $H$ with the exact
membrane Hessians using sparse $LDL^\mathsf{T}$. If factorization fails or
a pivot is nonpositive, it retries with each 9×9 membrane Hessian projected
to PSD by clamping negative eigenvalues to zero. A second failure throws.
This preserves useful curvature when the assembled matrix is already
positive definite. [Newton-CG](deformable-solvers.md#4-b-newton-cg)
uses the same unprojected membrane blocks and truncates the linear solve
on nonpositive curvature.

**Line search.** Starting at the CCD-safe fraction (one without contact),
Armijo backtracking halves $\alpha$ until

$$
\Phi(x + \alpha\Delta x) \le \Phi(x) + 10^{-4}\,\alpha\,\nabla\Phi^\mathsf{T}\Delta x .
$$

The search allows up to 40 halvings. If the predicted decrease at unit
step is at most $10^3\,\epsilon_\text{machine}(1+|\Phi|)$, roundoff can
dominate the comparison and the solver takes the CCD-safe step directly.

**Stopping.** When $\max_i\lVert\Delta x_i\rVert/h$ is at most
`velocity_tolerance`, the solver takes the CCD-limited update without
backtracking and reports convergence. This test uses the original
direction so that a tiny line-search fraction cannot mimic convergence.

## 5. Block descent

Block descent holds all but one block of vertices fixed while taking a
local Newton step. With the default `patch_radius = 0`, each block is one
free vertex. Its update solves a 3×3 system,

$$
H_{ii}\delta_i = -\nabla_{x_i}\Phi .
$$

`Shell::vertex_block` gathers the incident triangles and hinges, including
any membrane damping. The simulator adds inertia, gravity and air response.
It tries Cholesky with the exact membrane blocks, retries with projected
blocks if needed and skips the update if both fail. It backtracks on the
local potential for up to 20 halvings.

**Coloring.** A greedy graph coloring over triangle and hinge stencils
ensures that vertices of one color share no element. One sweep visits each
color in turn. Updates of a single color are independent, though the CPU
implementation loops over them sequentially.

![Greedy coloring of a sheet: no two vertices of one color share a triangle or hinge](assets/deformable/coloring.svg)

**Patch updates.** Set `patch_radius` to a positive graph distance in
edge hops to group neighboring vertices. `patch_overlap` adds rings of
neighbors (default zero). Each patch takes up to `patch_newton_iterations`
dense Newton steps per sweep (default one) with pin positions held fixed.
Overlapping patches can update a vertex more than once per sweep. The
patch coloring keeps same-color patches from sharing an element.

**Stopping.** After each sweep the largest local update is tested against
the same scaled tolerance as Newton. Set `force_tolerance` above zero to
also accept a sweep when the maximum free-vertex residual force is at most
that many newtons. This extra test costs a gradient evaluation and is off
by default. It has no effect on either Newton solver.

**Chebyshev acceleration.** Local steps can take many sweeps to remove
smooth, sheet-wide errors. Set `chebyshev_rho` in $(0,1)$ to extrapolate
over the last two iterates. Zero disables acceleration. The first attempt
is on sweep `chebyshev_delay` (default 10), after the stopping test.

$$
\omega_1 = \frac{2}{2-\rho^2}, \qquad
\omega_{k+1} = \frac{4}{4 - \rho^2\,\omega_k}, \qquad
x^{(k+1)} \leftarrow \omega_{k+1}\left(\tilde x^{(k+1)} - x^{(k-1)}\right) + x^{(k-1)},
$$

where $\tilde x^{(k+1)}$ is the result of the plain sweep and $\rho$ is an
estimate of the sweep's convergence rate. If an extrapolated iterate raises
$\Phi$, it is discarded in favor of the plain sweep and the recurrence
restarts. The comparison uses the potential before the sweep.

![Sweeps to convergence against the Chebyshev rho](assets/deformable/chebyshev.svg)

The plot shows a tensioned sheet at a fixed tolerance. A larger $\rho$
can increase the number of restarts. Check several values against the
force residual and wall time on your own mesh. See the
[stability experiments](../.notes/deformable-plan.md#block-descent-stability-2026-12-07)
for the effects of truncating a solve.

## 6. Intersection-free self-contact

Set `contact_distance` above zero when constructing either Newton solver
to enable frictionless point–triangle and edge–edge contact. Zero (the
default) disables contact. Block descent rejects a positive distance.
The implementation in [`contact.hpp`](../rapide/deformable/contact.hpp)
uses an IPC logarithmic barrier and continuous collision detection (CCD).
The barrier acts between nearby surfaces, including different connected
components of the same mesh.

### 6.1 Barrier energy

For each nearby pair with distance $d$, the potential gains

$$
E_\text{contact} = \frac{\kappa}{\hat d^{\,2}} \sum_\text{pairs} b(d^2),
\qquad
b(s) = -(s - \hat s)^2 \ln\frac{s}{\hat s}, \quad \hat s = \hat d^{\,2}.
$$

The pair term vanishes for $d \ge \hat d$, with continuous first and
second derivatives at $\hat d$. It grows without bound as $d$ approaches
zero. `contact_distance` is the activation distance $\hat d$ in metres.
A 3 mm setting allows gaps below 3 mm during contact. The scale
$\kappa$ is `contact_stiffness` (default 100 N/m) **per pair**. Changing
the mesh can change the number of pairs carrying a load.

![The barrier energy grows without bound as distance goes to zero](assets/deformable/barrier.svg)

### 6.2 Distances between primitives

The solver checks **point–triangle** pairs (a vertex against a triangle
that does not contain it) and **edge–edge** pairs (two edges that share
no vertex).

The closest point can lie on different features, and each needs a different
formula. For point–triangle, project the point into the triangle's plane and
check which region it falls in.

![Closest-feature regions of a point against a triangle](assets/deformable/regions.svg)

| Region | Distance used |
|---|---|
| face | point to plane |
| edge | point to the edge's line |
| vertex | point to point |

Edge–edge is classified the same way, from the closest parameters on the two
segments. Interior–interior uses line–line distance. Other cases fall
back to point–line or point–point. Nearly parallel edges use their endpoint
distances.

Each formula is a smooth function of at most 12 coordinates. Its exact
gradient and Hessian come from forward-mode automatic differentiation.
`Jet` carries a value, a 12-vector gradient and a 12×12 Hessian through
ordinary arithmetic. The unscaled barrier derivatives are

$$
\nabla b = b'(s)\,\nabla s, \qquad
\nabla^2 b = b''(s)\,\nabla s\,\nabla s^\mathsf{T} + b'(s)\,\nabla^2 s ,
$$

and both derivatives are scaled by $\kappa/\hat d^2$. The solver projects
the 12×12 Hessian to PSD before assembly.

### 6.3 Never step through: continuous collision detection

A Newton step $\Delta x$ is a straight-line motion. If it is long enough, a
vertex could jump over a triangle in a single step, landing on the far side
where the barrier is finite again. To prevent this, every step is limited to
a conservative fraction $\alpha \in [0, 1]$ of the proposed motion.

**Additive CCD** (Li et al. 2021) computes this fraction conservatively for
each pair. First subtract the pair's common motion and bound the remaining
relative displacement by $L$. Then advance in increments of $0.9\,d/L$, where
$d$ is the current distance. An increment of that size cannot close the gap,
because no point of the pair moves farther than $d$ relative to the other.
Stop when the distance would fall below 10% of the starting gap.

![Additive CCD advances safely toward a triangle and stops short](assets/deformable/ccd.svg)

The step fraction for the whole mesh is the minimum over all pairs whose
swept boxes overlap. This fraction bounds the subsequent line search.

### 6.4 Finding nearby pairs

A uniform hash grid holds the bounding boxes of triangles and edges.
For barrier evaluations the boxes expand by $\hat d$ on each side and
the cell size is the mean edge length plus $2\hat d$. For CCD the boxes
span the motion from $x$ to $x + \Delta x$ with zero extra margin.
Vertex–triangle and edge–edge queries exclude pairs that share a vertex.

**Large trial motions.** The grid covers the full proposed direction
before CCD or backtracking shortens it. A large Newton-CG direction can
therefore consume substantial memory even on a small mesh. Start with
direct Newton for folds with moving pins. If Newton-CG uses too much
memory, try a smaller timestep or the
[multigrid preconditioner](deformable-solvers.md#5-the-multigrid-preconditioner).
Check the resulting motion and residuals again.

### 6.5 The timestep with contact

Start with a separated mesh. The constructor checks for edge crossings
through triangle interiors using `count_self_intersections`. This check
can miss coplanar overlaps or touching boundaries.

1. Freeze strain history and air data at $x_n$ and form $\hat x$.
2. Move pins to their targets with free vertices fixed. Reject the step
   if CCD limits that motion. Smaller increments can help when pins move
   rapidly.
3. Advance free vertices toward the chosen initial guess by a CCD-safe
   fraction. Keep the pins fixed during the solve.
4. At each Newton iteration evaluate the barrier at the current positions,
   assemble the system, solve for a direction and limit it by CCD. Apply
   the stopping and line-search rules in §4.
5. On acceptance update positions and velocities once. CCD checks the
   sequence of solver motions. Straight interpolation between recorded
   frames can follow a different path.

## 7. Validation

After a [Release build](development.md#building), run the two shell test
suites from the repository root.

```bash
uv run --locked ctest --preset conan-release -R '^deformable(_contact)?$' --output-on-failure
```

- [Shell tests](../test/test_deformable.cpp) check element derivatives,
  invariance, plate bending, warp and weft orientation, independent shear,
  membrane relaxation and air response. They also compare the solvers on
  a tensioned sheet and check assembly and multigrid reuse.
- [Contact tests](../test/test_deformable_contact.cpp) cover distance
  derivatives, barrier support, CCD and broad-phase coverage. A folding
  test counts crossings with contact enabled and disabled.
- [GAUGE replay](examples.md#measured-cloth-motion) compares predicted
  free-marker positions with measured motion. Marker errors include the
  effects of material choices, attachment geometry and discretization.
  The solver's force residual measures how well the discrete equations
  were solved.

To regenerate the diagrams, run
`uv run --with matplotlib --with numpy python tools/docs/deformable_figures.py`.

## References

- Baraff and Witkin, *Large Steps in Cloth Simulation*, SIGGRAPH 1998.
- Grinspun et al., *Discrete Shells*, SCA 2003.
- Bridson et al., *Simulation of Clothing with Folds and Wrinkles*, SCA 2003.
- Wang, *A Chebyshev Semi-Iterative Approach for Accelerating Projective and
  Position-Based Dynamics*, SIGGRAPH Asia 2015.
- Li et al., *Incremental Potential Contact*, SIGGRAPH 2020.
- Li et al., *Codimensional Incremental Potential Contact* (additive CCD),
  SIGGRAPH 2021.
- Chen et al., *Vertex Block Descent*, SIGGRAPH 2024.
