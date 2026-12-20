# Solving the timestep with Newton and Newton-CG

Both Newton solvers in [`ShellSimulator`](../rapide/deformable/simulator.hpp)
run on the CPU. They share the [incremental potential](deformable-shells.md#1-a-timestep-is-a-minimization),
gradient, constraint handling, continuous collision detection (CCD),
line search and outer stopping test. The difference is how they compute
the direction $\Delta y$ at the current free-vertex positions $y$.

$$
H\,\Delta y = -\nabla\Phi(y).
$$

- **Direct Newton** (`ShellSolver::Newton`, the default) factors the sparse
  matrix with $LDL^\mathsf{T}$. Use it for a reference solution or small meshes.
- **Newton-CG** (`ShellSolver::NewtonCG`) uses truncated conjugate gradients
  with a block Jacobi preconditioner by default. Set `multigrid = true` to
  use a smoothed-aggregation V-cycle. Its extra setup can pay off when
  many CG iterations go into resolving long-wavelength motion. For
  self-contact, check the [swept grid cost](deformable-shells.md#64-finding-nearby-pairs)
  before scaling up. See the [folding check](../.notes/deformable-plan.md#newton-cg-with-self-contact-2026-12-20)
  for a comparison of preconditioners and timesteps.

[Block descent](deformable-shells.md#5-block-descent) solves local problems
without forming this global system. It supports vertex and patch updates
on sheets with self-contact disabled.

![Newton loop with direct and multigrid-CG branches](assets/deformable/solver-steps.svg)

In the diagram $E$ collects membrane, bending, contact and optional dynamic
potentials. Gravity acts through the gradient. The inertial prediction
$\hat x$ is independent of gravity and of the chosen starting guess.

## 1. The linear system

Stack the $n$ free vertices into $y \in \mathbb{R}^{3n}$. $H$ is a
$3n \times 3n$ matrix made of $3\times 3$ blocks. Block $(i, j)$ is nonzero
only if vertices $i$ and $j$ share a triangle, a hinge or an active
contact stencil. Pins have known positions and contribute no unknowns.

**Symmetry and curvature.** The solver uses the gradient of the full
potential. $H$ approximates its Hessian with Gauss–Newton hinge terms
and positive semidefinite (PSD) contact terms. In a dynamic step the mass
diagonal is positive and the air response adds PSD blocks. The exact
membrane contribution can have negative curvature in compression. A
positive definite $H$ guarantees a descent direction away from equilibrium.

**Badly conditioned on stiff, fine meshes.** For the membrane alone, the
stiffness between neighbours is of order $\mu$ (N/m), independent of the
edge length $\ell$. The inertia term $m_i/h^2 = \rho\,A_i/h^2$ scales like
$\ell^2$. Their ratio for the test cloth is

$$
\frac{\mu h^2}{\rho\,\ell^2} =
\frac{2000 \cdot (1/60)^2}{0.15 \cdot 0.0075^2} \approx 6.6\times 10^{4},
$$

so the stiffness dominates. A stiffness matrix of a second-order operator
on a mesh with spacing $\ell$ has condition number
$\kappa \sim (L/\ell)^2$, i.e. proportional to the number of vertices.

**Sparsity.** The mesh and free vertex set determine the structural
pattern of the elastic, damping and inertia terms. Only self-contact can
introduce new couplings as the sheet moves.

## 2. Assembly into a fixed pattern

[`HessianAssembler`](../rapide/deformable/assembly.hpp) builds the
compressed-column pattern for the mesh once per free vertex set. Moving
an existing pin leaves this pattern intact. Each element writes its
own dense Hessian (9×9 for a triangle, 12×12 for a hinge) into separate
**slots**. For each structural entry $(i,j)$ a precomputed list
$S(i,j)$ names the slots that contribute to it. Before adding air and
contact, the dynamic system has entries

$$
H_{ij} = M_{ij}/h^2 + \sum_{s \in S(i,j)} h_s .
$$

For each assembly the **element pass** writes the local Hessians, including
any membrane damping, into separate slots. The **gather pass** sums each
slot list and adds inertia. In a static solve the inertia weight is zero.
The two passes use preallocated storage and require no atomic updates.

The unmodified and PSD-modified membrane blocks use the same slots in
separate value arrays. The simulator adds the air terms to existing 3×3
diagonal blocks. It builds the contact Hessian separately, restricts it
to free vertices, then adds it to each requested matrix.

## 3. A. The direct solution

### 3.1 Factorization

The direct solver factors

$$
H = P\,L\,D\,L^\mathsf{T} P^\mathsf{T},
$$

where $L$ is unit lower triangular, $D$ is diagonal and $P$ is a
fill-reducing permutation (approximate minimum degree). It then solves
$L\,u = -P^\mathsf{T}\nabla\Phi$, $D\,w = u$ and
$L^\mathsf{T} z = w$, and sets $\Delta y = P z$.

Eigen's `SimplicialLDLT` separates the symbolic analysis of the sparsity
pattern from the numeric factorization. With no contact, the solver reuses
the analysis while the free vertices stay the same. It analyzes again on
every factorization with active contact contributions, and on the first
one after those contributions disappear. Numeric factorization runs at
least once per Newton iteration.

### 3.2 Testing definiteness for free

$LDL^\mathsf{T}$ is used instead of Cholesky because it also tells us
whether $H$ is positive definite. By **Sylvester's law of inertia**, $H$ and
$D$ have the same number of positive, negative and zero eigenvalues, since
they are congruent. So

$$
H \succ 0 \iff D_{ii} > 0 \ \text{ for all } i .
$$

Each iteration first uses the exact membrane Hessians. A failed
factorization or a nonpositive pivot triggers a second assembly and
factorization with the nearest PSD matrix for each 9×9 membrane Hessian.
The gradient is unchanged. If the second factorization still fails, the
solve throws. A static sheet with unconstrained rigid modes can have a
singular Hessian even after projection.

### 3.3 Cost

Fill-in makes $L$ denser than $H$. For regular two-dimensional meshes
without long-range contact, nested dissection gives $O(n\log n)$ storage
and $O(n^{3/2})$ factorization work. These estimates illustrate why the
direct solve can become expensive. The actual ordering, pin layout and
contact pattern affect both cost and memory.

## 4. B. Newton-CG

### 4.1 Conjugate gradients

Solving $H\,d = b$ with $H$ symmetric positive definite is the same as
minimizing $q(d) = \tfrac12 d^\mathsf{T} H d - b^\mathsf{T} d$. CG minimizes
$q$ over growing Krylov subspaces, and each iteration needs one product with
$H$. With a symmetric positive definite preconditioner $B \approx H$
(applied as $z = B^{-1} r$), the iteration starts from zero.

```text
x = 0, r = b, z = B⁻¹r, p = z
stop = η² rᵀz
while rᵀz > stop and the CG budget remains
    q = H p
    if pᵀq ≤ 0: return z on the first iteration, otherwise x
    α = rᵀz / pᵀq
    x += α p,  r −= α q
    z_new = B⁻¹ r
    β = rᵀz_new / rᵀz,  p = z_new + β p,  z = z_new
return x
```

The error falls at least as fast as

$$
\lVert x_k - x^\ast\rVert_H \le
2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^{k}
\lVert x_0 - x^\ast\rVert_H,
\qquad \kappa = \kappa(B^{-1}H),
$$

so the iteration count grows like $\sqrt{\kappa}$. Everything depends on
making $B^{-1}H$ well conditioned while keeping $B^{-1}$ cheap to apply.

### 4.2 Inexact Newton

CG stops when the **preconditioned** residual satisfies
$r^\mathsf{T}B^{-1}r \le \eta^2\, r_0^\mathsf{T}B^{-1}r_0$.
`cg_relative_tolerance` sets $\eta$ (default $10^{-3}$, strictly between
zero and one). The limit `max_cg_iterations` defaults to 2,000 per Newton
iteration. Reaching this inner limit returns the current direction to
Newton. `require_convergence` applies to the outer solve. Read
[`ShellStepReport`](deformable-shells.md#reading-a-solve-report) to check
the final update and force residual, as well as the cost of the inner solves.

### 4.3 Negative curvature without projection

CG uses the exact membrane blocks even under compression. When
$p^\mathsf{T}Hp \le 0$, it returns the current iterate (Steihaug's rule).
On the first iteration it returns $B^{-1} b = -B^{-1}\nabla\Phi$ instead,
which gives a descent direction for a nonzero gradient and positive
definite $B$. This keeps the membrane curvature along the directions CG
has already explored.

### 4.4 Block Jacobi: the simplest preconditioner

By default, `NewtonCG` uses one 3×3 diagonal block of $H$ per free vertex.
The preconditioner replaces each eigenvalue by its absolute value with
a small positive floor to keep the inverse defined.

$$
H_{ii} = Q\Lambda Q^\mathsf{T}, \qquad
B_{ii} = Q\,\mathrm{diag}(\max(|\lambda_j|,\delta))\, Q^\mathsf{T},
\quad \delta = 10^{-12}\max(10^{-300},\max_j|\lambda_j|).
$$

Applying $B^{-1}$ costs one 3×3 product per vertex. Local scaling alone
can leave the global conditioning dependent on resolution. To see why,
consider one weighted Jacobi update to the error $e$.

$$
e \leftarrow (I - \omega B^{-1} H)\, e .
$$

For a rough error the residual $He$ is large, and each vertex moves a
lot. For a smooth error, neighboring vertices move together and barely
stretch the material. The small residual produces little correction.

![Weighted Jacobi on a 1D Laplacian: the rough part of the error disappears in a few sweeps, the smooth part barely moves](assets/deformable/smoothing.svg)

## 5. The multigrid preconditioner

### 5.1 The idea: smooth, then correct on a coarser grid

Jacobi acts as a **smoother**. After a few sweeps
the remaining error is smooth. A smooth error can be described with far
fewer unknowns. If $P$ maps $m \ll 3n$ coarse unknowns to fine
displacements, the best correction within its range (in the energy norm
$\lVert\cdot\rVert_H$) solves the **Galerkin** coarse system

$$
H_c\, e_c = P^\mathsf{T} r, \qquad H_c = P^\mathsf{T} H P, \qquad
x \leftarrow x + P\,e_c .
$$

The smoother removes rough error and the coarse correction removes smooth
error. Applying the same idea to $H_c$ recursively gives the multigrid
**V-cycle**. In the following construction the level matrices come from
the positive approximation described in §5.4. The outer CG iteration
continues to multiply by the original $H$.

### 5.2 Smoothed aggregation: building $P$ from the matrix

**Aggregates.** [`aggregate_vertices`](../rapide/deformable/patches.hpp)
groups free vertices using triangle edges. Each seed claims its entire
unclaimed neighborhood. Leftover vertices join the nearest aggregate
by breadth-first growth. The fine graph uses `aggregate_radius` hops
(default one), and coarser graphs use one. Contact adds matrix entries
but leaves the aggregation graph unchanged.

![A sheet split into aggregates of a vertex and its neighbours; large dots are seeds](assets/deformable/aggregates.svg)

**Near-nullspace.** Locally rigid motion costs little elastic energy.
The six candidate modes are three translations and three infinitesimal
rotations. The local basis uses at most six columns, capped at the number
of local degrees of freedom. Over the whole mesh the modes are the
columns of

$$
N = \begin{bmatrix} I_3 & -[x_1 - c]_\times \\ \vdots & \vdots \\
I_3 & -[x_n - c]_\times \end{bmatrix} \in \mathbb{R}^{3n\times 6},
$$

with $c$ the centroid and $[\,\cdot\,]_\times$ the cross-product matrix.

**Tentative prolongator.** For aggregate $a$, take the rows $N_a$ of its
vertices and a thin QR factorization $N_a = Q_a R_a$. $Q_a$ becomes the
aggregate's block of the tentative prolongator $P_0$, which has orthonormal
columns and no overlap between aggregates. $R_a$ becomes the coarse
near-nullspace, so $P_0 N_c = N$. The tentative basis represents rigid
motions exactly on the coarse level. The same construction repeats on every level.

**Prolongator smoothing.** The pieces of $P_0$ are discontinuous at
aggregate boundaries, which is high energy. One damped Jacobi step on each
column reduces the jumps.

$$
P = \left(I - \omega\, D^{-1} H\right) P_0, \qquad
\omega = \frac{4}{3\,\rho(D^{-1} H)},
$$

where $D$ is the block diagonal and the spectral radius $\rho$ is estimated
by 20 power iterations (padded by 5%). Each coarse basis function now
spreads one ring into its neighbours with lower energy. This is what makes
smoothed aggregation much stronger than plain aggregation.

**Levels.** The coarse matrix $H_c = P^\mathsf{T} H P$ is again sparse, and
aggregates that touch become neighbours in the coarse graph. Coarsening
stops when the number of unknowns is at most `coarse_size` (default 300),
when aggregation no longer reduces the node count, or at depth 12. A dense
$LDL^\mathsf{T}$ solves the last level.

### 5.3 The V-cycle

One application of the preconditioner, $z = B^{-1} r$, is one V-cycle from
$x = 0$. The default cycle uses weighted block Jacobi smoothing.

```text
V(level ℓ, right-hand side b):
    if ℓ is the coarsest: return H_ℓ⁻¹ b                (dense LDLᵀ)
    x = 0
    repeat ν times: x += ω D_ℓ⁻¹ (b − H_ℓ x)            (pre-smooth)
    x += P_ℓ · V(ℓ+1, P_ℓᵀ (b − H_ℓ x))                (coarse correction)
    repeat ν times: x += ω D_ℓ⁻¹ (b − H_ℓ x)            (post-smooth)
    return x
```

The defaults are $\omega = 0.6$ (`jacobi_weight`) and $\nu = 1$
(`smoothing_steps`) before and after each coarse correction. The fine
level uses 3×3 blocks and coarser levels use blocks up to 6×6.

**Optional patch smoother.** Set `multigrid_options.patch_smoother = true`
and a positive `ShellOptions::patch_radius` before construction.
`patch_overlap` adds extra rings of neighbors. At the finest level, each
patch solves a dense linear system on its free coordinates. Colors run
forward before coarse correction and backward afterward (multiplicative
Schwarz). Coarser levels keep block Jacobi. These patches precondition CG.
`patch_newton_iterations` applies only to nonlinear block descent.

![V-cycle for an unpinned 7,533-vertex sheet](assets/deformable/vcycle.svg)

The diagram uses an unpinned 0.6 m square with 7.5 mm spacing. Its fine
matrix has 22,599 unknowns and 862,677 structural entries. Pinning the two
top corners as in `cloth_multigrid` changes the hierarchy to
22,593 → 5,202 → 654 → 96 unknowns.

CG requires its preconditioner to be **symmetric positive definite**. The
V-cycle is symmetric because the pre- and post-smoothers are adjoint (block
Jacobi is symmetric itself) and the coarse solve is symmetric. It is
positive definite when every level matrix is SPD and the smoother converges
on its own. The test suite checks both properties on random vectors.

### 5.4 Building the hierarchy from a PSD matrix

The hierarchy uses a matrix $\hat H$ with positive semidefinite membrane
contributions. During dynamics the mass term makes this matrix positive
definite. Other terms, including projected contact blocks, agree with the
matrix used by CG.

Let $\mathcal C$ map Green strain $\varepsilon$ to elastic stress under
the chosen [isotropic or woven law](deformable-shells.md#woven-materials).
For example, $\mathcal C[E]=2\mu E+\lambda\,\mathrm{tr}(E)I$ in the
isotropic case. With membrane damping weight $w=\tau/h$ (zero for
statics or no damping), the second Piola–Kirchhoff stress and its
differential are

$$
S = \mathcal C[\varepsilon + w(\varepsilon-\varepsilon_n)], \qquad
dS = (1+w)\mathcal C[d\varepsilon], \qquad
d\varepsilon=\mathrm{sym}(F^\mathsf{T}dF).
$$

For first Piola stress $P=FS$, the second variation is

$$
dF : dP = \mathrm{tr}(S\,dF^\mathsf{T}dF)
+ (1+w)\, d\varepsilon : \mathcal C[d\varepsilon].
$$

The material term on the right is nonnegative. The first term can be
negative under compression. For multigrid, replace $S$ in that term by
$S^+=\sum_i \max(\sigma_i,0)\,s_i s_i^\mathsf{T}$, clamping its two
principal stresses. This keeps tensile states unchanged and needs only
a 2×2 eigendecomposition. The direct solver's fallback projects the
whole 9×9 element Hessian (§3.2).

### 5.5 Reusing the hierarchy

With `multigrid_options.reuse_prolongators = true` (default), the
simulator keeps interpolation operators across Newton iterations and
timesteps. It builds on the first solve and after the free vertex set
changes. A CG solve exceeding `rebuild_cg_iterations` (default 20)
schedules a rebuild **on the next Newton iteration**. Setting
`reuse_prolongators = false` forces a full build every iteration.

Every iteration refreshes the Galerkin matrices, smoother blocks, patch
factors and coarsest factorization. [`CachedProduct`](../rapide/deformable/multigrid.hpp)
reuses the sparsity of $H P$ and $P^\mathsf{T}(HP)$ while both input
patterns match. A change in active contact can require fresh symbolic
products even when the prolongators are reused. `multigrid_builds` counts
only full hierarchy setups.

## 6. Results

![CG iterations per Newton step against the number of vertices](assets/deformable/scaling.svg)

In the [single-step hanging-sheet comparison](../.notes/deformable-plan.md#patch-block-descent-and-multigrid-2026-12-07),
block Jacobi needed more iterations as the mesh was refined. A fresh
multigrid hierarchy kept the count near six or seven across those three
meshes. Patch smoothing reduced it further but added dense local solves.
Compare wall time as well as iterations. The
[ten-step timings](../.notes/deformable-plan.md#preallocated-gpu-shaped-assembly-2026-12-08)
include the cost of setup and refresh. Performance depends on the mesh,
contact, timestep and tolerances.

## Usage

This example opts into multigrid. Leave `options.multigrid` false to
compare block Jacobi, or use `ShellSolver::Newton` for a direct reference.

```cpp
#include "rapide/deformable/simulator.hpp"
#include <iostream>

int main() {
  using namespace rapide::deformable;
  auto mesh = rectangle_sheet(0.4, 0.3, 12, 9);
  ShellMaterial cloth{0.15, 2000., 500., 2e-5};
  ShellOptions options;
  options.solver = ShellSolver::NewtonCG;
  options.multigrid = true;
  ShellSimulator sim(Shell(mesh, cloth), mesh.vertices, options);
  sim.pin(0);
  sim.pin(12);
  const auto report = sim.step(1.0 / 120);
  std::cout << report.iterations << " Newton iterations, "
            << report.cg_iterations << " CG iterations, "
            << report.multigrid_builds << " builds, "
            << report.force_residual << " N\n";
  return report.converged ? 0 : 1;
}
```

See the [command-line examples](examples.md#cloth-and-thin-shells) to time
more than one step. To regenerate the figures, run
`uv run --with matplotlib --with numpy python tools/docs/deformable_figures.py`.

## References

- Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM 2003.
- Nocedal and Wright, *Numerical Optimization*, 2nd ed., Springer 2006
  (Newton-CG, chapter 7).
- Dembo, Eisenstat and Steihaug, *Inexact Newton Methods*, SIAM J. Numer.
  Anal. 1982.
- Steihaug, *The Conjugate Gradient Method and Trust Regions in Large Scale
  Optimization*, SIAM J. Numer. Anal. 1983.
- George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J.
  Numer. Anal. 1973.
- Amestoy, Davis and Duff, *An Approximate Minimum Degree Ordering
  Algorithm*, SIAM J. Matrix Anal. Appl. 1996.
- Briggs, Henson and McCormick, *A Multigrid Tutorial*, 2nd ed., SIAM 2000.
- Vaněk, Mandel and Brezina, *Algebraic Multigrid by Smoothed Aggregation
  for Second and Fourth Order Elliptic Problems*, Computing 1996.
- Tamstorf, Jones and McCormick, *Smoothed Aggregation Multigrid for Cloth
  Simulation*, ACM Transactions on Graphics (SIGGRAPH Asia) 2015.
