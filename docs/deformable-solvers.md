# Solving the timestep: direct and multigrid Newton

[Cloth and thin shells](deformable-shells.md) explains how each timestep
becomes the minimization of an incremental potential $\Phi$, and how Newton's
method attacks it. Every Newton iteration comes down to one linear system,

$$
H\,\Delta y = -\nabla\Phi(y), \qquad H = \frac{M}{h^2} + \nabla^2 E(y),
$$

and almost all of the solver's time goes into it. This page covers the two
ways `rapide/deformable/` solves it:

- **A. Direct.** A sparse $LDL^\mathsf{T}$ factorization. It is exact and
  robust, and the cost grows faster than the mesh size.
- **B. Multigrid-preconditioned conjugate gradients (Newton-CG).** It is
  iterative, needs only matrix–vector products and small dense blocks, and
  costs about the same number of iterations at every resolution.

Both share everything around the solve: the gradient, the assembly of $H$,
continuous collision detection (CCD), the line search and the stopping test.

![One timestep: the Newton loop, with the direct and the multigrid-CG linear solve as alternatives](assets/deformable/solver-steps.svg)

The code is in `simulator.hpp` (Newton loop, CG), `assembly.hpp` (the
Hessian), `multigrid.hpp` (hierarchy and V-cycle) and `patches.hpp`
(aggregation).

## 1. The linear system

Stack the $n$ free vertices into $y \in \mathbb{R}^{3n}$. $H$ is a
$3n \times 3n$ matrix made of $3\times 3$ blocks. Block $(i, j)$ is nonzero
only if vertices $i$ and $j$ share a triangle or a hinge, so each row couples
a vertex to about a dozen neighbours. The 7,533-vertex test sheet has 22,599
unknowns and 862,677 nonzeros, about 38 per row.

Three properties of $H$ drive every choice below.

**Symmetric, but not always positive definite.** The bending term is
Gauss–Newton and always positive semidefinite. The StVK membrane, however,
has negative curvature under compression, which is exactly when cloth
wrinkles. Newton's step is only guaranteed to point downhill if $H$ is
positive definite.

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

**Fixed sparsity.** Which entries are nonzero depends only on the mesh and
the pinned vertices, not on the positions. Self-contact pairs are the only
exception, and they are kept in a separate matrix (§2).

## 2. Assembly into a fixed pattern

The pattern of $H$, restricted to free vertices, is built once per set of
pinned vertices. Each element writes its dense Hessian (9×9 for a triangle,
12×12 for a hinge) into its own **slots**. For every nonzero $k$ of $H$, a
precomputed list $S(k)$ names the slots that land on it, so

$$
H_k = \frac{m_k}{h^2}\,[k \text{ on the diagonal}] + \sum_{s \in S(k)} h_s .
$$

Each Newton iteration then runs two passes:

1. **Element pass.** Every element computes its Hessian and writes only its
   own slots.
2. **Gather pass.** Every nonzero sums its own slot list.

Neither pass sorts, allocates or needs atomic operations, so each pass is one
parallel loop (one GPU kernel). The exact and the PSD-modified Hessian share
the pattern; they differ only in the triangle slots. Self-contact pairs change
from one iteration to the next, so their Hessian is assembled as a separate
sparse matrix and added.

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

The work splits into two parts:

- **Symbolic analysis.** The ordering and the sparsity of $L$ depend only on
  the pattern of $H$. Because the pattern is fixed (§2), this runs once per
  set of pinned vertices, and again only on iterations with contact pairs.
- **Numeric factorization.** This runs every Newton iteration.

### 3.2 Testing definiteness for free

$LDL^\mathsf{T}$ is used instead of Cholesky because it also tells us
whether $H$ is positive definite. By **Sylvester's law of inertia**, $H$ and
$D$ have the same number of positive, negative and zero eigenvalues, since
they are congruent. So

$$
H \succ 0 \iff D_{ii} > 0 \ \text{ for all } i .
$$

Each iteration first factors the **exact** $H$. If any pivot is not
positive, it refactors with each triangle's membrane Hessian replaced by
its nearest positive semidefinite matrix. The exact Hessian keeps Newton's
fast convergence whenever it is usable;
[the shell page](deformable-shells.md#4-newtons-method-reference-solver)
gives the measurements.

### 3.3 Cost

Fill-in makes $L$ much denser than $H$. For 2D meshes even the best
orderings (nested dissection) leave $O(n\log n)$ nonzeros in $L$ and
$O(n^{3/2})$ work per factorization. Measured per Newton iteration:

| vertices | unknowns | direct solve per Newton iteration |
|---|---|---|
| 1,927 | 5,781 | 94 ms |
| 7,533 | 22,599 | 1,280 ms |

Four times the vertices cost 13.6 times as much. The triangular solves are
also inherently sequential, which makes them a poor fit for a GPU. The
direct solver is the right choice for small meshes and as the reference
everything else is tested against.

## 4. B. Newton-CG

### 4.1 Conjugate gradients

Solving $H\,d = b$ with $H$ symmetric positive definite is the same as
minimizing $q(d) = \tfrac12 d^\mathsf{T} H d - b^\mathsf{T} d$. CG minimizes
$q$ over growing Krylov subspaces, and each iteration needs one product with
$H$. With a symmetric positive definite preconditioner $B \approx H$
(applied as $z = B^{-1} r$):

```
x = 0, r = b, z = B⁻¹r, p = z
repeat:
    q = H p
    if pᵀq ≤ 0: stop (negative curvature, §4.3)
    α = rᵀz / pᵀq
    x += α p,  r −= α q
    z_new = B⁻¹ r
    β = rᵀz_new / rᵀz,  p = z_new + β p,  z = z_new
until rᵀz ≤ η² r₀ᵀz₀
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

Newton does not need an exact linear solve far from the solution. CG stops
when the preconditioned residual has fallen by a factor $\eta$
(`cg_relative_tolerance`, default $10^{-3}$):
$r^\mathsf{T}B^{-1}r \le \eta^2\, r_0^\mathsf{T}B^{-1}r_0$. Inexact Newton
theory (Dembo, Eisenstat and Steihaug) guarantees local linear convergence
for any fixed $\eta < 1$, at a rate that improves as $\eta$ shrinks. In
practice $\eta = 10^{-3}$ costs no extra Newton iterations: over the 10-step
benchmark in §6, Newton-CG used 111–134 Newton iterations and the direct
solver 181.

### 4.3 Negative curvature without projection

CG runs on the **exact** Hessian, indefinite or not. If it meets a direction
with $p^\mathsf{T} H p \le 0$, it stops (Steihaug's rule) and returns its
current iterate $x_k$. Every CG iterate started from zero is a descent
direction for $\Phi$, so the line search still works. If this happens on the
very first iteration, it returns $B^{-1} b = -B^{-1}\nabla\Phi$ instead,
which points downhill because $B$ is positive definite. The negative
curvature is kept wherever CG does not run into it, which per-element
projection would throw away.

### 4.4 Block Jacobi: the simplest preconditioner

Take $B$ to be the block diagonal of $H$: one 3×3 block per vertex. To keep
$B$ positive definite even when a block is not, the code replaces the
block's eigenvalues by their absolute values:

$$
B_{ii} = Q\,|\Lambda|\,Q^\mathsf{T}, \qquad H_{ii} = Q\Lambda Q^\mathsf{T}.
$$

Applying $B^{-1}$ costs one 3×3 product per vertex. That fixes the local
scaling of each vertex, but not the global conditioning: $\kappa(B^{-1}H)$
still grows like $(L/\ell)^2$. The iteration count therefore doubles every
time the edge length halves (146, 303, 603 at 504, 1,927 and 7,533
vertices).

To see why, look at what one Jacobi update does to the error $e$:

$$
e \leftarrow (I - \omega B^{-1} H)\, e .
$$

For a rough error the residual $He$ is large, and each vertex moves a lot.
A smooth error, where neighbours move together, barely stretches the
material, so $He$ is tiny and almost nothing happens. That is the whole
problem: the slow components are exactly the smooth ones.

![Weighted Jacobi on a 1D Laplacian: the rough part of the error disappears in a few sweeps, the smooth part barely moves](assets/deformable/smoothing.svg)

## 5. The multigrid preconditioner

### 5.1 The idea: smooth, then correct on a coarser grid

Jacobi is a poor solver but an excellent **smoother**: after a few sweeps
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
**V-cycle**. Its cost per application is a constant times the cost of
multiplying by $H$, and it reduces the error by a fixed factor no matter how
fine the mesh is.

### 5.2 Smoothed aggregation: building $P$ from the matrix

A cloth mesh has no natural "coarse mesh". Smoothed aggregation (Vaněk,
Mandel and Brezina; applied to cloth by Tamstorf, Jones and McCormick) builds
$P$ from the fine graph alone.

**Aggregates.** Pick a seed vertex whose 1-ring is still unclaimed, give the
seed and its ring to a new aggregate, and repeat. Leftover vertices join a
neighbouring aggregate. Each aggregate becomes one coarse node.

![A sheet split into aggregates of a vertex and its neighbours; large dots are seeds](assets/deformable/aggregates.svg)

**Near-nullspace.** The smooth, low-energy motions of an elastic sheet are
the ones that are **locally rigid**: the energy is unchanged by rigid
motions, so a deformation that is nearly rigid over a patch costs almost
nothing there. Every aggregate therefore gets six coarse unknowns: three
translations and three infinitesimal rotations. Over the whole mesh, these
are the columns of

$$
N = \begin{bmatrix} I_3 & -[x_1 - c]_\times \\ \vdots & \vdots \\
I_3 & -[x_n - c]_\times \end{bmatrix} \in \mathbb{R}^{3n\times 6},
$$

with $c$ the centroid and $[\,\cdot\,]_\times$ the cross-product matrix.

**Tentative prolongator.** For aggregate $a$, take the rows $N_a$ of its
vertices and a thin QR factorization $N_a = Q_a R_a$. $Q_a$ becomes the
aggregate's block of the tentative prolongator $P_0$, which has orthonormal
columns and no overlap between aggregates. $R_a$ becomes the coarse
near-nullspace, so $P_0 N_c = N$: rigid motions are represented exactly on
the coarse level. The same construction repeats on every level.

**Prolongator smoothing.** The pieces of $P_0$ are discontinuous at
aggregate boundaries, which is high energy. One damped Jacobi step on each
column fixes that:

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
stops at 300 unknowns or less; the coarsest system is solved with a dense
$LDL^\mathsf{T}$. On the 7,533-vertex sheet the hierarchy has four levels:
22,599 → 5,208 → 660 → 96 unknowns.

### 5.3 The V-cycle

One application of the preconditioner, $z = B^{-1} r$, is one V-cycle from
$x = 0$:

```
V(level ℓ, right-hand side b):
    if ℓ is the coarsest: return H_ℓ⁻¹ b                (dense LDLᵀ)
    x = 0
    repeat ν times: x += ω D_ℓ⁻¹ (b − H_ℓ x)            (pre-smooth)
    x += P_ℓ · V(ℓ+1, P_ℓᵀ (b − H_ℓ x))                (coarse correction)
    repeat ν times: x += ω D_ℓ⁻¹ (b − H_ℓ x)            (post-smooth)
    return x
```

The smoother is block Jacobi with $\omega = 0.6$ and $\nu = 1$, using 3×3
blocks on the finest level and 6×6 blocks below, each with absolute
eigenvalues.

![The V-cycle over the measured hierarchy of the 7,533-vertex sheet](assets/deformable/vcycle.svg)

CG requires its preconditioner to be **symmetric positive definite**. The
V-cycle is symmetric because the pre- and post-smoothers are adjoint (block
Jacobi is symmetric itself) and the coarse solve is symmetric. It is
positive definite when every level matrix is SPD and the smoother converges
on its own. The test suite checks both properties on random vectors.

### 5.4 Building the hierarchy from a PSD matrix

CG runs on the exact, possibly indefinite, $H$. The hierarchy needs an SPD
matrix, otherwise $H_c$ could be singular and the V-cycle indefinite. It is
built from $\hat H$, which differs from $H$ only in the triangles' membrane
blocks. The membrane modification is cheap and exact in tension.

Write the StVK stress differential with the second Piola–Kirchhoff stress
$S = 2\mu E + \lambda\,\mathrm{tr}(E)\,I$:

$$
dP = dF\,S + F\,dS, \qquad dS = 2\mu\,dE + \lambda\,\mathrm{tr}(dE)\,I,
\qquad dE = \mathrm{sym}(F^\mathsf{T} dF).
$$

The second variation of the energy density is then

$$
dF : dP = \underbrace{\mathrm{tr}\!\left(S\,dF^\mathsf{T} dF\right)}_{\text{stress (geometric) term}}
+ \underbrace{2\mu\,\lVert dE\rVert^2 + \lambda\,(\mathrm{tr}\,dE)^2}_{\ge 0} .
$$

The material term is never negative. $dF^\mathsf{T} dF$ is positive
semidefinite, so the stress term is non-negative whenever $S \succeq 0$; it
can go negative only if $S$ has a negative eigenvalue, i.e. under
compression. Replacing $S$ by its clamped version
$S^+ = \sum_i \max(\sigma_i, 0)\, s_i s_i^\mathsf{T}$ (a closed-form 2×2
eigenproblem) therefore makes each triangle's Hessian positive semidefinite.
It leaves the Hessian unchanged wherever the triangle is in tension, and
avoids a 9×9 eigendecomposition per triangle. The direct solver's fallback
(§3.2) keeps the nearest-PSD projection.

### 5.5 Reusing the hierarchy

The hierarchy has two parts that change at very different rates.

| part | contents | when it is recomputed |
|---|---|---|
| **setup** | aggregates, near-nullspace, $P_0$, $\rho$, smoothed $P$ | pins change, or a CG solve needs more than 20 iterations |
| **refresh** | $H_{\ell+1} = P_\ell^\mathsf{T} H_\ell P_\ell$, smoother blocks, coarsest factorization | every Newton iteration |

For any SPD $\hat H$ and any fixed full-rank $P$, the Galerkin matrices are
SPD and the V-cycle stays a valid preconditioner. A stale $P$ only makes it
somewhat less effective, which costs 20–40% more CG iterations. Over 10
steps of the 7,533-vertex sheet only 25 of 111 Newton iterations rebuilt
the setup.

The refresh products have fixed sparsity, so their structure (which entries
of $H P$ and $P^\mathsf{T}(HP)$ are nonzero) is computed once. Each refresh
then only recomputes values, one column at a time:

$$
(HP)_{:,j} = \sum_{k:\,P_{kj} \ne 0} P_{kj}\, H_{:,k},
$$

accumulated into a dense column and copied into the stored pattern. This is
the same "reuse the symbolic phase" pattern as GPU sparse matrix–matrix
products.

## 6. Results

The test scene is a 0.6 m sheet hanging from two corners, released flat.
Each run takes 10 steps of $h = 1/60$ s starting 1 s in, with CG tolerance
$10^{-3}$. All runs end within $1.4\times10^{-8}$ N of equilibrium.

| solver | 1,927 vertices | 7,533 vertices | Newton iterations (7,533) | CG iterations per Newton iteration (7,533) |
|---|---|---|---|---|
| A. direct $LDL^\mathsf{T}$ | 14.6 s | 232 s | 181 | – |
| B. CG + block Jacobi | 9.8 s | 47 s | 134 | 501 |
| B. CG + multigrid, reused hierarchy | 10.4 s | **36.5 s** | 111 | 14.6 |
| B. CG + multigrid, rebuilt every iteration | 21.3 s | 77 s | 126 | 12.1 |

![CG iterations per Newton step against the number of vertices](assets/deformable/scaling.svg)

Block Jacobi's iteration count doubles with each refinement, while
multigrid's stays flat (6–7 CG iterations per Newton step from a fresh
hierarchy, about 15 with reuse). Multigrid is therefore the solver that
keeps winning as meshes get finer: on the 7,533-vertex sheet it is 6.3×
faster than the direct solve.

Every step of method B is a sparse matrix–vector product, a per-element or
per-block dense operation, or a product with a fixed pattern. Only the
hierarchy setup is irregular, and it rarely runs. This is the structure that
maps onto a GPU.

## Usage

```cpp
ShellOptions options;
options.solver = ShellSolver::NewtonCG;          // B; default is Newton (A)
options.multigrid = true;                        // otherwise block Jacobi
options.cg_relative_tolerance = 1e-3;            // η
options.multigrid_options.coarse_size = 300;     // dense coarsest level
options.multigrid_options.reuse_prolongators = true;
options.multigrid_options.rebuild_cg_iterations = 20;
ShellSimulator sim(Shell(mesh, cloth), mesh.vertices, options);
const auto& report = sim.step(1.0 / 60);
// report.cg_iterations, report.negative_curvature, report.multigrid_builds
```

`examples/cloth_multigrid.cpp` reproduces the tables above. To regenerate this
page's figures, run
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
