# Maximal-coordinate solver

Rapide's maximal backend advances independent rigid bodies and uses bilateral joint
constraints to keep their motion compatible. Every dynamic body retains six velocity
components, even when joints remove most of its freedom. Closing a linkage adds joint
rows to the same system; it does not require cutting the loop into a tree.

This document describes the implementation in [backend.hpp](backend.hpp),
[constraints.hpp](constraints.hpp), and [state.hpp](state.hpp). Read the loop diagrams
alongside the solver overview, then the mathematical derivation below. Sections 2–7 derive the bilateral
joint path; section 8 derives frictionless hard contact and then its Coulomb extension.

## 1. The loops

The main loops are:

| Level | What repeats | What changes |
|---|---|---|
| Outer simulation loop | `Simulator::step(dt)` | Physical time and the accepted state |
| Inner position-projection loop | `MaximalBackend::assemble` | A candidate configuration, at the same physical time |
| Backtracking loop | Up to 16 trials per position correction | The fraction of that correction to apply |
| Contact ADMM loop | Within each mixed joint/contact linear solve | Impulse, projected impulse, and dual iterates |

### Which solver runs at each stage?

The default `ConstraintStabilization::Projection` timestep uses the following
stages. The distinction is between solving for **velocities/impulses** and
correcting **poses**; they share linear algebra but solve different problems.

| Stage | Problem and unknowns | Numerical method |
|---|---|---|
| Force prediction | Unconstrained body velocities from forces, gravity, and gyroscopic terms | Explicit update; no constraint solve |
| Velocity constraint solve | Joint and contact impulses that correct predicted velocities | Direct joint solve or coupled contact ADMM, as detailed below |
| Pose integration | Advance positions and orientations using corrected velocities | Euler translation and quaternion rotation; no optimization |
| Newly detected impacts | Velocity impulses for penetrating contacts at integrated poses, coupled to joints | Same velocity constraint solver |
| Position projection | Minimum-mass pose increments to reduce joint errors and penetration | Nonlinear iteration: linearize, solve each correction, retract, and backtrack; direct joint solve or normal-only contact QP via ADMM |
| Final velocity projection | Impulses enforcing velocity conditions at the corrected poses | Same velocity constraint solver |

`ConstraintStabilization::Baumgarte` runs the first velocity solve with a
position-error bias, then integrates once. It skips the post-integration impact,
position-projection, and final velocity-projection stages. Initialization and
explicit state assignment still use assembly. See
[configuration and diagnostics](../../docs/design.md#optional-baumgarte-stabilization).
The outer and inner loop diagrams below describe the default projection mode.

### What problem does the velocity solver solve?

The unknowns are **constraint impulses**, not body velocities. The solver builds
$W=JM^{-1}J^T$, which couples all joint and contact rows through body inertia.
The right-hand side contains predicted constraint velocities and any gap or
Baumgarte bias. The resulting impulses change body velocities by $M^{-1}J^Tp$.

| Active constraints | Mathematical problem | Implementation |
|---|---|---|
| Joints only | Linear system for unrestricted joint impulses; rank-deficient systems can have nonunique multipliers | Dense, scaled complete orthogonal decomposition (rank-revealing direct solve) |
| Joints and frictionless contacts | Convex QP with unrestricted joint impulses and nonnegative normal impulses; its contact optimality conditions form linear complementarity | ADMM with scalar clamping for contact impulses |
| Joints and friction, `FrictionModel::ConvexCone` | Convex QP over circular friction cones, with unrestricted joint impulses | ADMM with contact-cone projection |
| Joints and friction, default `FrictionModel::Coulomb` | Nonlinear cone complementarity with the de Saxce correction | Proximal ADMM with an updated nonlinear correction and contact-cone projection |

Frictionless contact is still a cone problem: each impulse lies in the
nonnegative ray, and multiple contacts form the nonnegative orthant. It has no
tangential friction-cone block. Position correction also uses only normal
contact rows, even when the velocity solve includes friction.

### What happens inside ADMM?

The quadratic step (the **x-step**) has **no constraints at all**: it is a single
linear solve. Every inequality and cone constraint moves into the **z-step**,
which is a projection. Here `z` is the projected impulse and `y` is the scaled
dual variable, matching the notation and implementation used below.

Let $H=DWD$ be the scaled constraint-space matrix, $c=Db$ the scaled right-hand
side, and $\ell=-c+\Gamma$ the quadratic's linear coefficient. The de Saxce
correction $\Gamma$ is zero in the convex cases and updated each iteration in
Coulomb mode. Holding that correction fixed during the x-step:

$$
x \leftarrow \arg\min_{x\in\mathbb{R}^{n}}
\left[
\frac{1}{2}x^{T}Hx+x^{T}\ell
+\frac{\rho}{2}\lVert x-z+y\rVert^{2}
+\frac{\eta}{2}\lVert x-x_{\mathrm{prev}}\rVert^{2}
\right].
$$

Equivalently, this is the single linear system

$$
\big(H+(\rho+\eta)I\big)x
=\rho(z-y)+\eta x_{\mathrm{prev}}-\ell.
$$

Here $\rho$ is the ADMM penalty and $\eta$ is the algorithmic proximal coefficient
(zero for normal-only solves, $10^{-6}$ for friction-cone solves). Neither adds
physical compliance. Eigen `LDLT` solves the system; the factorization is reused
within a solve until penalty adaptation changes the matrix.

Where each constraint lives:

- **Joint velocity equalities:** eliminating body velocities produces the Schur
  complement $W=JM^{-1}J^{T}$. The joint rows remain coupled to contacts in $H$
  and $c$. Their impulses are unrestricted, so their part of the admissible set
  is $\mathbb{R}^{m_b}$. There are no explicit joint equalities in the impulse
  subproblem: joint velocity conditions are its stationarity equations at
  convergence. The projection leaves joint entries unchanged. Baumgarte changes
  the target joint velocity through the bias in $c$.
- **Contact inequalities and friction cones:** normal impulses must be
  nonnegative, and frictional impulses satisfy
  $\lVert p_T\rVert\le\mu p_N$. These constraints are enforced only in the
  projection, independently for each contact. Frictionless contacts use scalar
  clamping. Joint limits would add unilateral constraints, but Rapide does not
  currently implement them.
- **Coulomb coupling:** the de Saxce term $\Gamma$ changes the linear coefficient
  $\ell$; it adds no constraint to the x-step. It depends on the current iterate,
  so default Coulomb mode is a nonlinear complementarity solve, not a single
  fixed convex QP.

The projection and dual update are

$$
z\leftarrow\Pi_{\mathcal{K}}(x+y),\qquad
 y\leftarrow y+x-z.
$$

Thus the overall impulse problem is constrained, while ADMM splits each
iteration into an **unconstrained global quadratic** and a **local projection
onto the constraints**. The projection is analytic, per contact. The copies are
tied together by `x = z`: the penalty discourages disagreement, and the dual
update accumulates that disagreement and feeds it back into the next iteration.
Both copies can violate the full coupled physics during intermediate iterates;
consensus, joint feasibility, contact feasibility, and complementarity must all
pass before the solver accepts the result. See
[the dual update and convergence checks](#why-update-and-check-the-dual-variable).

The factorization is not cached across timesteps. Baumgarte removes repeated
pose-projection solves, but both solver paths still use dense CPU matrices and
factorizations; the optional stabilization mode is not a GPU solver.

### Outer loop: one physical timestep

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    padding: 24
    diagramPadding: 24
---
flowchart TD
    A["Accepted body poses and<br/>velocities at time t"] --> B["Evaluate forces, spring loads<br/>and joint efforts"]
    B --> C["Predict unconstrained<br/>velocities using forces and<br/>gravity"]
    C --> D["Assemble joint and contact<br/>Jacobians at current poses"]
    D --> E["Solve coupled impulses and<br/>correct predicted velocities"]
    E --> F["Integrate poses using the<br/>corrected velocities"]
    F --> G["Inner assembly: resolve<br/>impacts, project positions,<br/>then velocities"]
    G --> H{"Assembly and state validation<br/>succeed?"}
    H -->|Yes| I["Commit state and advance time<br/>by dt"]
    I --> A
    H -->|No| X["Throw; keep the previous state<br/>and time"]
```

`Simulator::step(dt)` evaluates its force callback once and adds persistent joint
efforts and springs. `step(dt, forces)` instead uses exactly the supplied force array.
The backend holds these loads constant throughout the step; position projection does
not reevaluate springs or tires. Gravity is applied separately by the backend.

The first velocity solve makes the predicted motion compatible with the joints at
the **old poses**. Integrating that motion generally introduces a small nonlinear
position error. Assembly corrects that error and makes the final velocity compatible
with the **new poses**.

### Inner loop: assemble a joint-consistent state

In projection mode, this routine runs after pose integration. In both modes it
also runs during initialization, state assignment, and contact-callback installation.
Physical time does not advance within it. If the candidate state penetrates, a
coupled impact velocity solve runs before position correction, so geometric
correction cannot erase the contact before its approaching velocity is resolved.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    padding: 24
    diagramPadding: 24
---
flowchart TD
    A["Candidate body state"] --> B["Compute joint residuals and<br/>Jacobian"]
    B --> IMP["Resolve penetrating impacts<br/>before correcting poses"]
    IMP --> C{"Joint errors and penetration<br/>within tolerance?"}
    C -->|Yes| V["Project velocities at the<br/>final poses"]
    V --> W{"Joint and contact velocity<br/>conditions within tolerance?"}
    W -->|Yes| DONE["Return assembled state and<br/>diagnostics"]
    W -->|No| FAIL["Throw assembly error"]
    C -->|No| LIMIT{"Projection iteration limit<br/>reached?"}
    LIMIT -->|Yes| FAIL
    LIMIT -->|No| S["Solve a mass-weighted position<br/>correction"]
    S --> CAP["Choose step fraction from<br/>rotation and translation<br/>limits"]
    CAP --> TRY["Retract a trial pose;<br/>recompute residuals and<br/>Jacobian"]
    TRY --> BETTER{"Normalized error strictly<br/>decreases?"}
    BETTER -->|Yes| ACCEPT["Accept trial; increment<br/>projection iteration"]
    ACCEPT --> C
    BETTER -->|No| BACK{"Another backtracking trial<br/>available?"}
    BACK -->|Yes| HALF["Halve step fraction"]
    HALF --> TRY
    BACK -->|No| FAIL
```

Every backtracking trial starts from the current accepted projection iterate; rejected
trials do not accumulate pose changes. The next projection iteration recomputes the
correction using the accepted trial's Jacobian. The final velocity projection is one
constraint solve (direct or ADMM), followed by a residual check.

### The shared constraint solve

The same `solve(J, rhs)` routine handles the timestep impulse, newly detected impacts, each position
correction, and the final velocity projection. Only the Jacobian and right-hand side
change.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    padding: 24
    diagramPadding: 24
---
flowchart TD
    A["J and rhs"] --> B["A = inverse(M) times<br/>transpose(J)"]
    B --> C["W = J times A"]
    C --> D["Scale rows and columns of W"]
    D --> E["Direct joint decomposition or<br/>contact ADMM"]
    E --> F["Recover multipliers p"]
    F --> G["Return correction A times p,<br/>multipliers and rank"]
```

## 2. State and coordinate conventions

For each dynamic body $i$, the public state stores:

| Symbol | Meaning | Coordinates |
|---|---|---|
| $x_i$ | Center-of-mass position | World |
| $q_i$, $R_i$ | Unit quaternion and corresponding rotation | Body to world |
| $\omega_i$ | Angular velocity relative to the world | Body |
| $v_i$ | Center-of-mass linear velocity | World |
| $I_i$ | Inertia about the center of mass | Body |
| $f_i$, $\tau_i$ | Applied force and torque about the center of mass | World |

The packed velocity vector is

$$
u = [\omega_1^T, v_1^T, \ldots, \omega_N^T, v_N^T]^T
\in \mathbb{R}^{6N}.
$$

A pose correction has the matching order
$\delta=[\delta\theta_1^T,\delta x_1^T,\ldots]^T$, with body-frame rotation
increments and world-frame translations. Quaternions store orientation, but the
linear solver operates on three-component rotation increments, not four quaternion
coefficients.

The mass matrix in these coordinates is

$$
M=\mathrm{blockdiag}(I_1,m_1\mathbf{1}_3,\ldots,I_N,m_N\mathbf{1}_3).
$$

Mixed frames are valid because **every Jacobian column and mass block uses the same
convention as its corresponding velocity component**. The angular momentum load is
therefore body-expressed while the linear momentum load is world-expressed.

Static bodies contribute attachment poses to the constraints but have no velocity
columns or mass blocks. Their poses are fixed. The implementation applies $M^{-1}$
block by block; it does not build or invert a dense global mass matrix.

## 3. Joint residuals and analytic Jacobians

Stack the joint errors into $\phi(x,q)$. A valid configuration satisfies

$$
\phi(x,q)=0, \qquad \dot\phi=Ju=0.
$$

Here $J$ is the derivative with respect to the six-component body pose increments:

$$
\phi(\mathrm{retract}(x,q,\delta))
=\phi(x,q)+J\delta+O(\lVert \delta \rVert^2).
$$

The code computes these derivatives analytically. No autodiff is used. The same
Jacobian relates velocities to the time derivative of the joint errors.

### Attachment frames

For a joint between bodies $a$ and $b$, let $s_a,s_b$ be the attachment positions in
each authored body frame, and $c_a,c_b$ the authored-origin-to-COM offsets. Define

$$
r_a=R_a(s_a-c_a),\qquad r_b=R_b(s_b-c_b),
$$

$$
d=(x_b+r_b)-(x_a+r_a).
$$

If $F_a,F_b$ are the attachment rotations relative to each body, their world
orientations are $Q_a=R_aF_a$ and $Q_b=R_bF_b$. Define the relative rotation vector

$$
e=\mathrm{Log}(Q_a^TQ_b).
$$

`Log` is the principal SO(3) logarithm, represented as a three-component axis-angle
vector. Joint axes are the attachment frames' local Z axes.

| Joint | Translation residual | Rotation residual | Rows |
|---|---|---|---:|
| Ball | $d$ | None | 3 |
| Fixed | $d$ | $e$ | 6 |
| Revolute | $d$ | $e_x,e_y$ | 5 |
| Prismatic | $(Q_a^Td)_x,(Q_a^Td)_y$ | $e$ | 5 |

A revolute joint permits relative rotation about local Z. A prismatic joint permits
translation along local Z. A floating body needs no joint rows.

### Example: attachment-position Jacobian

Write $[r]_\times z=r\times z$. The two body blocks for the residual $d$ are

$$
J_{d,a}=\begin{bmatrix}[r_a]_\times R_a&-\mathbf{1}_3\end{bmatrix},
\qquad
J_{d,b}=\begin{bmatrix}-[r_b]_\times R_b&\mathbf{1}_3\end{bmatrix}.
$$

These signs follow from the attachment velocity
$v_i+(R_i\omega_i)\times r_i$. For a prismatic joint, let $T=Q_a^T$. The full
three-row derivative before selecting its first two rows is

$$
J_{p,a}=\begin{bmatrix}T([r_a]_\times+[d]_\times)R_a&-T\end{bmatrix},
\qquad
J_{p,b}=\begin{bmatrix}-T[r_b]_\times R_b&T\end{bmatrix}.
$$

The extra $[d]_\times$ term accounts for the rotation of the coordinate frame in
which the sliding displacement is measured.

### Orientation Jacobian

Let $L^{-1}(e)$ denote the inverse left Jacobian of SO(3). Then

$$
\dot e=L^{-1}(e)Q_a^T(R_b\omega_b-R_a\omega_a).
$$

Thus the rotational blocks are $-L^{-1}(e)Q_a^TR_a$ and
$L^{-1}(e)Q_a^TR_b$, with zero linear-velocity blocks. Revolute joints retain only
the first two rows. [rotation.hpp](../math/rotation.hpp) implements

$$
L^{-1}(e)=\mathbf{1}_3-\tfrac12[e]_\times+
\frac{1-\tfrac12\theta\cot(\theta/2)}{\theta^2}[e]_\times^2,
\qquad \theta=\lVert e \rVert,
$$

using a series for the coefficient near zero. The principal-log chart is
discontinuous at a relative angle of $\pi$; initialization near that boundary can
be difficult even for a physically valid hinge.

## 4. Predict unconstrained velocities

With timestep $h$, the backend first ignores joint reactions and computes

$$
\dot\omega_i=I_i^{-1}\left(R_i^T\tau_i-
\omega_i\times(I_i\omega_i)\right),\qquad
\dot v_i=g+\frac{f_i}{m_i}.
$$

The cross product is the gyroscopic term in body coordinates. The predicted
velocities are

$$
\omega_i^{\ast}=\omega_i+h\dot\omega_i,\qquad
v_i^{\ast}=v_i+h\dot v_i.
$$

Stack these into $u^{\ast}$. Forces are evaluated from the start-of-step state. There is
no implicit spring-force iteration, so stiff springs and penalty contacts still
require an appropriately small timestep.

## 5. Solve joint impulses

At the current configuration, seek the smallest mass-weighted change to $u^{\ast}$ that
satisfies the velocity constraints:

$$
\min_{\Delta u}\ \frac12\Delta u^TM\Delta u
\quad\text{subject to}\quad J(u^{\ast}+\Delta u)=0.
$$

Using a multiplier $p$ with the sign convention
$M\Delta u=J^Tp$ gives

$$
W p=-Ju^{\ast},\qquad W=JM^{-1}J^T,
$$

$$
\Delta u=M^{-1}J^Tp,\qquad u^{+}=u^{\ast}+\Delta u.
$$

$J^Tp$ is the generalized body impulse. The multiplier components correspond to
the joint rows, so their units depend on whether the row constrains translation or
rotation. They can have either sign: these are bilateral constraints.

This velocity-level method does not explicitly form $\dot J u$ or solve an
acceleration-level constrained system. Its later position projection handles the
nonlinear drift left by the finite timestep.

### Scaling and dependent constraints

The implementation forms $A=M^{-1}J^T$ and the dense constraint-space matrix $W=JA$.
It scales with

$$
D_{ii}=\begin{cases}1/\sqrt{W_{ii}},&W_{ii}>0,\\1,&W_{ii}=0.\end{cases}
$$

For a generic right-hand side $b$, it uses Eigen's
`CompleteOrthogonalDecomposition` to solve

$$
(DWD)y=Db,\qquad p=Dy,\qquad \delta=Ap.
$$

The decomposition uses the configured numerical-rank threshold. It returns a
least-squares solution when necessary and handles rank deficiency without explicitly
deleting joint rows. For consistent constraints, the resulting body correction is
the unique minimum-$M$-norm correction, even when the individual multipliers are
not unique. With incompatible rows, the scaled least-squares result can leave
residuals; assembly must still pass its convergence checks.

For example, the [four-bar linkage](../../examples/models/four_bar.hpp) has three
dynamic bodies (18 velocity components) and four revolute joints (20 rows). At its
regular configurations the Jacobian has rank 17, leaving one instantaneous degree
of freedom. The three redundant rows are handled by the decomposition. Singular
configurations can change the rank.

## 6. Integrate poses

Use $u^{+}$ to advance each COM and orientation:

$$
x_i'=x_i+h v_i^{+},\qquad
q_i'=\mathrm{normalize}\left(q_i\otimes
\mathrm{Exp}_q(h\omega_i^{+})\right).
$$

For a rotation vector $\theta$, the increment quaternion is

$$
\mathrm{Exp}_q(\theta)=
\left(\cos\frac{\lVert \theta \rVert}{2},\;
\frac{\sin(\lVert \theta \rVert/2)}{\lVert \theta \rVert}\theta\right),
$$

written here as scalar then vector, with a small-angle branch in the code.
Right multiplication is required because the increment is body-expressed.
This is a velocity-first, semi-implicit Euler step with an exponential orientation
update; it is not a higher-order integration method.

## 7. Project positions: the nonlinear inner loop

After integration, generally $\phi(x',q')\ne0$. At each projection iterate, solve

$$
\min_\delta\ \frac12\delta^TM\delta
\quad\text{subject to}\quad J\delta=-\phi.
$$

The same linear solver now uses $b=-\phi$. Its multipliers are position-correction
quantities, not physical impulses. The method repeats a locally linearized
minimum-change solve; it does **not** solve a global closest-configuration problem.

### Retraction and backtracking

For a candidate step fraction $\alpha$, apply

$$
x_i^{\mathrm{trial}}=x_i+\alpha\delta x_i,\qquad
q_i^{\mathrm{trial}}=\mathrm{normalize}\left(
q_i\otimes\mathrm{Exp}_q(\alpha\delta\theta_i)\right).
$$

The initial fraction is the minimum of 1 and the per-body rotation/translation
limits divided by the corresponding correction norms; zero norms impose no limit.
The acceptance measure is

$$
E(\phi)=\max\left(
\frac{\lVert \phi_{\mathrm{linear}} \rVert_{\infty}}{\varepsilon_x},
\frac{\lVert \phi_{\mathrm{angular}} \rVert_{\infty}}{\varepsilon_\theta}
\right).
$$

Empty row groups contribute zero. Accept only if $E$ strictly decreases. Otherwise
halve $\alpha$ and retry, up to 16 trials. Position projection finishes when
$E\le1$, or throws if it stalls or exceeds its iteration limit.

Position correction preserves each body's linear momentum $p_i=m_i v_i$ and
world angular momentum about a fixed origin. If the accepted translation is
$\Delta x_i$, the corrected body angular velocity is

$$
\omega_i^{\mathrm{trial}}=I_i^{-1}(R_i^{\mathrm{trial}})^T
\left(R_i I_i\omega_i-\Delta x_i\times p_i\right).
$$

The cross product compensates for the change in orbital angular momentum from
moving the COM. Without it, translation at fixed linear velocity could change
total angular momentum. With zero translation, the rule preserves COM spin
momentum while rotating the inertia tensor. It does not preserve kinetic energy.
The subsequent velocity solve can apply constraint impulses at the corrected poses.
Physical timestep integration remains separate and retains its existing scheme.

### Final velocity projection

At the converged configuration, repack the transported velocities as $\tilde u$ and
solve once more:

$$
W p_v=-J\tilde u,\qquad
u_{n+1}=\tilde u+M^{-1}J^Tp_v.
$$

Require $\lVert Ju_{n+1} \rVert_{\infty}\le\varepsilon_v$. This single tolerance is applied
numerically to all velocity rows, which mix translational and angular units.
Only after this check and state validation does the backend commit the step.

## 8. Hard contact

Hard contacts extend the bilateral formulation above with a nonnegative normal
impulse per contact point. The derivation starts with the frictionless convex
case; the friction extension below adds two tangential impulses. ADMM solves
the discrete problem to configured tolerances, not symbolically or in a fixed
number of iterations.

### Geometry and the coupled problem

A `HardContact` stores two body IDs, a shared world-space application point, an
A-to-B unit normal, and a signed gap $g$ (negative in penetration). Its Jacobian
row measures relative normal point velocity, $v_n=J_n u$. Using the same application
point for both bodies gives equal-and-opposite forces and conserves total angular
momentum under the contact impulse. The Coal adapter supplies the contact midpoint.

Stack the joint and contact rows into $J=[J_b;J_n]$ and the multipliers into
$p=[p_b;p_n]$. Joint multipliers are unrestricted; contact impulses satisfy
$p_n\ge0$. At a velocity solve, define

$$
b_b=-J_b u^{\ast},\qquad
b_n=-J_n u^{\ast}-\frac{\max(g-\varepsilon_x,0)}{h}.
$$

The positive-gap allowance lets nearby separated bodies approach the surface;
it does not glue them together at the query margin. At state initialization there
is no timestep, so only touching/penetrating contacts participate in velocity
projection, with zero allowance.

The coupled problem is

$$
\min_{p_b\in\mathbb R^{m_b},\ p_n\ge0}
\frac12p^TWp-b^Tp,\qquad W=JM^{-1}J^T.
$$

Its optimality conditions are

$$
(Wp-b)_b=0,\qquad
p_n\ge0,\quad (Wp-b)_n\ge0,\quad
p_{n,i}(Wp-b)_{n,i}=0.
$$

Thus a contact either carries a compressive impulse with zero allowed closing
residual, or has zero impulse and can separate. The joint and contact blocks are
coupled through $W$; an impact on a linked body propagates through the mechanism.
With no contact rows, the original rank-aware direct joint solve is used.

### ADMM iterations

[admm.hpp](admm.hpp) uses the same diagonal scaling $p=Dz$ as the joint solve.
Let $H=DWD$, $c=Db$, and $K$ be the product of free joint coordinates and
nonnegative contact coordinates. With scaled dual iterate $y$, ADMM repeats

$$
(H+\rho\mathbf{1})x^{k+1}=c+\rho(z^k-y^k),
$$

$$
z^{k+1}=\Pi_K(x^{k+1}+y^k),\qquad
y^{k+1}=y^k+x^{k+1}-z^{k+1}.
$$

Projection leaves bilateral entries unchanged and clamps normal entries to zero
from below. The shifted matrix factorization is reused until the penalty changes.
Every 25 iterations, scaled consensus and dual residuals are compared. A ratio
above ten doubles or halves the penalty, bounded to $[10^{-8},10^8]$; the scaled
dual is rescaled and the matrix refactored. The shift $\rho$ is an algorithmic penalty; it does not add
compliance to the physical contact law.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    padding: 24
    diagramPadding: 24
---
flowchart TD
    A["Assemble coupled W and<br/>right-hand side"] --> B["Scale and factor H plus rho<br/>times identity"]
    B --> C["Solve linear subproblem for x"]
    C --> D["Project: free joint entries,<br/>nonnegative contact entries"]
    D --> E["Update scaled dual iterate"]
    E --> F{"Consensus, dual change,<br/>feasibility and<br/>complementarity converged?"}
    F -->|Yes| G["Return body velocity or<br/>position correction"]
    F -->|No| H{"Iteration budget remains?"}
    H -->|Yes| R["Balance residuals every 25<br/>iterations; refactor if<br/>penalty changes"]
    R --> C
    H -->|No| X["Throw; do not commit simulator<br/>state"]
```

#### Why update and check the dual variable?

ADMM keeps two copies of the impulse vector: `x` from the coupled quadratic
solve and `z` from the constraint projection. They must agree at convergence.
The scaled dual variable `y` is the multiplier for this agreement condition,
not another physical contact impulse. Its update accumulates their mismatch:

```text
y_next = y + x_next - z_next
```

That accumulated mismatch feeds back into the next quadratic solve through
`rho * (z - y)` and into the projection through `x + y`. It makes the two
subproblems account for their disagreement instead of repeatedly returning
incompatible answers. Coulomb mode additionally uses the contact components of
the dual iterate to update the de Saxce correction.

The implementation checks two different splitting residuals, expressed in
physical coordinates:

$$
r_{\mathrm{primal}} = \lVert D(x-z) \rVert_{\infty},
$$

$$
r_{\mathrm{dual}} = \lVert \rho D^{-1}(z^{k}-z^{k-1}) \rVert_{\infty}.
$$

The infinity norm is the largest absolute component. The **primal residual**
checks whether the two impulse copies agree. The **dual residual** checks
whether the projected impulse is still changing, with penalty and coordinate
scaling applied; it is not the change in `y`. Agreement alone is insufficient
if the iterates are still moving, and a stationary projection alone does not
establish agreement. For the convex QP, the dual residual measures the
stationarity defect induced by the splitting.

The solver also checks bilateral equality residuals, contact feasibility, and
complementarity; frictional solves include the selected friction law's residual.
These physical checks are especially important for the nonlinear Coulomb mode.
All required checks must meet their tolerances. In velocity solves the splitting
residuals have impulse and velocity units, respectively, while the contact
complementarity product has impulse-times-velocity units. These checks share
numerical tolerances despite their different units. Solves start from zero;
there is no persistent warm start or cached factorization across timesteps.

### Position correction and newly detected impacts

Position assembly solves the analogous minimum-mass correction with
$J_b\delta=-\phi_b$ and $g+J_n\delta\ge0$. Its impulse-space dual uses
$b=[-\phi_b;-g]$ with the same nonnegative contact multipliers. These multipliers
are position corrections, not physical impulses.

The line search reevaluates geometry at each trial pose and includes maximum
penetration in its merit function. This avoids correcting joints and contacts
independently and undoing one another's work. Before position correction, penetrating
contacts receive a coupled impact velocity solve at the candidate poses. This avoids
losing an impact when nonlinear pose correction moves the body outside the query
margin. After positions converge, the final velocity solve again enforces both joint
and contact conditions at the corrected poses.

A discrete collision query cannot guarantee detection of a fast object crossing
an entire thin obstacle between samples. There is no continuous collision detection.
The solver does not enforce restitution or joint limits.
Tires and any deliberately compliant contacts continue to use their force models;
do not register the same response as both a penalty contact and a hard contact.

### Circular Coulomb friction and the convex alternative

`HardContact::friction` is a finite, nonnegative coefficient, defaulting to zero.
For a uniform pair coefficient, Coal accepts `world.hard_contacts(state, margin, mu)`.
For heterogeneous contacts, assign each returned contact's coefficient in the callback.
There is no material mixing policy or separate static/dynamic coefficient yet.

Each frictional velocity solve stacks bilateral rows followed by contact blocks
ordered normal, tangent 1, tangent 2. Tangents form an orthonormal world frame and
both bodies use the same application point. Zero-friction contacts in a mixed
solve have zero tangential impulse. Position correction still uses normal rows
only; it does not create tangential position constraints.

Let `u = W*p - rhs` be post-impulse contact velocity, including the existing normal
gap allowance. The circular impulse cone is `K_mu = {p_n >= 0, |p_t| <= mu*p_n}`.
The default `FrictionModel::Coulomb` solves the NCP

```
p in K_mu,  u + Gamma(u) in dual(K_mu),  dot(p, u + Gamma(u)) = 0
Gamma(u) = (mu * norm(u_t), 0, 0)
```

This gives normal complementarity and maximum-dissipation stick/slip friction.
`FrictionModel::ConvexCone` instead sets Gamma to zero and solves the associated
convex quadratic program over the same circular cones. During sliding its normal
velocity can be positive: the relaxation can produce artificial separation. It is
an explicit alternative contact model, not a fallback that silently changes physics.

Both modes use the same ADMM implementation. All three coordinates of each contact
share a diagonal scale, preserving the circular cone. A small algorithmic proximal
term (1e-6 in scaled coordinates) shifts the linear system and also contributes the
previous unconstrained iterate to the right-hand side; it cancels at convergence
and is not physical compliance. Coulomb mode updates the de Saxce term using the
unscaled dual velocity estimate on every iteration. Convex mode omits that update.
The existing residual-balanced penalty adaptation is shared by both modes.

Stopping requires consensus, dual change, bilateral feasibility, dual-cone
feasibility, complementarity, and the physical-coordinate cone natural-map residual
`p - project_K(p - u - Gamma(u))` to meet tolerance. Frictional velocity
solves use the minimum of `friction_tolerance` (default 1e-8) and
`velocity_tolerance`; normal-only position solves retain `contact_tolerance`. The NCP has no general global
convergence guarantee; exhausted iterations throw and do not commit the candidate
state. Convex-mode convergence checks use its own law rather than Coulomb's law.
The existing shared numerical tolerance still mixes physical units.

```cpp
SolverOptions options;
options.friction_model = FrictionModel::Coulomb; // default
// Select FrictionModel::ConvexCone explicitly to use the relaxation.
Simulator sim(model, options);
sim.set_contact_callback([&](const Model &, const State &state, double margin) {
  return world.hard_contacts(state, margin, 0.4);
});
```

`ContactReport::impulses` remains the normal-impulse vector. `tangent_impulses`
contains one world-space tangential impulse on body B per column, aligned with
`contacts`; it is zero for frictionless solves. `friction_error` reports the cone
natural-map residual for the selected law. Add normal and tangential vectors when
computing full contact wrenches. All three velocity-solve phases report them.
There is no separate torsional or rolling-friction row; separated point contacts
can nevertheless oppose yaw through their tangential forces.

Tests cover analytic cone projection, the differing NCP/convex sliding solutions,
coupled bilateral and mixed-coefficient blocks, no-contact-force separation,
static loads, oblique sliding deceleration and stopping distance, inclined planes,
spin damping, and transactional convergence failure. Frictionless regression tests
exercise the original scalar solve.

The de Saxce/proximal iteration follows the formulation in
[Carpentier, Le Lidec, and Montaut, RSS 2024](https://roboticsproceedings.org/rss20/p108.pdf),
Algorithm 1. Our penalty adaptation remains residual-based; this is not a complete
port of Kamino's implementation or its spectral penalty policy.

The offset T demo at mu=0.1 converges with the default 20,000-iteration budget in
Coulomb mode. Convex mode requires a larger budget on this redundant patch; the
complete two-second rollout was verified with 100,000 iterations allowed per
solve. These are limits, not mandatory iteration counts. A convex formulation
does not guarantee faster convergence for this implementation. There is no
persistent warm start yet.

### API, diagnostics, and example

```cpp
collision::World world(sim.model());
world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
world.add(body, std::make_shared<coal::Box>(.2, .2, .2));
sim.set_contact_callback([&](const Model &, const State &state, double margin) {
  return world.hard_contacts(state, margin);
});
```

Include `rapide/collision/coal.hpp` and `rapide/simulator.hpp`, and link
`rapide_collision`. The world must outlive the callback. Installing the callback
assembles the current state immediately; failure preserves the previous callback
and state. ABA rejects hard-contact callbacks. Custom geometry providers can return
`HardContact` arrays without depending on Coal. They must report all penetrations
and near contacts within the requested margin, use the supplied candidate state,
and avoid simulation side effects: queries repeat during projection and backtracking.

The Coal adapter uses a distance broad-phase traversal for positive margins and a
collision query with the corresponding security margin. Reported gaps remain true
geometric gaps, rather than margin-adjusted penetration. This finds separated
pairs within the margin even when their unexpanded AABBs do not intersect.

For box/plane and cylinder/plane pairs, Rapide expands the hard-contact query into
a manifold using [plane_manifold.hpp](../collision/plane_manifold.hpp):

| Geometry | Representative normal contacts |
|---|---|
| Box face | Four nearby vertices; tilted edges/corners naturally leave two/one |
| Cylinder side | Both ends of the lowest axial line, filtered by their individual gaps |
| Cylinder end cap | Eight rim samples when nearly parallel to the plane, plus the exact lowest rim point if distinct |

Box generation checks all eight vertices, so deeply intersecting initial guesses can
produce more than four candidates. Cylinder points are regenerated at every query;
the material points under a rolling cylinder change. Every point uses its own true
gap and the midpoint of its shape witness and its projection onto the plane. Plane
orientation, offset, collider-local transforms, COM offsets, and reversed pair order
are respected. A two-sided plane chooses the side containing the shape center.

The end-cap polygon is an approximation to a continuous disk; it slightly
underestimates the support region between rim samples. Unsupported geometry pairs
and swept-sphere-inflated primitives retain the ordinary Coal contact output.
Box-box clipping, general convex manifolds, persistent matching, and warm starts
are not implemented. The raw `World::contacts` penalty path does not expand its
contacts, so this change does not multiply penalty stiffness.

The solver keeps redundant normal rows. Four coplanar box contacts have rank three;
their impulse split need not be unique. Tests check net wrench, nonpenetration, and
motion rather than a particular per-point distribution. Multiple normal contacts
resist tipping, but frictionless contacts do not resist spin about the plane normal.

`report.contact` records the pre-integration velocity solve; `report.contact_impact`
records newly detected penetrating impacts before pose correction;
`report.contact_projection` records the final velocity solve. Each contains the actual contact geometry,
aligned normal `impulses`, `iterations`, `primal_error`, `dual_error`, and
`complementarity_error`. They are separate because the contact set can change.
Initialization can populate `contact_impact` and `contact_projection`. Position-correction multipliers
are not included. `penetration_error` is final maximum penetration, while
`contact_velocity_error` is the maximum violation of the normal velocity condition
including the positive-gap allowance. Existing `rank`, `constraint_rows`, and joint
impulse arrays remain bilateral diagnostics.

| Option | Default | Meaning |
|---|---:|---|
| `contact_margin` | $10^{-6}$ m | Distance within which geometry queries supply contact candidates |
| `contact_tolerance` | $10^{-11}$ | ADMM convergence threshold, further tightened if pose/velocity tolerances require it |
| `contact_admm_penalty` | 1 | Initial positive ADMM penalty in the diagonally scaled system |
| `friction_tolerance` | $10^{-8}$ | Frictional velocity-solve tolerance, capped by `velocity_tolerance` |
| `friction_model` | `Coulomb` | Coulomb NCP or explicit `ConvexCone` relaxation |
| `max_contact_iterations` | 20000 | Iteration limit per mixed linear solve |

Run the frictionless drop-and-slide box demo, then use the existing Meshcat viewer:

```bash
cmake --build --preset conan-release --target hard_contact_rollout
./build/Release/hard_contact_rollout --record /tmp/hard-contact.json > /tmp/hard-contact.csv
python tools/viewer/view_recording.py --recording /tmp/hard-contact.json --open
```

The box drops onto a rigid plane, stops vertically without a spring, and keeps its
horizontal velocity because friction is absent. Coal support must be enabled to
build this example. [Hard-contact tests](../../test/test_hard_contact.cpp) cover
impacts, separation, load transfer through joints, closed loops, duplicate contacts,
stacking, off-center impulses, and transactional failure; the
[Coal tests](../../test/test_collision.cpp) exercise the geometry adapter.
[Manifold tests](../../test/test_manifold.cpp) cover rotated geometry, asymmetric
loading, tipping, rolling, cap support, and a tilted cylinder drop.

## 9. Initialization, diagnostics, and limits

Construction assembles `model.initial_state`. `sim.set_state(state)` uses the same
position and velocity projection, without advancing or resetting time. Supply a
reasonable geometric guess; the routine finds joint compatibility, not force
balance. It does not find suspension sag or a static tire/contact equilibrium.
The original `model.initial_state` remains the authored guess; `sim.state()` is the
accepted, assembled state. Failed state assignments and steps preserve the previous
accepted simulator state.

Default settings in [SolverOptions](../backend.hpp):

| Setting | Default | Meaning |
|---|---:|---|
| `position_tolerance` | $10^{-9}$ m | Maximum absolute linear residual component |
| `orientation_tolerance` | $10^{-9}$ rad | Maximum absolute angular residual component |
| `velocity_tolerance` | $10^{-8}$ | Maximum absolute component of $Ju$ |
| `rank_threshold` | $10^{-10}$ | Relative rank threshold for the scaled decomposition |
| `max_translation_correction` | 0.1 m | Per-body cap used to choose the initial trial fraction |
| `max_rotation_correction` | 0.25 rad | Per-body cap used to choose the initial trial fraction |
| `max_projection_iterations` | 30 | Maximum accepted position-correction iterations |

`StepReport` records:

- `constraint_rows` and `rank`: row count and numerical rank at the final configuration.
- `projection_iterations`: accepted position corrections, excluding rejected trials.
- `position_error`, `orientation_error`, `velocity_error`: final maximum-component residuals.
- `constraint_impulses`: multipliers from the pre-integration velocity solve.
- `impact_impulses`: bilateral multipliers from the pre-correction impact solve.
- `projection_impulses`: multipliers from the final velocity projection, **not** the position corrections.

Dividing `constraint_impulses` by the timestep gives a timestep-averaged joint
reaction estimate in the chosen row coordinates. Individual reactions are not
uniquely determined for redundant constraints. For joint-only models, projection
multipliers describe numerical corrections.
With hard contacts, the post-integration solve may also contain newly detected
impacts; contact impulses and their geometry are reported separately.

The current solver is first order and is not energy-conserving. It handles bilateral
joints and hard contacts with optional Coulomb friction; tires and compliant
collisions supply external forces. Joint limits, restitution, and continuous
collision detection remain unimplemented. Dense Jacobians, constraint matrices, and
factorizations are rebuilt and allocated during solves. Preallocation, sparse
structure, and performance benchmarking remain future work.

## Code map

| File/function | Responsibility |
|---|---|
| [Simulator::step](../simulator.hpp) | Force assembly, backend dispatch, time advancement |
| [MaximalBackend::advance](backend.hpp) | Velocity prediction, joint impulses, pose integration, assembly |
| [MaximalBackend::assemble](backend.hpp) | Nonlinear position projection and final velocity projection |
| [MaximalBackend::solve](backend.hpp) | Scaled, rank-aware constraint-space solve |
| [solve_contact_admm](admm.hpp) | Coupled joint/contact ADMM: nonnegative QP, convex friction-cone QP, or Coulomb nonlinear complementarity |
| [assemble_contacts](contact.hpp) | Validate geometry and assemble normal velocity Jacobians |
| [assemble_constraints](constraints.hpp) | Joint residuals and analytic Jacobians |
| [retract](state.hpp) | Pose increments and angular-velocity transport |
| [Shared integration helpers](../integration/configuration.hpp) | Linear and quaternion updates |
| [Maximal tests](../../test/test_maximal.cpp) | Loop closure, redundant constraints, Jacobians, projection, and failure behavior |
