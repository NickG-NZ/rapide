# Gravity compensation for the torso four-bar

The torso hangs on a four-bar linkage. One motor drives the **opening joint**, which is the input link's pivot on the hip-roll carrier. The motor torque is

$$
\tau \;=\; \underbrace{K\,(q_\text{target}-q) \;-\; D\,\dot q}_{\text{PD feedback}} \;+\; \underbrace{\tau_g(q)}_{\text{gravity feedforward}},
\qquad \tau \text{ clamped to } \pm\tau_\text{max}
$$

- $\tau$: motor torque at the opening joint (N·m)
- $q$, $\dot q$: opening angle (rad) and its rate (rad/s)
- $q_\text{target}$: opening angle commanded by the hop/tuck controller
- $K$, $D$: PD stiffness (N·m/rad) and damping (N·m·s/rad); 12000 and 300 in the jump runs
- $\tau_g(q)$: torque that holds the linkage still against gravity
- $\tau_\text{max}$: motor torque limit (450 N·m in the jump runs)

This note derives $\tau_g$ and shows how the code computes it (`robot_bike_control` in `examples/models/robot_bike.hpp`).

## 1. Why a feedforward term

Without $\tau_g$, gravity pulls on the torso with some torque $-\tau_g(q)$ about the opening joint. The PD loop can only push back by sitting off target. At rest the joint settles where

$$
K\,(q_\text{target}-q) = \tau_g(q)
\quad\Rightarrow\quad
q - q_\text{target} = -\frac{\tau_g(q)}{K}.
$$

- Left: at rest ($\dot q = 0$), the PD torque alone must equal the gravity load $\tau_g$
- Right: the resulting steady-state error (sag) of the opening angle

So the torso sags by $\tau_g/K$, and that sag changes with $q$ and with how far the bike is leaning. If the motor supplies $\tau_g(q)$ directly, the static error is zero for any $K$. The PD loop then only answers to tracking errors and disturbances such as landing loads. That lets $K$ and $D$ be chosen for compliance and response rather than for holding up the 27 kg coupler-and-torso body.

## 2. The linkage has one degree of freedom

The four bodies of the loop are:

| Body | Mass | Centre of mass |
|---|---|---|
| Hip-roll carrier (ground link) | n/a | n/a |
| Input link (driven by the motor, length 0.40 m) | $m_\ell = 3$ kg | midpoint of the input link |
| Follower link | $m_f = 1.5$ kg | midpoint of the follower link |
| Coupler + torso (one rigid body) | $m_u = 2 + 25 = 27$ kg | offset $\mathbf c_u$ in the coupler frame |

The loop closes, so once $q$ is fixed everything else is fixed. `robot_linkage_pose(q)` solves the closure by intersecting two circles:

- **Input tip:** $\;\mathbf a(q) = R_y(q)\,\boldsymbol\ell_0$
  - $\boldsymbol\ell_0$: input link vector at $q = 0$ (0.40 m long, pointing 160° from carrier $x$; `lower_tip`)
  - $R_y(q)$: rotation by $q$ about the axle (carrier $y$)
- **Follower tip** $\mathbf d(q)$: the point that is both
  - $L_f$ from $\mathbf b$, where $\mathbf b$ is the follower's fixed pivot on the carrier and $L_f$ the follower length
  - $L_c = 0.12$ m (the coupler length) from $\mathbf a$
  - Two circles give two solutions; the code takes the authored rearward branch.
- **Torso orientation** $R_u(q)$: rotation of the coupler-and-torso body, set by the coupler direction $\mathbf a - \mathbf d$.

All positions are in the **carrier frame**, measured from the opening pivot.

## 3. Potential energy as a function of $q$

Define the mass-weighted centre-of-mass sum in the carrier frame:

$$
\mathbf C(q) \;=\; m_\ell\,\frac{\mathbf a(q)}{2}
\;+\; m_f\,\frac{\mathbf b + \mathbf d(q)}{2}
\;+\; m_u\big(\mathbf a(q) + R_u(q)\,\mathbf c_u\big)
$$

- $\mathbf C(q)$: sum of mass × centre-of-mass position over the three moving links (kg·m, carrier frame)
- $m_\ell\,\mathbf a/2$: input link, centre of mass at its midpoint
- $m_f(\mathbf b + \mathbf d)/2$: follower link, centre of mass midway between its pivot and tip
- $m_u(\mathbf a + R_u\mathbf c_u)$: coupler-and-torso body; its frame origin is at the input tip $\mathbf a$, and $\mathbf c_u$ is its centre of mass in that frame

This is `weighted_com` in the code. The carrier is tilted by the bike's lean and the hip roll. The gravitational potential of the linkage is

$$
V(q) \;=\; g\,\hat{\mathbf z}\cdot\big(M\,\mathbf p_c + R_c\,\mathbf C(q)\big) + \text{const},
$$

- $V(q)$: gravitational potential energy of the three moving links (J)
- $g$: 9.81 m/s²
- $\hat{\mathbf z}$: world up vector
- $M = m_\ell + m_f + m_u$: total moving mass
- $\mathbf p_c$: world position of the opening pivot
- $R_c$: world orientation of the carrier (includes lean and hip roll)

Only $\mathbf C$ depends on $q$.

## 4. Virtual work: the torque is $dV/dq$

Take a small virtual change $\delta q$ with the carrier held fixed. Only two kinds of force do work on the linkage:

- the motor torque $\tau$ at the opening joint;
- gravity on each link.

The forces at the three passive revolute joints (one of which closes the loop) are internal constraint forces. They do no net work on a motion the mechanism allows. Static balance therefore needs

$$
\tau\,\delta q \;=\; \delta V
\quad\Longrightarrow\quad
\boxed{\;\tau_g(q) \;=\; \frac{dV}{dq} \;=\; g\;\hat{\mathbf z}\cdot R_c\,\frac{d\mathbf C}{dq}\;}
$$

- $\delta q$: small virtual change in opening angle, carrier held fixed
- $\tau\,\delta q$: work done by the motor
- $\delta V$: resulting change in gravitational potential
- $d\mathbf C/dq$: how fast the mass-weighted centre of mass moves as the linkage opens (carrier frame)
- $R_c\,d\mathbf C/dq$: the same in world axes; $\hat{\mathbf z}\cdot$ keeps its vertical part

That is the whole formula. It is the generalised gravity force of the closed one-degree-of-freedom mechanism.

### Why not the usual open-chain formula

The usual way to compensate gravity at a serial joint is to sum $\mathbf r_i \times m_i\mathbf g$ (body $i$'s gravity moment about the joint: $\mathbf r_i$ from the joint to its centre of mass, $m_i$ its mass, $\mathbf g$ the gravity vector) over the bodies **outboard** of that joint. That is wrong here. Part of the torso's weight goes to ground through the follower link, and the motor never carries it. The open-chain sum assumes the motor carries all of it, and it also assigns torques to the passive follower and coupler joints, which have no motors. The derivative of $V$ along the closed mechanism splits the load correctly between the motor and the follower without solving for any constraint forces. The code comment says the same: *"Differentiate gravitational potential along the CLOSED mechanism, not an open-chain subtree: passive follower/coupler torques are zero."*

## 5. How the code evaluates it

$d\mathbf C/dq$ comes from a central finite difference through the closure solver:

$$
\frac{d\mathbf C}{dq} \;\approx\; \frac{\mathbf C(q+\varepsilon) - \mathbf C(q-\varepsilon)}{2\varepsilon},
\qquad \varepsilon = 10^{-5}\ \text{rad}
$$

- $\varepsilon$: finite-difference step in opening angle
- $\mathbf C(q\pm\varepsilon)$: from re-solving the closure at the perturbed angles

The truncation error is $O(\varepsilon^2)$. Differentiating the circle intersection by hand would be messy, so this avoids it. The derivative is rotated into the world frame, and its vertical part is scaled by $g$:

```cpp
const Vec3 derivative = (weighted_com(q + eps) - weighted_com(q - eps)) / (2 * eps);
efforts[i] += 9.81 * (state.bodies[bike.carrier].pose.orientation * derivative).z();
```

$\mathbf C$ is computed in the carrier frame and rotated by the carrier's **current** orientation $R_c$. So the feedforward stays correct as the bike leans and the hip roll tilts the carrier. If the carrier tips over, $d\mathbf C/dq$ points somewhere else relative to gravity, and $\tau_g$ changes to match.

## 6. What it does not cover

- **Statics only.** $\tau_g$ balances gravity at rest. It does not include the linkage's own inertial and Coriolis terms, $I(q)\ddot q + \tfrac12 I'(q)\dot q^2$, where $I(q)$ is the linkage's effective inertia about the opening joint, $I'(q) = dI/dq$, and $\ddot q$ is the opening acceleration. It also ignores the frame's acceleration, which acts like extra gravity: on landing, the frame decelerating upward makes the torso effectively several $g$ heavy. The PD loop absorbs all of that, which is why the torso bounces at touch-down.
- **Ideal model.** The calculation uses the model's own masses and geometry. On hardware, any error in those shows up as a small steady offset that the PD loop corrects.
- **Torque limit.** The feedforward is added **before** the clamp to $\pm\tau_\text{max}$. Near the limit, gravity compensation and feedback compete for the same torque.

## 7. The hip-roll joint, for comparison

The hip-roll joint (actuator 2) rotates the whole carrier with the four-bar rigidly attached. For rotation about that axis the linkage behaves as one rigid subtree, so the open-chain formula is exact there:

$$
\tau_{g,\text{roll}} \;=\; -\,\hat{\mathbf n}\cdot\!\!\sum_{i\,\in\,\{\text{carrier, input, follower, coupler+torso}\}}\!\!(\mathbf p_i - \mathbf p_\text{pivot})\times m_i\,\mathbf g,
$$

- $\tau_{g,\text{roll}}$: gravity feedforward torque at the hip-roll joint
- $\hat{\mathbf n}$: hip-roll axis (world frame)
- $\mathbf p_i$, $m_i$: world centre of mass and mass of body $i$
- $\mathbf p_\text{pivot}$: a point on the hip-roll axis
- $\mathbf g = (0,0,-9.81)$ m/s²: gravity vector

This is the term the code subtracts for `i == 2`. It is the same principle as the opening joint: the hip roll moves every one of these bodies together, so summing over the subtree is the same as differentiating $V$.
