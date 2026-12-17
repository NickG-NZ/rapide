# Gravity compensation for the torso four-bar

The torso hangs on a four-bar linkage. One motor drives the **opening joint**, which is the input link's pivot on the hip-roll carrier. The motor torque is

$$
\tau \;=\; \underbrace{K\,(q_\text{target}-q) \;-\; D\,\dot q}_{\text{PD feedback}} \;+\; \underbrace{\tau_g(q)}_{\text{gravity feedforward}},
\qquad \tau \text{ clamped to } \pm\tau_\text{max}
$$

Here $q$ is the opening angle. This note derives $\tau_g$ and shows how the code computes it (`robot_bike_control` in `examples/models/robot_bike.hpp`).

## 1. Why a feedforward term

Without $\tau_g$, gravity pulls on the torso with some torque $-\tau_g(q)$ about the opening joint. The PD loop can only push back by sitting off target. At rest the joint settles where

$$
K\,(q_\text{target}-q) = \tau_g(q)
\quad\Rightarrow\quad
q - q_\text{target} = -\frac{\tau_g(q)}{K}.
$$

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

- The input tip is the input link's vector rotated by $q$ about the axle (carrier $y$): $\;\mathbf a(q) = R_y(q)\,\boldsymbol\ell_0$.
- The follower tip $\mathbf d(q)$ must lie at distance $L_f$ from the fixed follower pivot $\mathbf b$, and at distance $L_c$ (the coupler length) from $\mathbf a$. The two circles meet in two points, and the code picks the authored rearward branch.
- The torso orientation $R_u(q)$ comes from the coupler direction $\mathbf a - \mathbf d$.

All positions are in the **carrier frame**, measured from the opening pivot.

## 3. Potential energy as a function of $q$

Define the mass-weighted centre-of-mass sum in the carrier frame:

$$
\mathbf C(q) \;=\; m_\ell\,\frac{\mathbf a(q)}{2}
\;+\; m_f\,\frac{\mathbf b + \mathbf d(q)}{2}
\;+\; m_u\big(\mathbf a(q) + R_u(q)\,\mathbf c_u\big)
$$

This is `weighted_com` in the code. Each term is a link mass times the position of its centre of mass. The coupler-and-torso body's frame origin sits at the input tip, which is why its term is $\mathbf a + R_u\mathbf c_u$.

The carrier is tilted by the bike's lean and the hip roll. Let $R_c$ be its world orientation and $\hat{\mathbf z}$ the world up vector. The gravitational potential of the linkage is

$$
V(q) \;=\; g\,\hat{\mathbf z}\cdot\big(\mathbf p_c + R_c\,\mathbf C(q)\big) + \text{const},
$$

where $\mathbf p_c$ is the opening pivot's world position. Of these, only $\mathbf C$ depends on $q$.

## 4. Virtual work: the torque is $dV/dq$

Take a small virtual change $\delta q$ with the carrier held fixed. Only two kinds of force do work on the linkage:

- the motor torque $\tau$ at the opening joint;
- gravity on each link.

The forces at the three passive revolute joints and at the loop-closure joint are internal constraint forces. They do no net work on a motion the mechanism allows. Static balance therefore needs

$$
\tau\,\delta q \;=\; \delta V
\quad\Longrightarrow\quad
\boxed{\;\tau_g(q) \;=\; \frac{dV}{dq} \;=\; g\;\hat{\mathbf z}\cdot R_c\,\frac{d\mathbf C}{dq}\;}
$$

That is the whole formula. It is the generalised gravity force of the closed one-degree-of-freedom mechanism.

### Why not the usual open-chain formula

The usual way to compensate gravity at a serial joint is to sum $\mathbf r_i \times m_i\mathbf g$ over the bodies **outboard** of that joint. That is wrong here. Part of the torso's weight goes to ground through the follower link, and the motor never carries it. The open-chain sum assumes the motor carries all of it, and it also assigns torques to the passive follower and coupler joints, which have no motors. The derivative of $V$ along the closed mechanism splits the load correctly between the motor and the follower without solving for any constraint forces. The code comment says the same: *"Differentiate gravitational potential along the CLOSED mechanism, not an open-chain subtree: passive follower/coupler torques are zero."*

## 5. How the code evaluates it

$d\mathbf C/dq$ comes from a central finite difference through the closure solver:

$$
\frac{d\mathbf C}{dq} \;\approx\; \frac{\mathbf C(q+\varepsilon) - \mathbf C(q-\varepsilon)}{2\varepsilon},
\qquad \varepsilon = 10^{-5}\ \text{rad},
$$

The truncation error is $O(\varepsilon^2)$. Differentiating the circle intersection by hand would be messy, so this avoids it. The derivative is rotated into the world frame, and its vertical part is scaled by $g$:

```cpp
const Vec3 derivative = (weighted_com(q + eps) - weighted_com(q - eps)) / (2 * eps);
efforts[i] += 9.81 * (state.bodies[bike.carrier].pose.orientation * derivative).z();
```

$\mathbf C$ is computed in the carrier frame and rotated by the carrier's **current** orientation $R_c$. So the feedforward stays correct as the bike leans and the hip roll tilts the carrier. If the carrier tips over, $d\mathbf C/dq$ points somewhere else relative to gravity, and $\tau_g$ changes to match.

## 6. What it does not cover

- **Statics only.** $\tau_g$ balances gravity at rest. It does not include the linkage's own inertial and Coriolis terms, $M(q)\ddot q + \tfrac12 M'(q)\dot q^2$. It also ignores the frame's acceleration, which acts like extra gravity: on landing, the frame decelerating upward makes the torso effectively several $g$ heavy. The PD loop absorbs all of that, which is why the torso bounces at touch-down.
- **Ideal model.** The calculation uses the model's own masses and geometry. On hardware, any error in those shows up as a small steady offset that the PD loop corrects.
- **Torque limit.** The feedforward is added **before** the clamp to $\pm\tau_\text{max}$. Near the limit, gravity compensation and feedback compete for the same torque.

## 7. The hip-roll joint, for comparison

The hip-roll joint (actuator 2) rotates the whole carrier with the four-bar rigidly attached. For rotation about that axis the linkage behaves as one rigid subtree, so the open-chain formula is exact there:

$$
\tau_{g,\text{roll}} \;=\; -\,\hat{\mathbf n}\cdot\!\!\sum_{i\,\in\,\{\text{carrier, input, follower, coupler+torso}\}}\!\!(\mathbf p_i - \mathbf p_\text{pivot})\times m_i\,\mathbf g,
$$

where $\hat{\mathbf n}$ is the roll axis and $\mathbf g = (0,0,-9.81)$. This is the term the code subtracts for `i == 2`. It is the same principle as the opening joint: the hip roll moves every one of these bodies together, so summing over the subtree is the same as differentiating $V$.
