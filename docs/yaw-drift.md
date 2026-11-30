# Compound T angular-momentum investigation

Measured on 2026-11-25 before applying the correction described below.
Instrumentation and the controlled comparison ran against temporary copies of
the original maximal backend headers.

## Setup and measurements

The existing four-prism T drop was compared with the same solid represented by
two prisms: a 0.6 × 0.2 × 0.2 crossbar and a 0.2 × 0.4 × 0.2 stem. Both have mass
5 kg, authored COM (0, 0.08, 0), and COM inertia Izz = 0.2413333333 kg m².
Initial authored position is (0, 0, 0.6), orientation is the rotation vector
(0.15, -0.12, 0.2), and both velocities are zero. Gravity is (0, 0, -10).
Runs last two seconds with frictionless plane contact.

Instrumentation records total world angular momentum about the origin,
`sum(R * I_body * omega_body + position.cross(mass * velocity))`, at these stages:
start, force/gyroscopic velocity prediction, initial impulses, pose integration,
newly detected impact impulses, accepted position projection, and final impulses.
Rejected line-search trials are excluded. Linear motion is vertical in this case,
so the orbital contribution to Lz is zero.

For the four-prism body at dt = 0.001 s, cumulative changes in Lz are:

| Stage | ΔLz (kg m²/s) |
|---|---:|
| Force/gyroscopic prediction | −0.0383304802169 |
| Initial impulses | +2.73e−17 |
| Pose integration | +0.0383326068449 |
| Newly detected impact impulses | −6.38e−17 |
| Position projection | −0.00157263096924 |
| Final impulses | 0 |
| Total | −0.00157050434122 |

The first significant error occurs in position projection on zero-based step 298
(the step ending at 0.299 s): ΔLz = +0.000187594374448. Normal impulses preserve
Lz at each stage to roundoff. Gyroscopic prediction and pose integration must be
considered together: their large intermediate changes mostly cancel, leaving a
net +2.12662803e−6. Position projection dominates the final error.

## Mechanism and controlled comparison

`maximal::retract` rotates the pose and transports body-frame angular velocity
with `omega_new = dq.conjugate() * omega_old`. This preserves world angular
velocity, but rotates the world inertia tensor. Consequently, changing orientation
in a position correction generally changes world angular momentum without torque.

In an isolated comparison, only position-correction trials instead transported
COM angular momentum:

```
L_world = R_old * I_body * omega_old
omega_new = inverse(I_body) * transpose(R_new) * L_world
```

Physical pose integration and the impulse solver were unchanged.

| Prisms | dt (s) | Original final world yaw rate (rad/s) | Comparison yaw rate (rad/s) |
|---|---:|---:|---:|
| 4 | 0.001 | −0.00650761467 | +0.00000886622 |
| 2 | 0.001 | +0.00251085947 | +0.00000886640 |
| 4 | 0.0005 | −0.0102182768 | −0.00000316334 |
| 2 | 0.0005 | −0.00545718265 | −0.00000313008 |

The comparison reduces position-projection changes in Lz to roundoff. Remaining
error comes from the combined rotational integration stages. Merely halving the
timestep does not monotonically reduce the original error: discrete impact timing
and the resulting projection corrections also change.

Duplicate seam contacts are not necessary to produce the drift. Different contact
representations can change the projection history, but the offending mechanism is
the velocity transport during orientation correction, not a physical yaw moment
from vertical forces.

## Applied correction

Production position projection now uses `maximal::correct_poses`, separate from
physical timestep retraction. It preserves linear momentum and total angular
momentum for each corrected body. In addition to the orientation transport above,
it subtracts `delta_position.cross(mass * velocity)` from COM spin momentum to
compensate for the change in orbital angular momentum.

Regression coverage checks pure rotation, pure translation, and combined
corrections of an asymmetric moving body. The compound T regression covers both
two- and four-prism representations and requires final yaw below 2e-5 rad/s at a
1 ms timestep. This permits the separately measured integration error while
rejecting the previous pose-correction drift. Energy is not an invariant of this
numerical correction, and subsequent joint/contact velocity impulses still apply.
