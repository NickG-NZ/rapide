# Joint controllers and walking

Working notes, 21 December 2026.

## Why

Passive robots fold within a second, so the
[500 and 2,000-step rollouts](validation/long-rollout-rtx/protocol.md)
say little about either engine. Long comparisons need robots that stand
and walk.

## Joint drive

`JointDrive` is an implicit PD servo with optional armature on a
revolute or prismatic coordinate. It adds one compliant velocity row
per driven joint:

    J v_next + impulse / k = bias
    k = dt (dt stiffness + damping) + armature
    bias = (dt (damping target_rate - stiffness error) + armature rate) / k

An optional effort limit bounds the servo torque. The row's impulse is
then clamped to dt times the limit, and the row holds only while the
impulse is inside that bound. With armature the drive uses two rows on
the same axis, an unbounded one for the rotor and a bounded one for the
servo, as Kamino does. On the CPU, ANYmal C walks unchanged with an
80 N m limit, averages 0.96 m/s at 40 N m and collapses at 20 N m.

The CPU maximal backend supports it through `Simulator::set_joint_drive`.
`BatchSimulator::set_joint_drives` and `set_joint_targets` support
revolute drives in `step_with_contacts`.

## Walking policy

The ANYmal C velocity policy comes from
`anybotics_anymal_c/rl_policies/anymal_walking_policy_physx.onnx` in
Newton Assets `aec0b5b`, Apache-2.0. `tools/export_policy.py` writes it
to `examples/models/robots/anymal_c.policy`. It is a 48-128-128-128-12
ELU network at 50 Hz. Gains are 150 N m/rad and 5 N m s/rad with 0.06
kg m^2 of armature, as in Newton's `example_robot_anymal_c_walk.py`,
which also exists in the pinned Steel revision.

Newton Assets has no H1 policy. Its G1 policies drive 29 or 37 joints
on other model files. `unitree_rl_gym` (BSD-3-Clause) ships leg-only
G1 and H1 policies in `deploy/pre_train`, which have not been tried.

## Results

[Raw results](validation/walk-rtx/)

**CPU.** `anymal_walk` tracks a 1 m/s command for 20 s at a 1 ms step
with only the four foot spheres colliding. The base covers 19.4 m
forward and 6.4 m sideways, and its vertical axis stays within 6
degrees of upright. A 5 ms
step and a zero command also hold. The full-system ADMM averages 231
iterations per step.

**CUDA.** `gpu_foot_benchmark --walk 10 4096` walks 4,096 worlds on
RTX PRO 6000 for 10 s at a 1 ms step with no falls. World w is commanded
at 0.4 + 0.1 (w mod 8) m/s, so the batch holds eight distinct
trajectories. After the first 0.5 s it averages 5.31 million
world-steps/s (4.10 to 5.77 million per 100 steps), against 8.4 million
for passive ANYmal C over 200 steps in the same build. Sampled every
100 steps, the mean is 3.9 ADMM iterations and the peak 201. The policy
runs on the host and adds 0.96 ms per step, which the rate excludes.

Three assemblies of the drive rows have run this walk:

| Drive rows | World-steps/s | Notes |
| --- | ---: | --- |
| [Dense](validation/walk-rtx/dense/), all 84 rows in ADMM | 2,300 | 64 worlds, stalls at step 1,420 |
| [General elimination](validation/walk-rtx/general/) | 4.52 million | six rows per hinge, row list |
| Six-row hinge kernels | 5.31 million | FP64 elimination |

The hinge kernels are built twice from one source, for five and six
rows per hinge, in the namespaces `hinge5` and `hinge6`. The batch uses
the six-row build when every joint is a hinge with one drive that has
no effort limit. With FP32 elimination first, as the five-row build
does, the same walk ran at 3.65 million because 12 to 25% of worlds
accepted the FP32 result. The six-row build therefore eliminates in
FP64. Whether that acceptance rate is inherent to a driven, moving
robot is not established. G1 with 23 driven hinges needs 138 rows,
above the 128-row limit.

Drives with an effort limit still use the dense path and stall at
steps 577 (80 N m) and 175 (40 N m). `test_cuda` checks the drive
impulse of one hinge against the analytic update for each combination
of armature and limit. All 58 cases pass, and the
[200-step foot rates](validation/walk-rtx/feet-extended.csv) of the
five-row build are unchanged.

## Next

1. Eliminate effort-limited rows as interior rows, then check the
   recovered impulses against their bounds and fall back per step, as
   Kamino's effort-limit condensation does.
2. Run the policy on the device and vary heading and lateral commands.
3. Run the same policy in the Steel and Kamino harnesses and compare.
4. Add body-ground collision or a fall test for long runs.
