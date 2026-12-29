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

## H1 walking and falling on whole-body contacts

2026-12-23. Raw results: [validation/h1-walk-rtx](validation/h1-walk-rtx).

**Policy.** `deploy/pre_train/h1/motion.pt` from
[unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b)
(BSD-3-Clause, copied beside the fixture). An LSTM of 64 units and two
affine layers, 41 observations, ten leg targets at 50 Hz, gains and
defaults from its MuJoCo deploy configuration, armature 0.01. It was
trained with the torso and arms welded. Here drives of 300 N m/rad
(torso) and 100 N m/rad (arms) hold them at zero, so all 19 hinges are
driven and the batch uses the six-row kernels.
`tools/export_policy.py h1` writes `h1.policy`.

**Contacts.** `tools/convert_robot_assets.py` now writes the URDF's
primitive collision shapes to `<robot>.shapes` (H1: 20 shapes, one per
link). On the CPU `examples/models/shapes.hpp` tests them against the
ground plane. On the GPU they go to `ShapeContacts`, with friction 0.8
and a 5 mm margin. There is no self-collision and Rapide has no joint
limits, so a fallen robot's limbs can pass through each other and fold
past their range.

**CPU** (`h1_walk`, 1 ms): 10 s at a 0.5 m/s command covers 4.25 m,
upright throughout, mean 767 ADMM iterations per step. With a 500 N
shove on the torso for 0.2 s at 2 s it is down by 2.8 s and thrashes
under the policy to 6 s; every step solves, deepest point 3.2 mm.

**GPU** (`gpu_h1_walk`, RTX PRO 6000, 1 ms, world w commanded
0.3 + 0.1 ((w / 8) % 4) m/s):

| Run | Result |
| --- | --- |
| [4,096 worlds, 10 s](validation/h1-walk-rtx/walk-4096.csv), 224-row build | none fell, one iteration per step, mean 2.65 million world-steps/s including collision; the policy on the host adds 1.6 ms per step |
| [64 worlds, 8 s](validation/h1-walk-rtx/fall-64-rows512.csv), 512-row build, shoved with 100 (w % 8) N at 3 s | 33 fell and thrashed to the end, 31 kept walking, at most 13 contacts per world; 14 steps missed the 2,000-iteration budget and 3 of those the 20,000 one |

The 4,096-world run predates the second pass and the wider correction
below. The harness retries a refused step with ten times the budget;
without that the fall stops at step 4,327.

**Solver changes this needed.** Each was found by replaying a refused
step on the CPU.

1. Step 1,192 of the walk, one foot rolling onto its toe edge while
   the other lands: eight points, reduced matrix of rank 12 in 24.
   2,000, 20,000 and 200,000 iterations ended at the same residual.
   The Newton correction solves it with a shift of 1e-4. That shift is
   now tried from iteration 200. Tried at iteration 25 it broke the
   oblique H1 landing test.
2. A solve that exhausts its budget now gets a second budget from zero
   with residual balancing only, because a plain ADMM converges on
   steps where the tuned schedule cycles.
3. A fallen robot with 11 points (33 rows) is past the 32-row path,
   which alone had the Newton correction. `refine_sliding` is the same
   correction for reduced systems of up to 22 contacts.
4. An arm resting on two rim points of each of two cylinders needs a
   shift of 1e-5, now also tried from iteration 200.

All 58 `test_cuda` cases pass with these. The working shift differed
on every sample (1e-4, 1e-6, 1e-5), so the fixed ladder is a stopgap.

## Next

1. Eliminate effort-limited rows as interior rows, then check the
   recovered impulses against their bounds and fall back per step, as
   Kamino's effort-limit condensation does.
2. Run the policy on the device and vary heading and lateral commands.
3. Run the same policy in the Steel and Kamino harnesses and compare.
4. Replace the ladder of Newton shifts with an adaptive
   regularization, so a fall needs no retries.
5. Joint limits and self-collision.

## Effort limits: unbounded first, bounded only where a drive saturates

Limited drives no longer force every world onto the full ADMM solve. Each
step solves all worlds on the eliminated path as if no drive had a limit. A
check kernel then computes every limited servo's impulse from the candidate
velocities and flags the worlds outside a limit. Only those worlds are solved
again with every joint row in ADMM and the limits as bounds
(`ContactWorkspace::only` masks the rest). The report of such a world is put
back into the usual row order and has `saturated_drives` set. The bounded
solve starts cold at `ContactSolverOptions::drive_limit_penalty`.

ANYmal C policy walk, 5 s, 1 ms steps, RTX PRO 6000 (raw files in
`validation/limits-rtx/`):

| Limit | Worlds | Bounded-solve penalty | Outcome | Mean world-steps/s |
| --- | ---: | ---: | --- | ---: |
| 80 N m | 64 | 0.3 | completes (stalled at step 577 before) | |
| 80 N m | 4,096 | 0.3 | completes, no sampled world saturated | 1.62 M |
| 40 N m | 4,096 | 0.3 | stalls at step 2,939; converges in 2,107 iterations with a larger budget | |
| 40 N m | 64 | 0.03 | completes, 155 mean iterations | 2,806 |
| 40 N m | 64 | 0.1 | stalls at step 3,980, 198 mean iterations | 2,313 |
| 40 N m | 64 | 0.3, 1, 3 | stall at step 2,613 (at step 175 before), 340 to 390 mean iterations | about 1,300 |

So the default penalty is 0.03. At 40 N m more than half the sampled worlds
saturate, and each of them pays for a full 84-row ADMM solve of hundreds of
iterations, so heavy saturation is still about a thousand times slower than
the fast path. The CUDA suite passes (58, 16 and 6 cases); the one-hinge
drive test checks the flag and the bounded impulse against the analytic servo
update.

Open: penalties below 0.03, the 4,096-world 40 N m walk at 0.03, H1 with leg
limits (limiting all 19 drives with armature needs 133 joint rows, over the
128 cap), G1, and keeping saturated worlds on the eliminated path by clamping
the saturated drives instead of solving all rows.

## Effort limits: hold saturated servos at their limit on the fast path

Uncommitted work on top of `59d480c`. It replaces the bounded ADMM solve
as the normal way a saturated world is handled; that solve remains as the
last resort.

A servo at its limit is a constant torque. Its drive row stays in place
with the armature alone as its stiffness (a 1e-9 kg m^2 rotor when the
drive has none) and the bias `rate + clamp * dt * limit / stiffness`, so the
six-row hinge layout and joint elimination are unchanged. `DriveInput::clamps`
holds -1, 0 or +1 per drive and world, and persists across steps.

Each step:

1. Solve every world with the current clamp set.
2. `check_drive_limits` computes what the servo law asks for at the
   candidate rates. A free servo outside its limit is held; a held servo
   is released when the law asks for less. A 1e-7 relative margin keeps
   rounding at the limit from switching a servo back and forth.
3. If any world's set changed, solve the whole batch again, up to
   `drive_limit_passes` (4) extra solves.
4. Worlds still changing get the bounded ADMM solve.

A re-solve runs every world, not only the changed ones. Masking them needs
a check in each kernel of the eliminated path, starting with
`predict_bodies`, which overwrites the candidate state.

### Results (RTX PRO 6000, ANYmal C policy walk, 5 s at 1 ms)

Raw rows: `.notes/validation/limits-clamp-rtx/`. `mean_solves` is the
mean of `BatchSimulator::drive_limit_solves()` over 100 steps.

| Run | Bounded ADMM fallback | Clamp and re-solve | Mean solves |
| --- | ---: | ---: | ---: |
| 64 worlds, 40 N m | 2,806 world-steps/s | 186,990 | 1.22 |
| 4,096 worlds, 40 N m | stalled at step 2,939 | 3.53M | 1.23 |
| 64 worlds, 80 N m | not recorded here | 209,162 | 1.04 |
| 4,096 worlds, 80 N m | 1.62M | 4.10M | 1.04 |

- No stall and no fall in any run. About 53% of sampled worlds hold a
  limit at 40 N m.
- The 80 N m trajectory matches the earlier run to six digits. At 40 N m
  the distance walked after 5 s differs by 0.1% (3.610 m against 3.607 m).
- CUDA suite: 68 of 69 cases pass. The failure, "CUDA matrix-free tiled
  assembled control matches matrix-free" (1.27e-10 against 1e-10), is the
  same on unmodified `d6d52d1`.

### Open

- The batches hold eight distinct velocity commands, so many worlds are
  identical and change their clamp sets on the same steps. Measure solves
  per step with distinct worlds.
- Whether the bounded fallback ever ran is not recorded. Count it.
- Mask re-solves to the changed worlds if solves per step grow.
- H1 with leg limits, G1, and the Newton-contacts build are not run.
- No test covers a servo without armature being held, beyond the
  one-hinge test, or a release after a hold.
