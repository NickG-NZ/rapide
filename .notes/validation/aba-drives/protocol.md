# Driven hinges in velocity ABA

23 December 2026 · `codex/hybrid-aba-pgs` · based on `bac1654`

**Follow-up.** The [paired H100 experiment](../driven-h100/protocol.md)
exposes the implicit hinge drives through `BatchSimulator` and compares
static targets at three batch sizes. The internal interface and plan
below describe the initial prototype. Impulse histories, slip, changing
commands and end-to-end control remain outside the timing study.

## Which benchmark includes drives?

Skild's [Steel launch measurements](https://www.skild.ai/blogs/steel)
specify position holds with small perturbations for the heterogeneous
experiment in Figure 3. It used 5 ms physics steps, CUDA graphs and no
policy on an RTX PRO 6000. The single-task section specifies synchronized
physics timing but gives no per-task drive schedule. The
[0.4.0 closed-loop article](https://skild.ai/blogs/loops-of-steel)
measures simulated frames of 1/60 s with solver-specific tuning.
These are distinct protocols. Neither supplies a paired H100 baseline.

The original Rapide 13-case comparison uses passive hinges, initial
velocities and external loads. Its [Steel fixture builder](../../../examples/newton_contacts/steel_robots.py)
supplies no PD gains. Passing a control buffer to the solver does not
activate a motor. Preserve those trials as a separate series.

## An implicit drive without a sixth solver row

[Steel's PD drive documentation](https://steel.skild.ai/tutorials/pd-drives/)
describes incorporating the implicit spring and damper into inertia. The
[ABA prototype](../../../rapide/gpu/articulated.hpp) can do this in the
scalar hinge elimination. Target angles vary by world. Target speed is
zero and torque is unbounded. The rotor armature acts on the change in
angular rate from the start of the step.

Write the authored angular velocity row as `Jv = a s + b`, where `s`
is the free speed in the tree's hinge direction. Projecting the third
angular log row onto the hinge direction and its stabilization velocity
gives `a` and `b`. This keeps the drive sign consistent for reversed
edges and accommodates misaligned frames. With timestep `h`, position
error `e` wrapped to the principal interval, armature `I` and rate `r₀`
before external forces, the sixth row would prescribe impulse `p` as

```text
k = I + h kd + h² kp
p = I r₀ − h kp e − k Jv
```

Substitution adds `a² k` to the ABA pivot and
`a (I r₀ − h kp e − k b)` to the scalar momentum. Propagate the reaction
into the parent. Both PGS and cached contact responses then use the same
modified inverse pivot. A saturated servo needs a separate bound check
and a corrected solve when it clips. This substitution alone cannot model
that case.

## One-step checks

All [six local suites](host-tests.txt) passed. The
[Modal run](https://modal.com/apps/nick-3/main/ap-1sxvmVazZPy1D00YDkaSqY)
on an [NVIDIA L4](gpu.txt) passed [10 articulated host cases](articulated.txt)
and [62 CUDA cases](cuda.txt). The prototype uses the internal `Step`
interface. `BatchSimulator` still supplies passive hinges on this branch.

The [host test](../../../test/test_articulated.cpp) compares the shared
ABA code to a dense FP64 maximal solve. Each hinge has five hard rows and
an explicit compliant angular row. Every other authored edge is reversed.
The test varies rotor inertia, wraps a target by a full turn, perturbs
poses and velocities, applies forces and includes a single active normal
contact in each floating robot. The step is 2 ms. The table gives maximum
absolute component errors after retraction on macOS. See the
[reference test output](host-reference.txt) for the individual assertions.

| Fixture | Hinges | Hard rows | Rows with drives | Velocity error | Normal impulse error |
| --- | ---: | ---: | ---: | ---: | ---: |
| FR3 | 7 | 35 | 42 | 1.38e-13 | No contact |
| ANYmal C | 12 | 60 | 72 | 5.68e-14 | 4.26e-14 |
| H1 | 19 | 95 | 114 | 2.58e-14 | 1.78e-15 |
| G1 | 23 | 115 | 138 | 1.34e-13 | 2.66e-15 |

The [CUDA test](../../../test/test_cuda_contacts.cpp) uses the internal
launch interface, 65 G1 worlds, distinct targets for all 23 hinges and
one 1 ms step. Worlds alternate between no contact and a single frictional
contact. Capacities 1 and 4 select matrix-free and cached response paths
respectively. Compare each packed state with the host ABA implementation
to 1e-9. This checks device execution of the drive calculation. The independent
six-row reference runs on the host.

## Next paired H100 measurements

1. Connect the internal input to the shared controller interface once it
   lands. Reuse one target trace across maximal, ABA/PGS and Steel. Pin
   the solver commits, timestep, armature, gains, limits, initial states,
   target cadence, collision geometry and precision. Validate a single
   hinge with and without rotor inertia before timing robots.
2. At 4,096, 16,384 and 32,768 worlds, start with an FR3 hold without
   contacts, then ANYmal C and H1 standing with perturbed joint targets.
   Include matched passive controls at 1 ms. Record the same targets and
   final link poses, drive tracking error, impulses, drift, penetration,
   slip, failures and retries. Keep 5 ms trials separate if included.
3. Run fully driven G1 as a capacity case. Its 138 joint rows exceed the
   current 128-row joint workspace even in a build with a 1,024-row total
   budget. Include a three-way G1 speed ratio only once all three solvers
   implement the same 23 drives. Mark unavailable cases explicitly.
4. Pair engines on each fresh H100 allocation, restore initial state and
   solver history between trials, rotate run order, and retain individual
   times. Report synchronized physics steps with resident targets and
   detection, plus full control time separately. Compare equivalent
   completed work. Keep the existing passive geometric means intact.
5. Add torque limits and walking separately when the controlled rollout
   work is ready. Check the timing of saturation and the applied effort
   before comparing rates. This experiment establishes no throughput or
   long-horizon stability claim.

## Reproduction

From the hybrid worktree with the Release preset configured, run

```sh
cmake --build --preset conan-release --target test_articulated
build/Release/test_articulated 'Implicit ABA*' -s
uv run --locked --group modal modal run -m tools.modal_articulated --tests-only --output-dir build/drive-l4
```
