# Gripper pull test

19 December 2026 · CPU research experiment after the [sphere impact](rigid-cloth.md)
· [Replay](../validation/gripper/pull.mp4) · [Measurements](../validation/gripper/metrics.csv)
· [Time histories](../validation/gripper/traces.csv)

**At 2 N per jaw, the Oxford strip moved through the grip by 22.46 mm
during a 24 mm pull.** The spring mesh slipped 14.93 mm. Both carried
about 2 N of tangential load in sustained sliding. The stiffer Oxford
strip reached the friction limit earlier, leaving more travel for slip.
Steady force alone would have concealed this difference.

These are simulations. We know the friction law we put in. We do not yet
know how accurately it represents Oxford cloth on a particular jaw
surface. The assumed friction coefficient of 0.5, contact offset and
loading protocol were chosen for this experiment.

![Two strips at the end of the 24 mm stroke with measured tangential reaction and slip](../validation/gripper/pull.png)

The orange bar is the prescribed edge, the gray blocks are moving jaws,
and gold stripes follow the mesh. The [slow-motion replay](../validation/gripper/pull.mp4)
uses the saved simulated positions, one 1 ms step per frame at 30 fps
with pauses at the start, end of travel and end of the experiment.
Slip at the end of travel and after the 20 ms hold differ slightly.

## Grip strength and slip

Rapide, 1 ms, 240 mm/s, area samples and barrier contact. Onset denotes
the **pull distance** when 0.5 mm of material has passed the jaw center.
The threshold makes onset measurable even with regularized friction.

| Sheet | Force per jaw | Onset | Slip after 24 mm | Mean tangential reaction | Minimum clearance |
|---|---:|---:|---:|---:|---:|
| Spring mesh | 1 N | 5.04 mm | 19.37 mm | 1.000 N | 0.070 mm |
| Spring mesh | 2 N | 8.88 mm | 14.93 mm | 2.000 N | 0.060 mm |
| Spring mesh | 4 N | 15.84 mm | 7.44 mm | 3.997 N | 0.048 mm |
| Oxford | 1 N | 1.44 mm | 23.27 mm | 1.000 N | 0.070 mm |
| Oxford | 2 N | 2.16 mm | 22.46 mm | 2.000 N | 0.060 mm |
| Oxford | 4 N | 3.36 mm | 20.91 mm | 4.000 N | 0.048 mm |

At 2 N the Oxford pull consumed 47.05 mJ of actuator work, compared
with 40.49 mJ for the spring mesh. Work includes elastic storage and
inertia. At 120 mm/s the corresponding slips were 22.41 and 14.73 mm.
When the jaws opened, the tangential reaction fell to zero. At the end
of the 30 ms opening interval the jaws had 9.43 mm of clearance beyond
the nominal sheet thickness. The strip continued to vibrate, so its
shape at that instant cannot establish permanent deformation.

For a scale check, the Oxford strip's small-strain axial rigidity is
approximately 2,905 N/m × 0.04 m = 116 N. At 2 N a uniformly loaded
80 mm length would extend by about 1.38 mm. This is comparable to the
1.54 mm difference between travel and slip. A finite contact patch
distributes load along the strip, so this estimate is approximate.

## How the solvers compared

Use the **same spring mesh** for comparisons across engines. The Oxford
constitutive model is a separate Rapide run. At 2 N per jaw and 240 mm/s,
the 18–22 mm interval is well into sliding. Negative face clearance
means penetration into the 1 mm contact offset on that side.

| Rigid and cloth solvers | Step | Pull at driven end | Inferred grip reaction | Slip | Min face clearance |
|---|---:|---:|---:|---:|---:|
| Rapide vertex penalty | 1 ms | 1.989 N | 2.000 N | 15.64 mm | −0.105 mm |
| Newton VBD vertices | 1 ms | 1.788 N | 1.885 N | 15.06 mm | −0.100 mm |
| Steel + VBD vertices | 1 ms | 1.771 N | 1.868 N | 14.91 mm | −0.114 mm |
| Rapide area samples | 1 ms | 2.003 N | 2.000 N | 14.93 mm | +0.060 mm |
| Newton VBD surface | 1 ms | 2.283 N | 2.285 N | 15.15 mm | −0.233 mm |
| Steel + VBD surface | 1 ms | 0.470 N | 0.472 N | 17.82 mm | −0.837 mm |
| Rapide area samples | 0.5 ms | 2.006 N | 2.000 N | 14.99 mm | +0.060 mm |
| Newton VBD surface | 0.5 ms | 2.101 N | 2.118 N | 15.22 mm | −0.117 mm |
| Steel + VBD surface | 0.5 ms | 2.089 N | 2.134 N | 15.01 mm | −0.083 mm |

**Timestep matters for Steel's staggered proxy.** In the 1 ms full-surface
case, the midpoint between the jaws drifted 1.81 mm along the closing
axis, even though the commanded loads were symmetric. The transverse
guide error stayed below 0.002 µm. At 0.5 ms the midpoint drift fell to
0.0016 mm, and slip came within 0.03 mm of Rapide at that step. More
inner iterations alone did not fix all cases. Standalone surface VBD at
40 iterations gave 1.982 N of pull at 1 ms. The 40-iteration Steel
surface case stopped during the pull.

**The comparison has an important asymmetry.** Rapide explicitly
exploits reflection symmetry and assumes a flat contact patch, while
Newton simulates an unconstrained 3D sheet. Rapide prevents this midpoint
drift by construction. Contact discretization, pressure distribution,
time integration, solver tolerance and arithmetic also differ. The
results cannot establish which engine is closest to physical reality.

### Failures and checks

Of 74 runs, all 32 Rapide cases and 35 of 42 Newton/Steel cases finished.
Seven Newton/Steel runs exceeded the 0.30 m coordinate bound on a
120 mm strip. We keep the failures in [metrics.csv](../validation/gripper/metrics.csv).

* Five stopped **after opening** at 4 N and 1 ms. These were standalone
  VBD vertices at both speeds, Steel vertices at 240 mm/s, and Steel
  surface at both speeds. Their completed pull measurements remain in
  the CSV. Release results are blank.
* Two stopped **during the pull** with Steel surface at 2 N and 1 ms,
  at 120 mm/s with 10 iterations and 240 mm/s with 40 iterations.
  Both have blank pull and release metrics.
* All six additional half-step checks completed. These covered four
  solver configurations at 4 N and 240 mm/s, the slow 4 N VBD vertex
  case and the slow 2 N Steel surface case. We did not repeat every
  failed setting. These observations are specific to this setup.
* Zero friction gave less than 1e−5 N of mean tangential reaction on
  Rapide. The magnitude inferred from Newton/Steel spring trajectories
  was at most 0.026 N. The inference uses end-of-step spring forces,
  so finite iteration and integration errors also enter this diagnostic.
* The Coulomb bound is μ times the **sum** of normal reactions. At
  μ = 0.5 and 2 N on each jaw that gives 2 N. This checks force
  transmission and units. The law itself is an input. Changing the
  number of active vertex contacts can accelerate a jaw. In the 4 N,
  240 mm/s Rapide vertex run, its average normal reaction was 3.968 N.
  We check the actual normal reaction against momentum, and use the
  measured reaction for the friction bound.
* For the 2 N, 240 mm/s Rapide area runs, doubling both mesh dimensions
  and contact sampling changed slip from 14.932 to 14.323 mm on springs
  and from 22.457 to 22.454 mm on Oxford. Changing only the rate from
  1 to 4 kHz gave 15.062 and 22.444 mm. Refining the spring grid changes
  its effective mechanics. A hard unilateral normal solve in place of
  the barrier reproduced both baseline slips within 0.001 mm. Reducing
  the friction smoothing speed tenfold changed either by under 0.01 mm.

## Protocol and implementation

[Case generator](../validation/gripper/cases.py) ·
[Rapide reference](../validation/gripper/grip.cpp) ·
[Newton runs](../validation/gripper/newton_grip.py) ·
[Independent scoring](../validation/gripper/score.py)

The strip is 120 × 40 mm with 12 × 4 alternating cells, 65 vertices and
96 triangles. The common model uses area-lumped mass at 0.9 kg/m² and a
300 N/m extension spring on each unique edge. There is no bending in
that control. The [Oxford](gauge-shear.md) shell uses the same material
inputs as the [impact study](rigid-cloth.md), including 1.76818 kg/m²,
axial and shear stiffness 2904.55425 N/m and Poisson ratio 0.3. Bending
is inactive in the enforced symmetry plane. The simulation excludes
gravity, air, fabric damping and cloth self-contact.

Each 50 g jaw is 30 × 50 × 10 mm, centered 80 mm from the starting
pull edge on a world prismatic joint. The faces start 0.1 mm clear of
the offset surface. The closing load ramps over 20 ms with a viscous
guide force of −8 v N for velocity v in m/s. At 50 ms the driven edge
starts moving left with 10 ms velocity ramps at both ends of a 24 mm
stroke. Travel ends at 160 or 260 ms. A 20 ms hold precedes a 1.5 N
outward command for 30 ms. The far end of the strip remains free.
Only the driven edge is prescribed. The two jaws have no mutual contact
pair. The test requires the strip to remain between them.

**Rapide.** Symmetry allows the normal motion to be solved first.
Each slider's implicit normal reaction uses the log barrier from the
[contact code](../../rapide/deformable/contact.hpp) with 0.10 mm activation
and 30 kN/m total scale at full coverage. The vertex control uses a
2 kN/m penalty per active vertex. The hard control projects the predicted
normal gap onto the nonnegative half-line. We map 6 × 8 equal-area
samples of the nominal strip footprint into triangles at the beginning
of each step and distribute normal force over covered samples. Each
sample contributes regularized Coulomb friction on the barycentric
point. The rule assumes uniform pressure and freezes the material
coordinates for one step. It does not resolve cloth wrapping a pad edge.

The in-plane implicit solve uses the spring or shell gradient, sparse
LDLT and backtracking with a 1e−8 N component tolerance. Equal and
opposite wrenches at the faces drive the two bodies in Rapide's
[MaximalBackend](../../rapide/maximal/backend.hpp). Each step checks all
ten prismatic rows, predicted slider positions, joint impulses, guide
moments and sheet momentum balance. Across [all reference runs](../validation/gripper/convergence.csv),
the worst free force residual was below 1e−8 N and the largest horizontal
force balance error was 1.44e−7 N or less. This specialized research
driver leaves the production stepping API unchanged.

**Newton.** The [pinned build](https://github.com/newton-physics/newton/tree/31c3d9bbfee3068c5315f74d7f3b11084db5fd22)
runs VBD alone or Steel on both sliders with a staggered rigid proxy
into VBD and a private collision pipeline. We test vertex contacts and
full-surface contacts, with 2 kN/m nominal stiffness, 0.5 mm query gap,
zero contact damping and 10 iterations by default. Both implementations
smooth friction below 10 mm/s. The `sharp` sensitivity uses 1 mm/s.
CPU wall times include different dispatch costs, warmup and concurrent
jobs. The raw elapsed fields are unsuitable for speed comparisons.

**Measurements.** Slip uses the original material x coordinate of the
triangle point currently under the jaw center, minus its initial value.
We invert the projected triangle map at each saved step. Gap is the
minimum signed normal clearance over the two flat faces after clipping
the sheet triangles to the footprint and subtracting the 1 mm offset.
This is a sampled face check, without a swept edge or corner guarantee.
For the common spring model the pull is the x component of tension on
the driven edge. Grip reaction equals that pull plus the rate of change
of the free sheet's x momentum. We check it against Rapide's joint
impulses. Oxford uses the driven shell gradient and the measured guide
impulses. Per-jaw normal force comes from acceleration, commanded load
and guide damping. All reported means use 18–22 mm of stroke.

## Next physical test

To identify the actual friction law, mark a real strip at known spacing
and film the marks relative to the jaw center. Record jaw force and pull
force synchronously, including the initial ramp and the hold. Start with
the same three normal loads and two speeds. Use the force plateau to
estimate sliding friction, then test whether the initial slope and slip
onset agree at a held-out speed. Measure strip extension independently
of pad motion. An off-center grip is the next useful numerical case
because it breaks the symmetry assumed here.

## Reproduction

Use the [impact study environment](rigid-cloth.md#reproduction) and
FFmpeg with libx264 for the replay. From the worktree root run

```sh
set -e
src=.notes/validation/gripper
out=build/gripper
mkdir -p "$out"
export WARP_CACHE_PATH="$PWD/build/rigid-cloth/warp"
c++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -I. -isystem "$EIGEN_INCLUDE" \
    "$src/grip.cpp" -o "$out/grip"
python "$src/rapide_grip.py"
python "$src/newton_grip.py"
python "$src/score.py"
python "$src/check.py"
python "$src/view.py" --video
```

The C++ self-test checks the friction gradient and Hessian, contact
sampling and unloaded equilibrium. The Python checks cover material
tracking, a tilted strip whose closest point lies between vertices,
load transmission and release. Full states are generated under
`build/gripper`. The tracked traces cover completed pull phases for
the 2 N, 240 mm/s, μ = 0.5 coarse-grid cases at 1 and 2 kHz.
