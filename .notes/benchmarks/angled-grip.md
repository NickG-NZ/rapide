# Pulling Oxford cloth out of plane

19 December 2026 · CPU experiment following the [flat pull](gripper.md)
· [Replay](../validation/angled-grip/angle.mp4)
· [Measurements](../validation/angled-grip/metrics.csv)
· [Selected time histories](../validation/angled-grip/traces.csv)

**Aligning the jaws with the incoming cloth reduced late-pull RMS contact
torque by 95%.** With the same 24 mm motion and 2 N command per jaw,
19.90 mm of material still slid through the aligned grip. The angle had
a much larger effect on the distribution of load than on retention.

![Oxford strip at the end of travel, seen in perspective and from the side with two jaw angles](../validation/angled-grip/angle.png)

Both sides show Rapide simulations. The left edge of the cloth is fixed.
Gold lines follow the material. The gripper travels up and to the right
at 30° in both cases. Only its rotation changes. With the right end of the
jaws pitched down, the strip bends around the orange lower lip. At 7° up,
the incoming strip is almost parallel to both faces.

## What changes with pitch

Oxford shell, 24 × 8 cells, 1 ms steps, assumed friction coefficient 0.5.
Loads and torque are measured over 18–22 mm of travel at constant speed.
Slip is measured at the end of the stroke, before the 20 ms hold.

| Final pitch | Mean upper / lower load (N) | RMS torque (N·mm) | Peak torque (N·mm) | Mean pull resistance (N) | Slip (mm) |
|---|---:|---:|---:|---:|---:|
| 20° down | 1.473 / 2.409 | 15.50 | 21.30 | 1.924 | 22.13 |
| Level | 1.877 / 2.126 | 4.10 | 5.25 | 1.894 | 20.02 |
| 7° up | 2.001 / 1.998 | 0.84 | 1.63 | 1.891 | 19.90 |

- Jaw loads are the outward components of contact force along each slide.
  The jaws can accelerate independently even with equal motor commands.
  Pull resistance is the reaction opposing the prescribed direction of travel.
- Torque is the cloth's moment about the wrist center around the pitch axis.
  A motor would also have to accelerate the gripper. Peak values cover the
  entire closed interval, including squeeze and hold. The signed mean at
  7° up was −0.021 N·mm. RMS retains the fluctuations that cancel in the mean.
- Slip tracks which material point crosses a ray through the center of the
  jaws. We intersect the projected triangles and interpolate undeformed
  length from the fixed edge. A change of path or rotation can move more
  material past this ray than the wrist travels.
- The replay shows instantaneous loads and absolute torque at 1 ms per
  frame and 30 fps with pauses. The slip display freezes when the jaws open.

The angle from the fixed edge to the final wrist center is
atan(12 / 100.78) = 6.79°. We included 7° up in the pitch sweep to test
this geometry. A 10 mm chord along the center of the free span, between
30 and 40 mm in material coordinates, ended within 0.002° of the jaw face
at 7° up and 32.40° away at 20° down. On the coarse mesh 7° up gave the
lowest late RMS torque among the tested angles. The smallest peak occurred
at 5° up. The preferred pitch depends on the motion and the objective.

## Sensitivity

Each mesh uses the same physical dimensions. The barrier weight per
candidate scales as the inverse square of the refinement factor.

| Cells | Step (ms) | 20° down RMS (N·mm) | 7° up RMS (N·mm) | 20° down slip (mm) | 7° up slip (mm) |
|---|---:|---:|---:|---:|---:|
| 12 × 4 | 1 | 18.93 | 2.20 | 22.60 | 19.96 |
| 24 × 8 | 1 | 15.50 | 0.84 | 22.13 | 19.90 |
| 36 × 12 | 1 | 14.92 | 0.67 | 22.23 | 19.91 |
| 24 × 8 | 0.5 | 15.18 | — | 22.11 | — |

The direction of the effect held on every mesh. Local bending at the lip
remains sensitive to discretization. Peak bending energy for 20° down
rose from 23 to 50 to 65 µJ across the three meshes at 1 ms.

**Bending stiffness is hard to identify from sliding force in this test.**
Holding the membrane law fixed on the middle mesh, changing the bending
stiffness from one quarter to four times its nominal value moved slip from
22.163 to 22.170 mm. Mean pull resistance went from 1.939 to 1.906 N and
peak bending energy from 19.1 to 165.8 µJ. The force change is smaller
than the change from halving the timestep at nominal stiffness. A physical
trial should record cloth shape near the lip and track markers through the
grip as well as measuring loads.

On the coarse mesh at 20° down, commanding 1, 2 and 4 N per jaw gave
24.02, 22.60 and 20.78 mm of slip. With friction off at 2 N, the wrist
encountered only 0.008 N of mean resistance and 26.12 mm of material
passed the center. A horizontal pull with level jaws produced 22.40 mm
of slip and zero torque to numerical precision. Tilting the jaws 20°
down on that horizontal path alone produced 24.54 mm and 14.22 N·mm RMS.

## Matched spring comparison with Newton and Steel

For this comparison only, all solvers used a 12 × 4 mesh, 0.9 kg/m²,
300 N/m per unique edge and no bending. Each run used the same prescribed
wrist trajectory, load, guide forces and initial geometry. The contact
models differ. Newton used ten VBD iterations, either handling jaws and
cloth together or coupled to Steel through staggered rigid proxies.
Steel advanced the rigid jaws and VBD advanced the cloth in the latter runs.

30° lift, 20° down, 2 N per jaw, 0.5 ms. Negative clearance means overlap
relative to the specified 1 mm offset, evaluated over the entire strip.

| Solver and contact | Slip (mm) | Mean signed torque (N·mm) | Minimum clearance (mm) |
|---|---:|---:|---:|
| Rapide barrier | 22.05 | −21.36 | +0.019 |
| Newton VBD surface | 22.00 | −21.21 | −0.409 |
| Steel + VBD surface | 18.23 | −20.15 | −0.258 |
| Newton VBD vertices | 6.50 | −6.40 | −6.638 |
| Steel + VBD vertices | 6.49 | −6.39 | −6.602 |

Vertex contact missed large overlaps between samples at the lip. Surface
contact reduced these overlaps considerably. The close slip agreement
between Rapide and VBD surface depended on the timestep. At 1 ms the
first three rows gave 20.97, 16.36 and 15.07 mm. Refining the Rapide
spring mesh to 24 × 8 at 1 ms changed its result to 15.50 mm.

The comparator moments come from cloth momentum and spring reactions
at the fixed edge. We checked the normal component of that force against
the jaw accelerations and known drives. At 0.5 ms the VBD surface and
Steel + VBD surface discrepancies were 0.011 and 0.042 N RMS late in
the pull, but peaked at 28.72 and 0.72 N over the closed interval.
Treat the reconstructed forces with caution, especially during transients.
These simulations establish sensitivity to contact sampling and coupling.
A physical experiment would be needed to rank accuracy.

## Fixture and numerical method

The [protocol](../validation/angled-grip/protocol.py) fixes the left
edge of a 120 × 40 mm strip. Every other vertex moves in three dimensions.
The nominal Oxford shell uses the [prior material model](gauge-shear.md)
with areal density 1.76818 kg/m², axial and shear stiffness 2904.55425 N/m,
Poisson ratio 0.3 and bending stiffness 4.77659 × 10⁻⁵ N·m. Gravity, air,
cloth damping and self-contact are disabled. Jaw friction, offset and
support parameters are assumptions for this experiment.

- Two 50 g jaws measure 30 × 50 × 10 mm. Each starts with 0.1 mm of
  clearance beyond the 1 mm offset. Both slide along local z. Each sees
  8 N·s/m guide damping and a centering force equal to −2000 N/m times
  their mean z displacement. The midpoint can move under transverse load.
- The wrist starts 80 mm from the anchor. The closing command ramps over
  20 ms. Travel begins at 50 ms and finishes at 160 ms after 24 mm at
  up to 240 mm/s with 10 ms velocity ramps. The 30° path adds 20.78 mm
  horizontally and 12 mm vertically. Pitch increases in proportion to
  travel. Positive pitch in the CSV rotates the right edge down. At 180 ms
  the drive reverses to open at 1.5 N per jaw for 30 ms.
- The [Rapide prototype](../validation/angled-grip/peel.cpp) predicts
  unconstrained motion in the inertial frame and transforms it into the
  next prescribed wrist frame. It solves the free cloth coordinates and
  both jaw displacements together by backward Euler, sparse LDLT, projected
  elastic curvature and a line search. Forces at shared contact points
  supply jaw wrenches. Rapide's maximal-coordinate backend advances both
  sliders in wrist coordinates with the inertial correction. Each step
  checks all ten constrained rows, guide reactions and jaw poses.
- The cloth stays inside the jaw width. In the xz cross section, vertices
  interact with the inner face segment and projected mesh edges interact
  with its two endpoints. Barrier terms can overlap. The logarithmic
  barrier activates within 0.1 mm and has coefficient 2000 divided by
  squared refinement. Friction uses the previous step's contact point,
  tangent basis and normal load with current relative displacement. The
  Coulomb force is smoothed below 10 mm/s. These choices limit how far
  this fixture generalizes to arbitrary grippers.

## Checks and failures

**63 of 65 runs finished** including all nominal Oxford and all 16 Newton
runs. The [solver log](../validation/angled-grip/convergence.csv) retains
the two failures. With bending removed on the 24 × 8 shell, the standard
edge projection hit the 300-iteration limit on steps 58 and 113 at 1 and
0.5 ms. Neither partial trajectory contributes to the results above.

The lip projection minimizes squared distance along the mesh edge plus
ε²(t − 0.5)² for edge fraction t. This stabilizes edges nearly parallel
to the lip. Increasing ε from 1 to 20 µm let both zero-bending runs
finish at the same 10⁻⁷ N force tolerance. At 1 mm distance the additional
term can increase distance by at most 0.05 µm. In paired nominal Oxford
runs, slip changed by less than 0.001 mm at both timesteps. The replay
and main tables use the original 1 µm setting.

[Independent checks](../validation/angled-grip/check.py) cover an analytical
inclined plane, a stretched material coordinate, mirrored pulls, flat
symmetry and the loaded clearance. Reflection swaps the jaw loads and
reverses the moment. The flat Oxford case remained symmetric through
release. In the flat bend-free spring control, the free tail buckled
during stopping. The symmetry check for that control runs through 150 ms.
Over the full trace peak imbalance reached 0.000277 N and peak moment
0.00396 N·mm. Two angled spring cases had triangles that reversed in
projection. The material coordinate under the jaws remained unique.

Across completed Rapide runs, the maximum force residual per unknown
was below 10⁻⁷ N. Whole-strip force and moment balance errors were below
2.4 × 10⁻⁶ N and 6 × 10⁻⁸ N·m. The [scorer](../validation/angled-grip/measure.py)
checks the recorded reactions using world-frame momentum. It checks
face clearance at vertices and footprint crossings, plus the unmodified
radial distance from edges to the lips. For the two replay pitches on all
three meshes at 1 ms, [seven additional samples per step](../validation/angled-grip/interpolated.csv)
including release gave a worst clearance of +0.0095 mm. We interpolated
world-space vertex positions and wrist angles linearly. This sampling
cannot guarantee continuous collision avoidance.

## Reproduction

Use the [impact study environment](rigid-cloth.md#reproduction) with
FFmpeg including libx264. From the research worktree root, set
`EIGEN_INCLUDE` to the directory containing `Eigen/Core` and run

```sh
set -e
src=.notes/validation/angled-grip
out=build/angled-grip
mkdir -p "$out"
export WARP_CACHE_PATH="$PWD/build/rigid-cloth/warp"
c++ -std=c++20 -DNDEBUG -O3 -Wall -Wextra -I. -isystem "$EIGEN_INCLUDE" \
    "$src/peel.cpp" -o "$out/peel"
python "$src/run.py"
python "$src/compare.py"
python "$src/measure.py"
python "$src/check.py"
python "$src/render.py" --video
```

The runners keep binary trajectories in `build/angled-grip`. The tracked
CSVs contain all run summaries, solver diagnostics, sampled clearances
and selected full time histories. Case names encode method, travel
elevation, final pitch, rate in Hz, load per jaw, friction and refinement.
