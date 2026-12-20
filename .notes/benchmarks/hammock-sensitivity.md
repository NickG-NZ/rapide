# Why does the Oxford sheet stay upright?

19–20 December 2026 · [Original experiment](hammock.md) ·
[Four drops at quarter speed](../validation/hammock/upright.mp4) ·
[Fine mesh GIF](../validation/hammock/drop-fine.gif) ·
[Fine mesh at 60 fps](../validation/hammock/drop-fine.mp4) ·
[Measurements](../validation/hammock/sensitivity.csv) ·
[Step histories](../validation/hammock/histories.csv)

**Mesh resolution changes the rebound much more than the initial fall.**
At 200 ms from release, the upper edge of the blue sheet was still
descending at 1.67 m/s in the baseline and 1.80 m/s with half the mesh
spacing. The bottom buckled while the upper part continued falling.
Later, the top edge turned inward much sooner on the fine mesh.

![The four simulations at 400 ms, with the blue sheet seen in perspective and along its initial top edge](../validation/hammock/upright.png)

The video clock starts at release. The first active contact came at
100 ms in every run. The table measures two events from that contact.
Both use the first saved step meeting the criterion, at 8.33 ms intervals.

| Change to both sheets | Upright area at 200 ms from release | Time until less than half is upright | Time until upper half loses half its vertical rise | Peak hammock sag |
|---|---:|---:|---:|---:|
| Oxford baseline | 72.8% | 125 ms | 433 ms | 101.9 mm |
| Bending stiffness × 0.1 | 56.0% | 117 ms | 233 ms | 111.1 mm |
| Mass per area × 0.1 | 55.1% | 117 ms | 183 ms | 41.2 mm |
| Half the mesh spacing | 71.6% | 142 ms | 208 ms | 107.3 mm |

- **Upright area** counts triangles within 15° of vertical, weighted
  by their area at rest. Small wrinkles and vertical pieces inside a
  crumpled pile count too. The fine mesh took two steps longer than the
  baseline to drop below 50% by this measure. The delay was three
  steps at 10° and two steps at 20°.
- **Vertical rise** tracks the original upper half of the sheet. We
  average the top edge and the material line halfway down the cloth,
  weighting by undeformed length. The difference in elevation starts at
  181.9 mm. The first crossing below 90.9 mm measures when this part of
  the cloth bends or tips over substantially. At 400 ms the difference
  was 112.6 mm on the original grid and 64.0 mm on the fine grid.
- **Height** in the side views is the distance between the highest and
  lowest blue vertices. The gold trace follows the original top boundary
  even when another layer hides it. In the softer run the top edge folded
  down early, yet a twisted fold elsewhere gave a height of 223 mm at
  600 ms. The baseline stood 143 mm high, the fine mesh 94 mm and
  the lighter sheet 67 mm.

## Controlled changes

The four simulations start with identical contours, pin locations and
release conditions. They use implicit Euler at 120 Hz for two seconds,
the same fitted [Oxford air response](gauge-response.md), the measured
stretch and shear inputs, the same 3 mm barrier activation and an assumed
friction coefficient of 0.3. Both the blue sheet and the hammock change
together. This test cannot assign the response to either one in isolation.

The softer run changes only the bending input from 4.77659 × 10⁻⁵ to
4.77659 × 10⁻⁶ N·m. The lighter run changes only the areal density input
from 1.76818 to 0.176818 kg/m². The reported density and thickness of
0.36 mm imply a bulk density of 4,912 kg/m³, which warrants verification.
Dividing by ten is a sensitivity test. The data do not establish that
correction. The added normal inertia and linear air damping scale with
dry mass, so their absolute values also fall tenfold. Quadratic drag is
unchanged. The ratio of bending stiffness to weight increases tenfold.

[Mesh refinement](../validation/hammock/refine.hpp) bisects every edge
and divides each triangle into four. The falling sheet goes from 15 to
7.5 mm edges and the hammock from 30 to 15 mm. The meshes together go
from 1,229 vertices and 2,264 triangles to 4,720 vertices and 9,056
triangles. Original vertices, including the four pins, remain fixed in
the initial geometry. Rest area and total mass are preserved. The
finer grid resolves more folds and changes the number and spacing of
contact pairs. The barrier stiffness remains 100 N/m per pair. This
experiment alone cannot distinguish membrane locking from contact
discretization or establish convergence.

For the next comparison, keep the original mass and bending stiffness.
The fine grid gives a reference for the fold on rebound while keeping
peak sag within 6 mm of the baseline. Reducing the mass changes the
motion of the whole hammock. We have no footage of a physical drop in
this configuration to establish which trajectory is most accurate.

## Numerical checks

The [recording harness](../validation/hammock/drop.cpp) checks fixed pins,
positive separation and edge–triangle crossings on every saved step.
The intersection scan rejects disjoint boxes using a spatial hash. A
[small test](../validation/hammock/check.cpp) compares its result with
exhaustive intersection counts before and after subdivision. The
[analysis](../validation/hammock/sensitivity.py) verifies matching rest
geometry and edge lengths, triangle areas, time histories and hammock sag.

The four panels use the same double-precision Newton solve. For these
runs a private copy of the solver uses [Accelerate sparse Cholesky](../validation/hammock/cholesky.hpp)
to solve the Newton system. It uses the same lower triangle and returns
to the projected Hessian if the original matrix is indefinite. Each
direction is checked against the linear equations. Contact candidates
are reused only when positions and activation distance are unchanged.
The stopping criterion remains 10⁻⁴ m/s for the maximum vertex update
divided by timestep.

The [Eigen cross-check](../validation/hammock/crosscheck.csv) covers
the full two seconds on the three original-grid cases and the first
250 ms, including peak sag, on the fine grid. Peak differences in vertex
position between the two factorizations were below 0.001 mm for the
baseline, light and fine comparisons and 0.133 mm for the softer sheet.
The repeated Eigen baseline matched the previous GIF trajectory
bit for bit. We stopped the slower duplicate fine-grid solve after the
impact check. It does not supply any frames to the replay.

All 960 steps converged. Pins stayed fixed and the scan found no
edge–triangle crossings at any saved step. The closest recorded contact
pairs were 1.24, 0.82, 2.50 and 2.15 mm apart in table order. At two
seconds the blue sheet was 68 mm tall in the baseline, 41 mm with
softer bending, 10 mm with lower mass and 50 mm on the fine mesh.

## Solve time on an Apple M4

Each two-second run took 240 steps. The [wall times](../validation/hammock/wall.csv)
start at creation of the step log and end at the last step written.
They include simulation, intersection checks and recording. Separate
processes ran the other simulations and rendered the frames on the same
machine. These are elapsed times under shared load. The timings exclude
compilation and video export.

| Run with Accelerate | Elapsed | Mean per step | Newton iterations | Most in one step |
|---|---:|---:|---:|---:|
| Oxford baseline | 4 min 52 s | 1.22 s | 2,441 | 86 |
| Bending stiffness × 0.1 | 4 min 39 s | 1.16 s | 2,387 | 97 |
| Mass per area × 0.1 | 2 min 50 s | 0.71 s | 2,301 | 54 |
| Half the mesh spacing | 32 min 29 s | 8.12 s | 5,384 | 126 |

The fine mesh took 6.7 times as long. It had 3.84 times as many vertices
and required 2.21 times as many Newton iterations. From the first contact
through 500 ms after release, the median step took 45 iterations on the
fine mesh and 19 on the original. Both took three iterations per step
before contact. The separate Eigen verification run on the fine grid
ends just after peak sag and overrepresents the cost of impact.

## Reproduction

From the research worktree use the [original setup](hammock.md#reproduction)
on macOS with Apple Clang 17 and Accelerate. The runs used separate
processes on one Mac. The commands below work sequentially as well.

```sh
set -e
src=.notes/validation/hammock
out=build/hammock
python "$src/prepare.py" --accelerate
for tool in check view drop
do
  c++ -std=c++20 -O3 -DNDEBUG -I"$out/accelerate" -I. -isystem "$EIGEN_INCLUDE" \
    "$src/$tool.cpp" -framework Accelerate -o "$out/$tool"
done
"$out/check"
for mode in sliding soft light fine
do
  "$out/drop" "$mode" 120 "$out/matched/$mode"
done
python "$src/sensitivity.py"
python "$src/upright.py" frames
python "$src/upright.py" mesh
python "$src/upright.py"
```

The [short replay](../validation/hammock/mesh-impact.mp4) plays the first
700 ms at one sixth speed. The four-panel replay displays all 241 states
at 30 fps. The side view projects the blue mesh along its original top
edge. The dashed line sits at the pin height. The main views retain the
camera, pixel depth test and visual edge treatment of the original Oxford
replay. Both views use simulation output with no temporal interpolation.

For the optional cross-check, keep the original Eigen baseline in
`build/hammock/sliding` from the earlier experiment. Use fresh output
folders for timing because the [script](../validation/hammock/crosscheck.py)
uses file creation times. A rebuild can change floating-point rounding,
particularly in close contact. The script also reports whether
the repeated baseline matches the original trajectory byte for byte.

```sh
python "$src/prepare.py"
c++ -std=c++20 -O3 -DNDEBUG -I"$out/include" -I. -isystem "$EIGEN_INCLUDE" \
    "$src/drop.cpp" -o "$out/eigen-drop"
"$out/eigen-drop" sliding 120 "$out/repeat"
"$out/eigen-drop" light 120 "$out/light"
"$out/eigen-drop" soft 120 "$out/soft"
"$out/eigen-drop" fine 120 "$out/fine" 31
python "$src/crosscheck.py"
```
