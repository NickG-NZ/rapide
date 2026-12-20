# Satin dropped onto an Oxford hammock

20 December 2026 · [Real time](../validation/hammock/drop-satin.mp4) ·
[Oxford and satin at quarter speed](../validation/hammock/oxford-satin.mp4) ·
[Measurements](../validation/hammock/materials.csv) ·
[Satin step history](../validation/hammock/satin.csv)

![Fine mesh satin sheet dropping onto an Oxford hammock](../validation/hammock/drop-satin.gif)

The satin opens one last fold after two seconds. Between the 2 s and
3 s frames the largest displacement of a falling-sheet vertex was
119 mm for satin and 9 mm for Oxford. The satin sheet’s RMS vertex
speed dropped from 98 mm/s to 1.8 mm/s over that second.

| Measurement | Oxford on Oxford | Satin on Oxford |
|---|---:|---:|
| First contact after release | 100 ms | 100 ms |
| Peak hammock sag | 107.3 mm | 89.7 mm |
| Time of peak sag after release | 242 ms | 217 ms |
| Hammock sag at 3 s | 75.2 mm | 60.3 mm |
| Blue sheet height at 3 s | 49.7 mm | 31.9 mm |
| Closest contact pair | 2.15 mm | 2.80 mm |
| Newton iterations across 360 steps | 5,934 | 6,136 |

All 720 steps converged with fixed pins and no detected edge–triangle
crossings. The satin run also tracks the change in angle between the
hammock’s warp and weft relative to 90°. This peaked at 9.7° on one
triangle and the 95th percentile never exceeded 1°. An earlier preview
used satin on both sheets. We stopped that run at 0.58 s and excluded
it from the comparison.

## What changed

Only the falling sheet changes fabric. Both runs use the same four
pins and a 633.95 g Oxford hammock that responds freely to impact.
The earlier [mass experiment](hammock-sensitivity.md) reduced the weight of Oxford
while retaining its stiffness. Here we use the GAUGE satin parameters
and the [air response fitted to satin flings](gauge-response.md).
The comparison reuses the fine Oxford trajectory with the same camera,
lighting and blue and red shading. The standalone replay shows the
folds from a higher angle.

| Falling sheet | Oxford | Satin |
|---|---:|---:|
| Mass per area (g/m²) | 1,768.18 | 71.21 |
| Dry mass of falling sheet (g) | 231.53 | 9.32 |
| Stretch stiffness (N/m) | 2904.55425 | 77.15638 |
| Shear stiffness (N/m) | 2904.55425 | 1.00797 |
| Bending stiffness (N·m) | 4.77659 × 10⁻⁵ | 1.47498 × 10⁻⁶ |
| Added normal mass / dry mass | 1 | 6 |
| Normal damping rate (1/s) | 3 | 6 |

The [GAUGE bending metadata](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset/blob/db3efbc0f4a912fa48557cabc95270cab7fc2495/metadata/textile/textile%20bending.json)
and flinging metadata agree on density and the three stiffnesses.
Dry masses use the simulated triangle areas. As before, the Oxford
areal density warrants independent verification. Satin's added mass
ratio is at the edge of the [fit grid](../validation/gauge-response/grid.csv).
It affects acceleration normal to the cloth and carries no weight.
We have no measured reference drop in this setup.

Both runs use 7.5 mm triangles on the falling sheet and 15 mm triangles
on the hammock, 4,720 vertices in total. They share the 120 Hz timestep,
Poisson ratio of 0.3, quadratic drag coefficient of 4.8, 3 mm contact
activation distance and assumed cloth friction coefficient of 0.3.

## Two materials in one solve

The [recorder](../validation/hammock/drop.cpp) builds two sets of
material data on the same rest geometry. The [two-sheet helper](../validation/hammock/sheets.hpp)
selects the masses, membrane laws and hinge stiffnesses of the falling
sheet from the satin set. The [private solver copy](../validation/hammock/prepare.py)
uses the corresponding density and fitted air response for each face.
The complete mesh participates in one implicit contact and friction
solve. Both air models see still air, without shielding between layers.

The [patch test](../validation/hammock/check.cpp) deforms two pieces
of cloth and compares each piece against a uniform reference for that
fabric. It checks mass, elastic forces, air forces and the air Hessian.
During the drop, the maximum distance between corresponding hammock
vertices before contact in the two runs was below 6 × 10⁻¹⁷ m.

## Three-second replay

Both drops continue for one extra second from their two-second states.
Implicit Euler with the inertial initial guess uses the last position and
the velocity recovered from the last two positions. The mesh at release
still defines the rest shape. To check the handoff, we repeated two
steps in contact from saved states at step 238 for Oxford and step 100
for satin. The maximum vertex difference from uninterrupted simulation
was below 6 × 10⁻¹⁷ m for both. There are no paused or interpolated frames.

## Reproduction

Use the [fine mesh setup](hammock-sensitivity.md#reproduction) to build
the recorder, check and renderer with Accelerate. For new runs from rest
use the following commands.

```sh
set -e
src=.notes/validation/hammock
out=build/hammock
"$out/check"
"$out/drop" fine 120 "$out/long/fine" 360
"$out/drop" satin 120 "$out/long/satin-oxford" 360
python "$src/satin.py" frames
```

To continue a previous two-second run instead, append the corresponding
previous directory to each recorder command, keeping the same material
mode and a fresh output directory. We used `build/hammock/matched/fine`
for Oxford and `build/hammock/matched/satin-oxford` for satin.

The [comparison script](../validation/hammock/satin.py) checks matching
initial coordinates, triangles and pin indices. It scores all 361 states
including the initial frame. The GIF samples at 20 fps, the real-time
video at 60 fps and the comparison plays every state at 30 fps.

The [Oxford GIF](../../docs/media/oxford-hammock-drop.gif) in the
README and its [MP4](../../docs/media/oxford-hammock-drop.mp4) use the
same frames as the left side of the comparison. To export copies in the
build directory after rendering the frames, run

```sh
PYTHONPATH="$src" python - <<'PYTHON'
from render import OUT, export
export("long/fine", "oxford-hammock-drop", 120, seconds=3, destination=OUT)
PYTHON
```
