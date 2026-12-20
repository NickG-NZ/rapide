# Oxford cloth dropped onto a hammock

19 December 2026 · [GIF](../validation/hammock/drop.gif) ·
[60 fps replay](../validation/hammock/drop.mp4) ·
[Quarter-speed comparison](../validation/hammock/compare.mp4)

The README now shows the [three-second fine Oxford replay](hammock-satin.md#three-second-replay).
This earlier comparison uses the original mesh for both sheets.

The [original recorder](../../examples/cloth_record.cpp) releases a vertical
36 cm square with its lower edge 3 cm above a 60 cm hammock. Both fall
from rest. Four fixed corners hold up the red sheet. The same 504 hammock
vertices and 725 falling vertices start at the same positions in all
three runs. The experiment changes both fabrics together.

![Oxford drop with air response and sliding friction](../validation/hammock/drop.gif)

| Simulation | Step rate | Largest hammock sag | Time of largest sag | Blue sheet height at 0.65 s |
|---|---:|---:|---:|---:|
| [Original inputs](../validation/hammock/original.csv) | 60 Hz | 38.1 mm | 283 ms | 46.5 mm |
| [Oxford with air](../validation/hammock/oxford.csv) | 120 Hz | 103.4 mm | 225 ms | 77.6 mm |
| [Oxford with air and friction](../validation/hammock/sliding.csv) | 120 Hz | 101.9 mm | 242 ms | 113.6 mm |

Sag is the vertical distance from the pins to the lowest hammock vertex.
Height is the difference between the highest and lowest blue vertices.
Friction changed how the cloth folded on the rebound much more than it
changed peak sag. The Oxford runs agree through the first contact at
100 ms. Only those two runs isolate friction. The original rerun uses a
lighter material, a different elastic model, no air and a larger timestep.

All 600 simulated steps converged. The edge–triangle scan found zero
intersections at every saved step. Minimum distances among contact
candidates were 2.56, 0.85 and 1.24 mm in table order. At two seconds
the hammock with friction was 70.2 mm below the anchors.

## What went into the replay

- The [original recorder](../../examples/cloth_record.cpp) uses areal density
  0.15 kg/m², Lamé parameters 2000 and 500 N/m and bending stiffness
  2 × 10⁻⁵ N·m. Its nominal 3 cm and 1.5 cm equilateral meshes, angle of
  30° about vertical, gravity and camera pose carry over.
- The [Oxford setup](../validation/hammock/drop.cpp) uses the same
  [woven material](gauge-shear.md) as the [gripper test](angled-grip.md).
  Areal density is 1.76818 kg/m², Young's modulus integrated over
  thickness and independent shear modulus are both 2904.55425 N/m,
  Poisson ratio is 0.3 and bending stiffness is 4.77659 × 10⁻⁵ N·m.
  Warp runs along each sheet's original horizontal edge.
- The Oxford [air response](gauge-response.md) uses still air at
  1.2 kg/m³, drag coefficient 4.8, added normal mass equal to dry mass
  and linear normal damping at 3/s. As in the fitted model, membrane
  damping is off. These parameters were fitted to flings. The local air
  model does not account for layers shielding one another.
- The [friction experiment](../validation/hammock/sliding.hpp) applies the
  gripper's smooth Coulomb law to relative motion at point–triangle and
  edge–edge contacts, including folds of the same sheet. The distance
  gradient gives the signed weights on the two material points. The
  normal load, weights and tangent plane are held fixed for one timestep.
  The law reaches its friction limit above 10 mm/s. The coefficient of
  0.3 is an assumption. We have no measured cloth-on-cloth friction or
  reference video of a physical hammock drop.
- Rapide solves both shells together with implicit Euler and Newton,
  a logarithmic barrier active within 3 mm and continuous collision
  detection. All runs require convergence at a maximum Newton update
  divided by timestep of 10⁻⁴ m/s. The CSVs also record force residuals.
  The friction run reached 5.66 mN at impact. The 3 mm activation distance
  allows smaller separations while the barrier is active.
- The [renderer](../validation/hammock/view.cpp) depth-tests individual
  pixels, shades both sides of the mesh and adds soft shadows. Stitches
  and trimming the staggered outer fringe are visual details. Simulation
  and collision checks use every triangle. The GIF samples 40 frames at
  20 fps over two seconds. The comparison uses the same camera and light
  for all three reruns and plays 60 samples per second of simulation at
  15 fps. There is no motion interpolation.

## Reproduction

Use a C++20 compiler, Eigen headers, Python with Pillow, Arial or DejaVu
Sans and FFmpeg with libx264. Set `EIGEN_INCLUDE` to the directory that
contains `Eigen/Core`. The experiment adds friction to a private copy of
the dynamic solver under `build/hammock`. No production header changes.

```sh
set -e
src=.notes/validation/hammock
out=build/hammock
python "$src/prepare.py"
for tool in drop check view
do
  c++ -std=c++20 -O3 -DNDEBUG -I"$out/include" -I. -isystem "$EIGEN_INCLUDE" \
    "$src/$tool.cpp" -o "$out/$tool"
done
"$out/check"
"$out/drop" original 60 "$out/original"
"$out/drop" oxford 120 "$out/oxford"
"$out/drop" sliding 120 "$out/sliding"
python "$src/render.py"
```

The [patch test](../validation/hammock/check.cpp) checks the friction
limit against a finite difference of normal barrier energy, checks
the gradient and Hessian at two sliding speeds, and tests translation
invariance, force balance and zero friction. The recording checks pins
and scans all nonincident edge–triangle pairs for intersections at every
step. Binary positions and individual frames stay under `build/hammock`.
