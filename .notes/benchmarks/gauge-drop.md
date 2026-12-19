# Why does the Oxford ball bounce?

19 December 2026 · [Oxford funnel inputs](gauge-oxford.md#funnel-geometry-check)

The free sheet catches a centered 883.9 g ball. The ball never touches the
rigid board. The [standalone experiment](../validation/gauge-drop/drop.cpp)
uses Rapide's shell forces and a local contact solver. No production solver
settings changed.

The GAUGE [task definition](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset/blob/db3efbc0f4a912fa48557cabc95270cab7fc2495/metadata/textile/funnel.json)
fixes the board, leaves the textile free and prescribes the ball motion.
Here we let gravity and contact determine the ball motion after release.
The supplied mesh has a 140 mm sphere and a polygonal hole approximately
143.3 mm across the flats. We use a circular 144 mm hole, which gives
2 mm of radial clearance at the equator. The ball reverses before its
equator reaches the board.

## What stores the energy?

Both free drops start with the ball bottom 88 mm above the board, about
92 mm above the sagging sheet. Depth is measured from the board surface
down to the bottom of the ball. Rise is measured from the lowest saved
sample to the first rebound peak. Distances are in mm.

| Run | Peak depth | Rise | Depth at 2 s | Minimum rigid clearance |
|---|---:|---:|---:|---:|
| [40 × 40 cells, 12 kHz](../validation/gauge-drop/main.csv) | 42.18 | 73.88 | 23.54 | 7.09 |
| [50 × 50 cells, 18 kHz](../validation/gauge-drop/refined.csv) | 42.88 | 64.99 | 25.75 | 6.89 |

At 0.175 s the coarse run has gained 0.888 J of membrane energy and
0.0025 J of bending energy relative to release. The finer run gains
0.894 J and 0.0043 J respectively. More than 99% of the added elastic
energy goes into stretch and shear. The model includes air drag and
friction but uses an elastic membrane with no internal strain-rate
damping. There is no restitution impulse. Rebound height remains sensitive
to spatial and temporal resolution.

## Release conditions

The recorded ball point in trial 2 descends at most 0.107 m/s between
adjacent 30 Hz samples. It rises at most 0.11 mm from any previous low
after the first 50 mm of descent. The free drop sampled at the same rate
reaches 1.24 m/s downward. In the lab video the gripper opens slowly
around the ball. Its support force is unknown. A constant registration
offset cancels in height differences, but the tracking point, any filtering
and actual release dynamics remain uncertain. The track alone cannot
calibrate damping for a free impact.

We reused the same draped state, 40 × 40 mesh and friction and damping
settings in two controls. In both, the ball starts at rest 0.6 mm above
the center contact surface.

- [Immediate release](../validation/gauge-drop/low.csv) gives a rise of
  18.62 mm from the lowest point. The sheet and ball rise together.
- [Gradual release](../validation/gauge-drop/gradual.csv) transfers the
  weight over 0.5 s. An ideal upward force initially supports the entire
  ball. At normalized time u the fraction carried by that force is
  1 − 3u² + 2u³. The largest rise from any earlier low was 4.13 mm
  during the transfer. After support ended, the largest rise from a
  subsequent low was 0.73 mm. The duration is an illustrative assumption.

Both controls ran for one second with identical initial cloth states.
The release alone changes the rebound substantially. Establish when the
gripper stops supporting the ball and where the tracked point is before
using this trial to tune internal dissipation.

## Model and checks

An 800 mm sheet drapes over a 600 mm square board 10 mm thick. There are
no pins. In the 40 × 40 mesh the central cell spacing is 12.5 mm and
outer spacing is 25 mm. The refined spacings are 10 and 20 mm. We use
[Oxford material values](../validation/gauge-drop/scene.hpp), isotropic
plane stress with Poisson ratio 0.3, and the [fling settings](gauge-damping.md)
for normal inertia, drag and linear damping. An extra damping rate of
16/s relaxes the initial drape for about 1.5 s before release.

Symplectic Euler updates the cloth and a translating and rotating solid
sphere. Eight sequential impulse sweeps enforce unilateral contacts with
Coulomb friction. We assume the Oxford friction coefficient 0.293218 for
all pairs. The contact offset is half the fabric thickness, 0.18 mm per
cloth surface. Self-contact uses vertex–triangle and edge–edge pairs.
The board uses vertices and extra samples on edges near its lips.
The sphere uses closest points on cloth triangles.

Each full drop has 421 samples at 120 Hz including the settling interval.
[Checking](../validation/gauge-drop/check.cpp) each saved mesh found no
cloth crossings. Sampling 65 points per edge found no board penetration
near the hole and up to 0.31 and 0.53 mm of local overlap at the outside
edge. These discrete checks cannot rule out crossings between samples.
The minimum sphere–cloth gaps including the contact offset were −0.051
and −0.034 mm. CSV gap columns are minima over the preceding interval of
substeps, except for the instant of repositioning in the controls.

## Reproduction

Set EIGEN_INCLUDE to the folder containing Eigen/Core. From the repository
root, use the [existing Oxford cache](gauge-oxford.md#reproduction) for
the final comparison with the 23 recordings. Only the comparison needs
NumPy and the recordings.

```sh
src=.notes/validation/gauge-drop
mkdir -p build/drop
for name in drop check; do
  c++ -I. -isystem "$EIGEN_INCLUDE" -std=c++20 -DNDEBUG -O3 "$src/$name.cpp" -o "build/drop/$name"
done
build/drop/drop 40 12000 8 180 240 build/drop/main
build/drop/drop 50 18000 8 180 240 build/drop/refined
build/drop/drop 40 12000 8 180 120 build/drop/low 0.0006
build/drop/drop 40 12000 8 180 120 build/drop/gradual 0.0006 0.5
for name in main low gradual; do
  build/drop/check 40 "build/drop/$name.bin" "build/drop/$name-energy.csv"
done
build/drop/check 50 build/drop/refined.bin build/drop/refined-energy.csv
python "$src/compare.py"
```

The arguments are cells per side, physics steps per second, impulse sweeps,
warmup intervals, post-release intervals, output prefix, optional initial
gap in meters and optional transfer duration in seconds. Each binary frame
stores the ball center then all cloth vertices as xyz doubles in meters.
