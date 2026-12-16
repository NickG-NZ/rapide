# Archived 2D ring tire

This preserves the original radial-only `RingTire`, Coal terrain adapter,
experiments, renderer, tests and documentation. The active deformable tire is
[LoopTire](../../../docs/loop-tire.md), with a 3D surface and cross-section deformation.
The archived model is excluded from normal builds and tests.

To reproduce its experiments from the repository root:

```sh
uv run --locked cmake --preset conan-release -DRAPIDE_BUILD_ARCHIVED_RING_TIRE=ON
uv run --locked cmake --build --preset conan-release --target ring_tire_rollout test_ring_tire test_ring_terrain
uv run --locked ctest --preset conan-release -R '^archived_ring_' --output-on-failure
```

The opt-in target supplies this directory as an include root, preserving the
original `#include "rapide/contact/ring_tire.hpp"` spelling. Run the examples
and renderer as described in [the original documentation](docs/ring-tire.md).
Set `RAPIDE_BUILD_ARCHIVED_RING_TIRE=OFF` to return to the normal build.
