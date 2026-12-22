# Contact row limit as a build setting

2026-12-20. No README additions.

## What changed

The CUDA contact solve gives each row of a world one thread of a block. The row
limit was the constant 224. It is now the CMake variable
`RAPIDE_GPU_CONTACT_ROWS`, a multiple of 32 from 224 (the default) to 1024, the
most threads a CUDA block can have. A world uses its joint rows plus one row per
frictionless contact or three per frictional contact.

- `rapide/gpu/contacts.hpp` reads the value and checks its range. CMake applies
  it to everything that links `rapide_cuda`, because the contact report's
  layout depends on it.
- A block shares 65,536 registers, so 1,024 threads get 64 each. In builds
  wider than the default, the three kernels launched with one thread per row
  (`assemble_contacts`, the full-width `solve_contacts` and `recover_contacts`)
  cap their registers at 65536 / rows. The warp and reduced solves keep theirs.
  The default build has no cap and compiles the same kernels as before.
- A step whose world needs more rows than the build allows is still rejected.
  The error now gives the rows that world needs and points to the setting.
- `tools/contact_rows.py` picks the value for a robot fixture or hinge count
  and a contact count, estimates the contact workspace's memory, and can
  configure and build.
- `examples/gpu_contact_capacity.cpp` steps unit boxes in stacks of 1, 2 and 4
  on the ground, four frictional contacts under each box, up to the limit of
  the build. Contacts are generated on the host.

The reduced solve that eliminates joints first still stops at 32 frictional
contacts. Above that a world with joints solves all rows together. Memory for
the two dense matrices grows with the square of the rows: about 16 MB per world
at 1024.

## Results on an L4

Default build, 224 rows: [validation/contact-rows/l4-224](validation/contact-rows/l4-224).
All 50 CUDA test cases pass. Every capacity case completed its 100 steps at
5 ms with no rejected step, up to 72 contacts per world. Solver settings:
contact Baumgarte 0.2, slop 1e-5 m, tolerances 1e-7, friction 0.5.

| Scene | Contacts | Mean ADMM iterations | ms per step, 256 worlds |
|---|---|---|---|
| 4 boxes | 16 | 21 | 3.1 |
| 8 boxes | 32 | 21 | 6.4 |
| 18 boxes | 72 | 21 | 20.8 |
| 18 boxes in stacks of 2 | 72 | 62 | 55.6 |
| 16 boxes in stacks of 4 | 64 | 488 | 369 |

The stacks of 4 were still moving at step 100 (up to 0.12 m/s, 1.2 mm from
rest). The host contact generator treats the box beneath as level, which may
make tall stacks rock. Those rows show solver cost, not a settled stack.

1024-row build: [validation/contact-rows/l4-1024](validation/contact-rows/l4-1024).
All 50 CUDA test cases pass, including a world with 1,024 active rows. Every
capacity case completed its 40 steps with no rejected step, up to 340 contacts
per world. Iteration counts match the default build at the same scene.

| Scene | Contacts | Mean ADMM iterations | ms per step, 1 world | ms per step, 64 worlds |
|---|---|---|---|---|
| 16 boxes | 64 | 23 | 6.7 | 12.9 |
| 32 boxes | 128 | 23 | 19.1 | 37.5 |
| 64 boxes | 256 | 23 | 78.6 | 394 |
| 85 boxes | 340 | 23 | 120 | 1,077 |
| 84 boxes in stacks of 2 | 336 | 82 | 434 | 2,659 |
| 84 boxes in stacks of 4 | 336 | 453 | 2,231 | 13,308 |

So the full solve is correct at 340 contacts but slow: about a second per step
for 64 worlds of flat boxes, and 13 seconds for stacks of 4. Cost rises steeply
with rows, and stacking multiplies the iterations as it does at 224.

The wider build also slows small scenes. For 64 worlds of 16 flat boxes the
default build takes 6.4 ms per step and the 1024-row build 12.9 ms; for 16
boxes in stacks of 2, 17.2 ms against 42.7 ms. The 1024-row run used 40 steps
and the default run 100, so mean iterations differ slightly between them.

A first 1024-row run of 100 steps with 256 worlds did not finish in 55 minutes.
The Modal runner now streams capacity rows and keeps those that finish.

## Reproduce

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --capacity --output-dir build/modal-rows-224
RAPIDE_GPU_CONTACT_ROWS=1024 uv run --locked --group modal modal run tools/modal_cuda.py --capacity --output-dir build/modal-rows-1024
```

The runner now steps 40 times with 1 and 64 worlds. The 224-row table above
came from 100 steps with 1, 64 and 256 worlds.
