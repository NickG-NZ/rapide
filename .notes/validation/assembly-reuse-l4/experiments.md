# Assembly experiments on the L4

[Trial timings](experiments.csv) cover six 4,096-world foot workloads
on the 50-step configuration. Each experiment group ran on one L4 with
its own control. [Per-step events](events.csv) and [means](assembly.csv)
split the assembly replay into four kernels. Times are in milliseconds.
Recording and synchronizing the extra events adds overhead to the replay.
Use the ordinary paired runs in the [performance notes](../../performance.md#sparse-hinge-and-contact-assembly-on-2026-12-19)
to compare the production builds.

- `response` tested caching each contact column's inverse-inertia
  product for both endpoints. `omit` skips products with zero inverse
  mass. `local` also stages the original rows and endpoint indices.
  `both` combines those changes.
- `hinge` tested precomputing which endpoint pairs contribute to a
  packed coefficient. `flags` checks a four-bit mask. `direct` stores
  the two endpoint indices of the first term and flags for linear
  sign, presence and a second term. `always` evaluates a first product
  even for fill and discards it. Numeric suffixes specify threads
  per block. The default was 256.
- `layout` tested padding the world stride or tiling worlds in the
  angular Jacobian. The suffix gives the padding or tile width in
  doubles. The control used the same runtime indexing with no padding.
- `single` tested one moving endpoint per contact. `single` reuses
  its response in the contact triangle. `border` also selects only
  that endpoint when evaluating the joint border. `diag` retains
  the original diagonal calculation with that border. `transpose`
  evaluates the border using the contact's response in place of
  the hinge's. This changed numerical diagnostics and was rejected.
- `compact` moved the hinge information into a four-byte table and
  used a fixed 128-slot pitch between endpoints. `share` loads one
  body descriptor per group of five rows. `signed` also applies the
  linear sign with conditional selection. Suffixes give block size.
- `align` tested keeping the whole contact set in one warp.
  `single` repeats one-body caching. `register` holds the unscaled
  right-hand side in a register. `align` assigns the last warp to
  small contact sets. `both` combines these with one-body caching.
  `warp` also uses shuffles for friction scales. `warponly` removes
  one-body caching. `warpb` adds the border specialization to `warp`.

The final build uses the four-byte table at 384 threads and the
one-body triangle with aligned warp, register right-hand side and
shuffle scaling. Its block vote during input validation selects the
general calculation when a moving pair is present. The joint border
keeps its original multiplication order. The [final paired profile](profile.csv)
uses the production sources with CUDA events around the four stages.
