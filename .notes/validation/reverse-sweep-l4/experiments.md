# Response and recovery experiments on the L4

[All 972 timing rows](experiments.csv) come from 4,096 FP64 worlds
over 50 steps. For each variant the benchmark runs G1, ANYmal C and
H1 in support and landing, with three timed trials per workload. Stage
times come from a separate CUDA event replay and repeat across the
three rows. Compare each variant to `base` in its own experiment.
The baseline ran first and the alternatives shared a binary in each
experiment. All non-timing diagnostics matched the corresponding
baseline at CSV precision.

- [Storage](pack-gpu.txt) varied the layout of the response to be read
  during recovery. `pack` uses the joint row count as the column stride,
  `align` rounds it up to four doubles, and `unroll` separates the
  ten-column contraction from the general contraction. `packed` combines
  packing and unrolling. `lanes` also keeps one thread per row during
  storage. `linear` uses row-major storage.
- [Reverse substitution](chain-gpu.txt) used the observed transition from
  a single active branch to independent limbs on each of the three test
  models. `sync` synchronizes only at that boundary and after the sweep.
  `both` also changes the compact forward sweep. `split` assigns one
  lane per column for the serial part. `limb` specializes the
  single-neighbor panels and `carry` keeps the five neighbor values in
  registers between panels. `mix` combines `carry` with fewer forward
  barriers. These schedules were specific to the measured topologies.
- [Recovering impulses](rec-gpu.txt) tried masks of contacts on each
  hinge, reads from the other triangle, shared staging, and different
  unrolling of the load, contraction and original residual loops.
- [Forming the Schur product](schur-gpu.txt) tested reads from the
  other triangle, reuse of five contact coefficients per lane, warp
  ownership of each output row and shared staging.
- [Checking errors](check-gpu.txt) used the existing finiteness barrier
  to publish three maxima per warp. `max` completes each reduction with
  a warp and `serial` uses lane zero. Other variants also change loop
  unrolling and coefficient staging.
- [Reduced system layout](tail-gpu.txt) transposed and packed the
  contact matrix and right-hand side for the warp solver. `out` only
  changes the output and its consumers. `col`, `flip`, `both`, `tiled`
  and `stage` also change thread assignment, which triangle supplies
  coefficients or how those coefficients are reused.
- [Residual loads](load-gpu.txt) staged the original packed joint matrix
  before loading contact impulses (`cache`) or after forming the load
  on the compact basis (`late`). `mu` and `pre` read friction and row
  metadata earlier, and `both` adds the cache. `border`, `resid` and
  `h` read different parts of the contact border from the other triangle.

The selected implementation uses the packed row assignment, separate
contractions, early joint matrix cache and lane-zero reduction. See the
[performance notes](../../performance.md) for independent builds in
both timing orders.
