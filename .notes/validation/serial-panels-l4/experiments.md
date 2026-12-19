# Serial panel experiments on the L4

The [378 rows](experiments.csv) contain the complete, passing variants
of three comparisons. Each variant ran G1, ANYmal C and H1 in support
and landing for 50 FP64 steps at 4,096 worlds, with three wall trials
per workload. The stage times come from a separate CUDA event replay.
Every non-timing field matched the control in the corresponding run.
Compare each variant with its own `base`. The control ran first, followed
by variants in one binary. Use the paired production builds in the
[performance notes](../../performance.md) for full-step gains.

The experiments used known positions of the last panels for these
models. The production planner checks the factor itself before excluding
any pivots from the forward paths.

## First sweep comparison

[Run details](fuse-gpu.txt). `forward` gathers a column across the
last four or five panels, performs the forward updates and scatters the
unscaled result. `back` groups the reverse sweep alone. `fuse` does both,
with a separate code path for the free joint solution. `skip` also
tests each panel for all-zero input. The forward-only method reduced
elimination time in every case. The reverse-only method increased it.

## Dense triangular blocks

[Run details](clean-gpu.txt). The 20-row case is a dense triangle. In
the 25-row case, the first ten pivots of a 15-row triangle feed a
second 15-row triangle. All start offsets and pivot orders matter.

- `all` executes both sweeps in one lane per column. `dual` puts the
  free response in the second warp. `select` and `warp` choose these
  variants on the host. Full fusion slowed every case.
- `pair` and `trio` combine the last ten or fifteen rows. `dense` handles
  the largest final triangle, fifteen rows on G1 and H1 and twenty on
  ANYmal C.
- `forward` selects the full serial forward solve at launch. `triple`
  uses only the last fifteen rows. The former saved more elimination
  time on all three models. Neither improved full-step throughput on
  this allocation.

## Partial reverse substitution

[Run details](part-gpu.txt). `fwd` and `short` only combine forward
substitution, over the entire serial section or the last fifteen rows.
`single` and `pair` also solve the last five or ten rows in reverse
before scattering. `trio` combines the last fifteen rows forward and
the last ten in reverse. The single-panel variant gained 0.9–1.8%
in full steps. Its elimination savings over the forward-only method
were small and required an extra path for the free response. The final
implementation keeps the existing reverse sweep.

## Rejected indexing experiments

[Physical check failures](rejected.txt) are separate from the successful
timings. One first-pass prototype (`fuse/fixed`) assumed an incorrect
factor offset. The humanoid layout uses 225 entries and the quadruped
uses 210. In the [initial dense](dense-gpu.txt) and [selection](select-gpu.txt)
runs, a contact source index shadowed the factor boundary on the
general path. The corrected dense comparison above reran all nine
variants. In production the host removes the serial suffix from each
forward path at planning time and the kernel reads the starting slots
from the validated factor columns.
