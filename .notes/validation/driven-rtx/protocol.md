# Paired RTX PRO 6000 measurements

26 December 2026 · [Results](../../technical-report/driven-rtx.md) ·
[Selected timings](selected.csv) · [All preset combinations](pairs.csv) ·
[Contact solver counts](trace/summary.csv)

## Matched benchmark

This repeats the [H100 hold protocol](../driven-h100/protocol.md#inputs-and-timing)
on RTX PRO 6000 using the same solver sources, robots, controller gains,
foot geometry, target patterns, Newton revision and Steel iteration sweep.
The Rapide build uses CUDA 12.8 with native SM 120 code. The benchmark
uses the ABA implementation and fixtures from `92c274c`. No solver changed
between the two GPU studies. Device records for [A](a/device.txt) and
[B](b/device.txt) identify different RTX PRO 6000 Blackwell Server Edition
cards with the same 600 W power limit and 620.70.10 driver. The binary
hashes for [A](a/binaries.txt) and [B](b/binaries.txt) match.

[Run A](https://modal.com/apps/nick-3/main/ap-CTbEqi6ToAPOYeXbfY9yTY)
rotates which solver runs first as the batch grows from 4,096 to 16,384
to 32,768 worlds. [Run B](https://modal.com/apps/nick-3/main/ap-SNnwMXnGbBlUoIUO6e6plo)
reverses that order within each size. Each solver starts from rest,
advances ten warmup steps, resets and advances 50 timed steps of 1 ms.
There are three trials per preset and allocation. Timing includes foot
contact generation and per-step synchronization. Targets are resident
and fixed. The benchmark excludes model setup, JIT compilation, target
upload, diagnostics and policy inference.

The [analysis](../../../tools/driven/analyze.py) uses the geometric mean
of the two allocation medians. It selects the fastest Steel preset that
passes on both allocations using the [same endpoint checks](../driven-h100/protocol.md#selection)
as the H100 runs. For each foot task, the largest joint gap and penetration
must be at most 0.10 mm. Link origin and orientation differences must be
at most 0.50 mm and 5 mrad on the eight target patterns. The tighter check
uses 0.05 mm and 0.50 mrad throughout and is required for FR3.

The [archived six-row maximal build](../driven-h100/maximal.patch.gz)
has a 128-row joint workspace. Its expected refusal of driven G1 at 138
joint rows affects only the maximal column. The articulated and Steel
measurements include all 23 G1 drives. This study does not measure newer
maximal builds with larger workspaces.

The [untimed replay](https://modal.com/apps/nick-3/main/ap-4KvhTfQ7nFe9fWVfWB6nBY)
checks solver paths at 4,096 worlds. For every timestep it compares the
512 copies of each of the eight target patterns. Each row of the
[summary](trace/summary.csv) covers 400 pattern-step observations.
These counts do not measure the time spent in each solver phase. All
2,400 observations chose the same path as in the [H100 replay](../driven-h100/trace/trace.csv).
The only iteration count difference was in passive H1, where 64
observations used 11 predictor iterations on RTX and 12 on H100.

## Reproduction

Recompute the selections from the archived rates and poses offline with

```sh
python3 tools/driven/analyze.py .notes/validation/driven-rtx
```

To repeat the measurements on Modal, run the following from the hybrid
worktree. Each Modal command uses a paid GPU allocation.

```sh
export RAPIDE_DRIVEN_GPU=RTX-PRO-6000
uv run --locked --group modal modal run -m tools.modal_driven::sweep --output-dir build/driven-rtx/a
uv run --locked --group modal modal run -m tools.modal_driven::sweep --reverse --output-dir build/driven-rtx/b
uv run --locked --group modal modal run -m tools.modal_driven_trace --output-dir build/driven-rtx/trace
python3 tools/driven/analyze.py build/driven-rtx
```
