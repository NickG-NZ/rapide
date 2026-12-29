# CPU maximal contact dispatch

29 December 2026 · Based on `483d68d` · [Dispatch and usage](../../../docs/design.md#cpu-maximal-contact-dispatch) · [Regression tests](../../../test/test_contact_dispatch.cpp) · [Raw timings](rollout.csv) · [Endpoint differences](endpoints.csv)

The CPU implementation follows the assembled GPU solver's contact strategy using FP64 Eigen factorizations. It retains dense assembly, CPU stabilization defaults and a selectable coupled ADMM reference. CUDA dispatch constraints, mixed precision, the matrix-free solver and ABA are outside this experiment. CPU eligibility depends on conditioning and the original residual checks. There is no minimum joint count or GPU block limit. The 32-row distinction selects the early Newton and grazing schedules.

## Single-world wall time

Apple clang 17.0.0 on macOS arm64, C++20, Eigen, `-O3 -DNDEBUG`. The [driver](rollout.cpp) times 50 live steps at 1 ms each, including the foot query, stepping and report collection. Setup, callback installation and endpoint comparison run outside the timer. Each pair starts from identical poses. We alternate order over six fresh simulator pairs per case. Numbers are medians in ms per trajectory. Ratios divide the dense median by the automatic median.

| Robot | Scenario | Dense | Automatic | Speedup |
| --- | --- | ---: | ---: | ---: |
| ANYmal C | Support | 19.86 | 5.71 | 3.48× |
| ANYmal C | Landing | 18.31 | 5.71 | 3.21× |
| G1 | Support | 129.03 | 27.22 | 4.74× |
| G1 | Landing | 122.51 | 27.24 | 4.50× |
| H1 | Support | 174.02 | 18.40 | 9.46× |
| H1 | Landing | 156.03 | 18.40 | 8.48× |

All 36 pairs completed. The geometric mean speedup was **5.17×**. At step 50, maximum per-body differences were 1.07e-9 m in COM position, 2.06e-8 m/s in velocity and 7.19e-8 rad/s in world angular velocity or less. These are short, passive trajectories at one landing height on one host. The timing comparison includes all dispatch changes. It does not isolate the contributions or compare throughput against GPU engines.

## Hard contacts

We repeated the [GPU study's seven difficult H1 heights](../contact-newton/protocol.md#selective-correction) for 200 steps and sliding supports for 400 H1 steps and 1,000 G1 steps. Each run starts at time zero with live detection. The control disables Newton alone, retaining elimination, warm starts and retries. The automatic path completed every case without cold retry or dense fallback.

| Case | Penalty | Automatic | Newton disabled |
| --- | ---: | ---: | ---: |
| H1 height subset | 0.03 | 7/7 | 0/7 |
| H1 height subset | 1 | 7/7 | 4/7 |
| H1 sliding | 0.03 and 1 | 2/2 | 0/2 |
| G1 sliding | 0.03 and 1 | 2/2 | 0/2 |

Peak ADMM work on the H1 impact subset was 1,401 iterations. The automatic H1 trajectories stayed below 0.1 mm closure and penetration. **G1 completed with substantial geometric error.** The longer passive G1 runs reached 4.26 mm penetration and 1.15 mm joint position error. Both exceeded the short-run 0.1 mm limits. The control also exceeded those limits before stopping. Passing velocity-level checks does not guarantee geometric accuracy. No speedups use failed runs.

## Reproduction

Use the [foot fixtures](../../../examples/models/feet.hpp), Coulomb friction 0.6, detection margin 1 mm, slop 1e-8 m, Baumgarte contact factor 0.01, friction and velocity tolerances 1e-8 and a 2,000-iteration limit per pass. The short cases use joint factor 0.01 and penalty 0.03. The difficult cases use joint factor 0.2. `it` and solver counters describe committed steps, and `ms` includes a refused call if present. The error column is the maximum reported stabilization, splitting, dual, complementarity and friction error across committed steps. Closure and penetration are peak geometry errors in metres.

From the repository root, with `EIGEN_INCLUDE` set to the directory containing `Eigen/Core`, run

```sh
study=.notes/validation/cpu-contact-dispatch
mkdir -p build
clang++ -std=c++20 -O3 -DNDEBUG -I. -isystem "$EIGEN_INCLUDE" "$study/rollout.cpp" -o build/cpu-rollout
build/cpu-rollout > build/rollout.csv 2> build/endpoints.csv
python3 "$study/analyze.py" build
```

Run `python3 .notes/validation/cpu-contact-dispatch/analyze.py` with no argument to recheck the archived data.
