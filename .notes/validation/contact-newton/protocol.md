# Joint elimination and selective Newton correction

29 December 2026 · [Technical report, Section 7](../../technical-report/rapide.md#7--ablation-studies-and-discussion) · [Original design](../../technical-report/joint-elimination-experiment.md) · [Comparisons](comparisons.csv) · [Frozen pairs](ratios.csv) · [Live pairs](live-ratios.csv) · [Counters](work.csv)

**Keep joint elimination and the selective correction.** In these passive foot fixtures, elimination accounted for the large routine speedup against Rapide’s full-system fallback. The correction helped with stalls and sliding. It rarely changed ordinary throughput. These experiments concern the assembled maximal solver only. They do not measure ABA, Steel, Kamino or MuJoCo Warp.

## Joint elimination

We matched cold FP64 solves of the same physical problem with and without eliminating joints. Each robot contributed support, touchdown and the following step, two penalties and two allocations per GPU. All 72 pairs passed. Reduced time was lower in every pair. Values below are geometric means of median full time divided by median reduced time.

| Robot | Full → reduced rows | H100 | RTX PRO 6000 |
| --- | ---: | ---: | ---: |
| ANYmal C | 72 → 12 | 47.60× | 33.04× |
| H1 | 119 → 24 | 69.22× | 58.32× |
| G1 | 139 → 24 | 127.91× | 116.56× |
| All at 0.03 | | 71.52× | 61.72× |
| All at 1 | | 78.59× | 59.88× |
| Both penalties | | 74.97× | 60.79× |

The full path uses a large block and factors the coupled system in global memory. Each reduced matrix fits a single warp with its factor in shared memory. The matrix, conditioning, implementation and cost per iteration all change. On [H100 allocation 1](runs/h100-1/frozen/results.csv) at 0.03, G1 stance fell from 125.09 to 0.937 ms per 4,096 worlds. Peak iterations fell from 105 to 25. The event replay measured 124.39 versus 0.331 ms in the solver, with 0.287 ms for elimination and 0.097 ms for recovery on the reduced path. Both used the same reserved batch workspace (1,463,659,756 bytes). There is no measured reduction in allocation size here. Across all accepted full/reduced pairs, the maximum link velocity difference was 5.30e-7 m/s, angular velocity difference 8.01e-7 rad/s and total linear impulse difference 1.57e-5 N s or less.

The secondary deployed-settings comparison enabled normal predictors, mixed precision where eligible, retries and live detection at 0.03. All six 50-step cases completed on every allocation. The ratios of 150.45× on H100 and 207.15× on RTX include warm-start and dispatch advantages. The full path has no comparable single-warp sticking predictor for these row counts. Using those figures as an estimate of the effect of eliminating rows alone would overstate the evidence.

## Selective correction

A batch passes only if every world passes. These counts are per allocation, including both initial penalties. Both allocations on each GPU gave the same counts. Timing ratios are geometric means over cases accepted by both methods and over both allocations on that GPU. A value above one favors the hybrid.

| Frozen set | ADMM | Local Newton | Hybrid | ADMM / hybrid, H100 | ADMM / hybrid, RTX |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 18/18 | 18/18 | 18/18 | 0.9995× | 0.9990× |
| Sliding | 5/8 | 4/8 | 8/8 | 9.64× | 10.02× |
| Height grid | 3/10 | 0/10 | 10/10 | 1.085× | 0.988× |

- All ordinary warm starts passed on the first projection. No selective Newton work or ADMM factorization was necessary.
- The sliding fixtures replicate one pose at each selected step. On the four accepted Newton pairs per allocation the hybrid was 1.47× faster on H100 and 1.63× on RTX. Each replicated H1 support failed the direct Newton test. G1 passed. These ratios describe deliberately selected difficult steps.
- On the grid, plain ADMM missed seven world-steps at 0.03 and three at 1 per allocation. At 0.03 the [original seven](runs/h100-1/stress/impacts.csv) were worlds 5768 and 5776 at index 9, 31641 and 31649 at 10, 26355 and 26363 at 11 and 20599 at 13. The direct Newton method failed on 976 grid world-steps on H100 and 979 on RTX per allocation across both penalties. A failed local solve has status 5. Any zero error fields on that path are placeholders.
- For the grid, the hybrid peaked at 1,401 ADMM iterations and 512 Newton residual evaluations per world, measured as separate maxima. Across both allocations, H100 recorded 59,892 shift attempts, 136,228 evaluations and 54,688 successful corrections. RTX recorded 8,820 attempts, 85,154 evaluations and 3,612 successes. SM120 can try all points on a new layout with previous history. SM90 and SM120 can therefore start from different impulses. The three arms were matched within each device.
- [Median and worst wall times](summary.csv) include unsuccessful attempts. The worst grid trials for ADMM, Newton and hybrid respectively were 12.62, 10.56 and 19.92 ms on H100 and 27.82, 17.70 and 39.48 ms on RTX. An early refusal can skip integration. These maxima include refused batches. There is no general grid latency win.

**Live runs.** At 4,096 worlds, hybrid and ADMM finished all twelve 50-step cases per allocation. ADMM / hybrid was 1.020× on H100 and 0.998× on RTX. Local Newton completed four cases on H100 and ten on RTX. At 32,768 distinct H1 heights, only the hybrid completed 200 steps, in 0.954–0.996 s on H100 and 1.599–1.681 s on RTX across two penalties and two allocations each. Both alternatives refused step ten in every run. No speed ratio is assigned to these runs. The tests use passive robots and short horizons.

## Different feet stick

At grid index 12 (step 13) and initial penalty 0.03, both ADMM and hybrid passed all 32,768 worlds. In 19 worlds a link’s linear velocity differed by more than 1 mm/s. The maximum difference was 0.0693226 m/s on body 11 in world 22677. At penalty 1, nine worlds crossed that threshold at index 12 and eleven at index 13. Both GPUs reproduced these counts.

In [world 22677](runs/h100-1/audit/points.csv), the hybrid put 0.15360 N s normal impulse on foot 11 with nearly zero tangential velocity and 0.06013 N s on sliding foot 6. ADMM put 0.15511 N s on sticking foot 6 and 0.05890 N s on sliding foot 11. Total lateral impulse changed sign (+0.01860 versus −0.01892 N s). This is a difference in motion as well as force distribution.

The audit reconstructed point velocities from the original lever arms and solved body velocities. It recomputed the biased normal velocity, normal feasibility and complementarity, tangential disk projection, joint residual and total linear momentum change after gravity. The worst divergent world at each of the three accepted snapshots passed those checks at 1e-8. See the [H100](runs/h100-1/audit/audit.csv) and [RTX](runs/rtx-pro-6000-1/audit/audit.csv) diagnostics.

As a sensitivity check we tightened both tolerances on the target step alone to 1e-10 and raised the ADMM budget to 10,000. The first grid attempt stopped at the batch guard (archived as `tight-pilot`). A second run recorded [every refusal](runs/h100-1/tight/refusals.csv). Hybrid rejected two worlds and ADMM four. Neither rejected 22677. Because batch commit is atomic, we repeated just that height in all lanes, verifying that its input fingerprint matched the original. The counts in [that file](runs/h100-1/tight/audit.csv) refer to replicas. Hybrid passed at 701 iterations and ADMM at 1,888. The difference remained 0.0693225 m/s on [both GPUs](runs/rtx-pro-6000-1/tight/audit.csv). The evidence is consistent with different stick/slip solutions. It establishes neither exact nonuniqueness nor which motion is physically preferable.

## Protocol

The [Modal runner](../../../tools/modal_contact_ablation.py) built revision `bc091b6` in CUDA 12.8.1 Release mode with 224 total constraint rows, targeting SM90 and SM120. [Instrumentation](instrument.py) changes only the disposable container. [The driver](bench.cpp) uses the existing foot fixtures. The production solver is unchanged. The same solver overlay served all runs. We extended the driver between phases for live trials, touchdown and audits. Each `device.txt` records the binary hash, GPU UUID, driver and power limit. Each timing phase used two fresh allocations of each GPU class. An allocation suffix pairs arms within a phase only.

**States.** All runs used 1 ms steps, Coulomb friction 0.6, contact stabilization 0.01, slop 1e-8 m, default gravity and no drives. Indices are zero-based.

- Ordinary (`frozen`, `touchdown`) uses joint stabilization 0.01. For each robot we took support index 8 and landing indices 13 and 14. Worlds repeat the eight landing offsets or a single stance. All 4,096 worlds had a positive normal load on each accepted batch.
- Difficult snapshots (`stress`) use joint stabilization 0.2. We selected H1 support indices 385–386 and G1 indices 967–968. H1 grid indices 9–13 use all 32,768 heights. World w starts at the foot support height plus 0.003 + 0.0002 (w mod 8) + 0.0002 floor(w/8) / 4096 metres with velocity (0.12, 0, −0.25) m/s. We used the existing hard cases for the smoke test and retained the full grid for analysis.
- Production FP64 elimination with warm starts advances to the requested pre-step state separately for each starting penalty. Snapshots use the same detector buffer, states and committed impulse history throughout. Candidate steps write scratch memory with no swap, including on failure. The live runs instead advance each arm on its own trajectory.

**Solves.** Both tolerances were 1e-8 except in the explicitly marked sensitivity check. The five error fields cover impulse consensus, dual change, feasibility, complementarity and friction. Recovery checks original joint rows. A failed world disqualifies its entire batch. For the frozen three-way comparison a separate replay checks a 64-bit rolling fingerprint of each scaled reduced matrix, right-hand side and starting impulse per world. The tags can differ across hardware. The same ordered contacts supply friction. Dispatch checks exclude unexpected fallback, mixed precision or use of a larger contact kernel.

| Arm | Rules |
| --- | --- |
| full, reduced | Cold FP64, no predictors or Newton, one 2,000 iteration pass, residual balancing every 25 iterations. Only the elimination switch changes. |
| admm, hybrid | Same warm predictor and production first-pass penalty schedule. One 2,000 iteration pass with no second pass from zero. Only hybrid can try the current selective correction. |
| newton | Direct local correction from the same initial impulse. Try shifts 1e-9, 1e-7, 1e-6, 1e-5, 1e-4 in order until success, each from the original guess with up to 12 evaluations and a local cutoff of 1e-11. Verify with one projection and the common physical tests. No ADMM linear solve or fallback. This is a test of the existing local routine, with no globalization. |
| live_full, live_reduced | Production options at 0.03 including the normal retry budget and mixed elimination where eligible. These runs compare deployed configurations. |

**Timing.** The 3,456 timed snapshot calls used ten warm-ups per arm per snapshot and six rotating-order synchronized trials. Times include instrumentation counters, assembly through integration and synchronization. Collision detection, downloads and fingerprints run outside the timer. Failed trials retain their elapsed time and can omit integration. The diagnostic replay supplies convergence statistics. A separate CUDA event replay reproduced the failure, iteration, evaluation, attempt and factor counts. It groups joint factorization with response construction, and recovery with validation. Event intervals can overlap across streams. They do not decompose wall time exactly.

Live trials include detection and any refusal handling. After ten warm-up steps or an earlier refusal, reset each arm and rotate order. Time three 50-step resets or one 200-step grid run per penalty and allocation, stopping an arm at its first timed refusal. The endpoint screen checks closure and penetration below 0.1 mm on eight representative ordinary worlds or all grid worlds. Failed rows have placeholder geometry. This screen omits the separate ground-load and root-motion checks of the full publication suite. We did not collect per-foot traces outside the discrepancy audit or measure controller performance.

## Reproduction and data

From the repository root, regenerate the tables from the archived runs with

```sh
python3 .notes/validation/contact-newton/analyze.py
```

For a fresh run in a Modal-enabled environment, use a separate invocation per phase. Output defaults to a sibling `replay/runs` directory to preserve the archive.

```sh
for phase in frozen touchdown stress live deployed
do
  modal run -m tools.modal_contact_ablation --phases "$phase"
done
for phase in audit tight
do
  modal run -m tools.modal_contact_ablation --phases "$phase" --allocations 1
done
python3 .notes/validation/contact-newton/analyze.py --directory .notes/validation/contact-newton/replay
```

Each [run](runs/) contains raw `trials.csv` and `results.csv` or `live.csv`, plus the program log. The unprofiled row of `results.csv` holds counters from the diagnostic replay. Fields `it`, `attempts`, `evals`, `successes`, `factors` and `penalty_changes` sum work over worlds. A shift success means the local equations passed, with final acceptance recorded separately. Empty systems count one zero-size factor call and perform no Newton work. `rows` describes world zero. `bytes` is reserved batch workspace. The [work totals](work.csv) sum each unprofiled diagnostic once, including failures. The [smoke pilot](smoke/) and both audit phases are excluded from timing summaries. The folder groups the joint and correction ablations because they share states, builds and trial collection.
