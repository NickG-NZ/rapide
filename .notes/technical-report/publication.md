# Rapide maximal solver publication review

**Contact ablations, 29 December.** [Evidence and limits](../validation/contact-newton/protocol.md) for Tables 6a and 6b. Joint elimination reduced wall time in all 72 matched pairs against Rapide’s full path. Selective Newton correction improved completion on difficult contacts. Check stick and slip choices under feedback before claiming equivalent motion.

21 December 2026 · Code snapshot `f4d39a1` · [Draft](rapide.md) · [Draft PDF](rapide.pdf) · [Interactive scorecard](scorecard.html) · [All pairs](scorecard.csv)

**Freeze the maximal solver for this report.** The contribution is parallel
sparse elimination on a fixed graph, reuse of that factorization for
Coulomb contact, and mixed precision with checks on the original equations.
The evidence supports a specific throughput lead over Steel 0.4.0 on H100
at all three measured batch sizes. It also shows when other hardware,
batch sizes and loop structures favor Steel. Keep those comparisons in the main results.

## What we can say today

All ratios are Rapide divided by Steel. Each case contributes one vote to
a geometric mean. Counts use unrounded median rates. The primary grid
contains all 117 planned pairs. Each pair ran on the
same device allocation. Different suites and GPUs used different builds.
These are short, reset, homogeneous batches with eight starts or loads.
The timing includes per-step synchronization and, on feet, collision
detection. The timed work excludes controllers, rendering and setup.

| GPU | Worlds | Joint-only, 7 | Feet, 6 | All 13 | Faster | Tight subset, 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | 4,096 | 1.27× | 1.36× | **1.31×** | 13/13 | 1.28× |
| H100 | 16,384 | 0.99× | 1.21× | **1.08×** | 5/13 | 1.03× |
| H100 | 32,768 | 1.15× | 1.11× | **1.13×** | 9/13 | 1.10× |
| RTX PRO 6000 | 4,096 | 0.96× | 0.90× | 0.94× | 3/13 | 0.92× |
| RTX PRO 6000 | 16,384 | 0.70× | 0.69× | 0.70× | 0/13 | 0.67× |
| RTX PRO 6000 | 32,768 | 0.69× | 0.66× | 0.68× | 0/13 | 0.66× |
| L4 | 4,096 | 0.67× | 0.51× | 0.59× | 0/13 | 0.59× |
| L4 | 16,384 | 0.84× | 0.62× | 0.73× | 1/13 | 0.73× |
| L4 | 32,768 | **1.08×** | 0.63× | 0.84× | 5/13 | 0.87× |

The [16,384-world sweep](../validation/foot-16k/protocol.md) adds 18
contact comparisons on the newer build and 18 more with 1,024 rows.
Use the 224-row measurements in the main table. At fixed settings, the
larger build reduced throughput by 3.7% on H100, 4.8% on RTX and 4.6%
on L4. This measures the cost of reserving more rows for the same robot
workloads. Use the “1,024 rows” study for those comparisons against Steel.

### Where the ratios come from

* **H100** leads on all five trees and both loops at 4,096. At 16,384,
  the payload and all four humanoid foot cases win. Between 16,384 and
  32,768 the joint-only geometric means move from 26.19 to 27.63 million world-steps/s on Rapide
  and from 26.47 to 24.09 on Steel. Repeat this comparison before drawing
  architectural conclusions. At 32,768 the four losses are FR3, inline-four,
  ANYmal C support and ANYmal C landing.
* **RTX PRO 6000 Blackwell** gains substantially from the later contact
  work. At 4,096 the three leads are the payload (1.27×), G1 support
  (1.024×) and H1 landing (1.11×). The G1 margin merits a repeat. At
  32,768 the sharpest gaps are ANYmal C landing (0.45×) and inline-four
  (0.49×).
* **L4** gains relative to Steel as the batch grows. Joint-only at 32,768
  wins on ANYmal C, G1 arms, H1, G1 and payload. Rapide's geometric mean
  changes from 5.88 to 5.72 million world-steps/s between 4,096 and 32,768,
  while Steel goes from 8.81 to 5.30. Steel leads all six contact tasks
  at all three sizes.
* **Loops** split even on the same device. On H100 the full-rank, 76-row
  bimanual payload reaches 1.80×, 1.37× and 1.61× in ascending batch order.
  The 65-row, rank-53 inline-four reaches 1.08×, 0.87× and 0.96×. These two
  mechanisms already support a substantive discussion of topology and rank.
* **A100 and four-bar** remain historical controls. In the
  [14-case loop study](../validation/closed-loops/protocol.md), A100 at
  4,096 averaged 1.20× with 10 leads. Four-bar, payload and inline-four
  reached 2.08×, 1.53× and 0.99×, respectively. The four-bar reached
  0.66× on L4. The [earlier fixed-preset grid](../validation/homogeneous-steel/results.md)
  on A100 averaged 1.78×, 1.27× and 0.98× at 1,024, 4,096 and 16,384.
  Both studies include a four-bar with its own reference check. Use the
  study selector to inspect these separately from the 13-case comparison.

## Close before submission

1. **Pin the code and the claim.** Identify the candidate SHA, row budget,
   device names, launch configuration, dependency pins and presets. Preserve
   the suite as defined, including both losses and near ties. Title the
   result as a comparison with Steel 0.4.0 on these models and GPUs.
   Automatic defaults, sustained training speed and a lead over all other
   solvers would each require different evidence.
2. **Check completion first.** Use the ongoing 2,000-step tests for
   controlled motion. Record model, timestep, control and detector cost,
   start distribution, active contacts, completed worlds and steps, first
   rejection, retries, worst residual, closure drift, penetration, slip and
   control outcome. Distinguish a solver rejection from a controller fall.
   Report elapsed time and latency tails for equivalent completed work.
   A passive collapse can give different contact workloads in the two engines.
3. **Revisit known strict failures on the candidate.** The separate L4
   [accuracy study](../accuracy-comparison.md)
   found 7/18 ground scenarios completed at 1e-8 on `d256cfc`, eight worlds,
   joint/contact stabilization 0.2 and penalty 0.03. All three stands
   passed. G1 and H1 each rejected drop, fall, collapse and walk. ANYmal C
   rejected collapse and walk, and the brick rejected drop. Check which
   of these the new tests cover before scheduling any replays. Start with
   H1 walk, G1 collapse and brick drop if uncovered. All three failures
   occurred in the first 0.2 s. A strict claim on the full set requires
   checking all affected cases. Keep adaptive tolerance retries separate.
   Disclose remaining failures and narrow the supported scenarios if needed.
4. **Confirm the headline on the frozen build.** First repeat both H100
   endpoints on a fresh allocation with both engines and identical presets.
   Include 16,384 joint-only to check the crossover. Retain raw trials,
   report spread and record failed presets. For a single-version paper,
   repeat the L4 and RTX endpoints on the same candidate too. For an
   experiment-by-experiment paper, cite the existing SHAs explicitly.
5. **Update the manuscript and regenerate the PDF together.** Revise
   sections 3–4, 6 and appendix A. The newer RTX path supports compact
   humanoid elimination, predicts changes in support and corrects stalled
   grazing impacts. Add the 16,384-world measurements and replace the two
   RTX rows in the foot contact table and the corresponding 13-case means if using these results. Keep the earlier comparison in the
   ablations. The chart's “Draft RTX” view reproduces the prior rows.

| RTX PRO 6000 | Rapide M/s | Steel M/s | Contact ratio, draft → later | Faster | All 13, draft → later |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 5.89 | 6.53 | 0.65× → 0.90× | 2/6 | 0.80× → 0.94× |
| 32,768 | 6.98 | 10.52 | 0.45× → 0.66× | 0/6 | 0.57× → 0.68× |

The cross-study changes also reflect allocations and Steel preset grids.
Use [same-allocation controls](../validation/transfer-rtx/final/speedup.csv)
to isolate changes between the two final RTX builds. The later [200-step H1 stress test](../validation/transfer-rtx/heights.csv)
completed 32,768 distinct heights on RTX at 1e-8, peaking at 1,501
iterations with penalty 0.03. That is useful evidence about grazing impacts
on one fixture. The broader strict-completion question remains open.

### Capacity and future directions

At `f4d39a1`, [joint storage](../../rapide/gpu/joints.hpp) allows 128
bilateral rows. [Coupled storage](../../rapide/gpu/contacts.hpp) allows
224 total rows. Since `bddc0fc` the CMake option
`RAPIDE_GPU_CONTACT_ROWS` permits 224–1,024 in steps of 32. With J joint
rows, floor((R − J) / 3) frictional points fit a budget R. A 115-row G1
therefore has 36 points by default and 303 in a 1,024-row build. The
96-row reduced contact path handles up to 32 frictional points. The main
foot benchmarks use four or eight points. The wide L4 capacity test
reached 340 points on 85 independent boxes without joints, taking 1,077 ms
per step for 64 worlds. State capacity and measured throughput separately.

Existing contact warm starts belong in the method. Defer further warm-start
prediction, ABA with direct loop closure and PGS, matrix-free maximal PCG,
and automatic dispatch between these and proximal ADMM. None is needed
to explain the archived results. Only pursue changes before submission
that address a demonstrated failure in the intended claim.

## Audit and reproduction

From the repository root, run the following with NumPy available.

```sh
python3 .notes/technical-report/scorecard.py
```

The script replays the [comparison code](../../tools/compare_homogeneous.py)
against archived timing records and endpoint poses. It checks presets,
rates, ratios, errors and pass flags against the selected CSVs. It writes
261 pairs including 117 primary, 18 at 1,024 rows, 12 earlier RTX,
28 earlier loop-study and 86 early-grid records. Source directories in the CSV are relative to
`.notes/validation/`. The ratio range divides the fastest Steel time by the
slowest Rapide time and vice versa. It describes three-trial sensitivity
within an allocation. It cannot quantify between-allocation uncertainty.

| Primary source | Rapide | Selection |
| --- | --- | --- |
| [H100 joints](../validation/hinge-refinement/protocol.md) | `1ae2d33` | Paired, tight |
| [L4 and RTX joints](../validation/hinge-jacobian/protocol.md) | `b6dd3e3` | Confirmation, tight |
| [All feet at 16,384](../validation/foot-16k/protocol.md) | `f4d39a1` | 224 rows, standard, eight Steel presets |
| [L4 and H100 feet at 4,096 and 32,768](../validation/contact-throughput/confirm/) | `c85ec65` | Confirmation, standard, shortlisted Steel presets |
| [RTX feet at 4,096 and 32,768](../validation/transfer-rtx/final/reference/) | `920d108` | Final sweep, standard, eight Steel presets |

For each task, select the fastest passing Steel preset and fastest compatible
Rapide preset at 1e-8 solver tolerances. Endpoint checks compare all moving
links in eight sampled worlds after 50 × 1 ms. Tight limits are 0.05 mm
for gaps, penetration and position differences, and 0.5 mrad for orientation.
Standard limits are 0.10 mm for gaps and penetration, 0.50 mm for position
and 5 mrad for orientation. H1 support and landing pass only the standard
screen, with cross-engine position differences around 0.289 and 0.453 mm.
The selected RTX G1 landing pair at 16,384 also misses the tight screen.
The 11-case sensitivity column excludes both H1 foot cases everywhere.
For that one G1 landing pair it uses the [passing Steel preset](../validation/foot-16k/tight.csv)
`reuse12` instead of `i12`. The 13-case means retain the primary selections.

### Additional evidence

The [accuracy harness](../accuracy-comparison.md) uses a different
Newton revision, collision geometry and trajectories from the speed
measurements. Its [completion results](../validation/accuracy/completion.csv)
apply to that build. See the [capacity study](../contact-row-limit.md)
and [L4 box measurements](../validation/contact-rows/l4-1024/capacity.csv)
for tests with hundreds of active contacts.

The revision identifiers in this review describe the original benchmark
builds. Some of those builds were local experiments. The archived data
suffice to regenerate the scorecard without checking out those revisions.
