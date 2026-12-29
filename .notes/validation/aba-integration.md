# ABA integration checks

The integration combined main at `10c5abf` with the articulated solver and controller branch at `e6c9024`. We retained main's matrix-free solver, effort-limited drives and report build. Both builds below used Release mode with Coal disabled.

| Check | Result |
|---|---|
| CPU | All 21 CTest suites passed. The ANYmal and H1 walk examples compiled. |
| [H100 80 GB, SM 90](https://modal.com/apps/nick-3/main/ap-XhKm4N3fzX8bqlHwIZ6nEn) | The CUDA, robot model, GPU packing and articulated suites passed. All five Python controller tests passed. |
| [Contact reference](contact-accuracy/protocol.md) | Rerunning the analysis and Pinocchio 3.8.0 check on the saved fixtures reproduced the tracked results. |
| [Technical report](../technical-report/rapide.pdf) | The rebuilt report contains 13 pages. All ten section titles and ten page numbers in the contents link to the intended sections. |

The H100 run exercised integration and correctness. The benchmark tables retain their original measurement revisions. We did not remeasure throughput or rerun long controller trajectories on the merged revision.
