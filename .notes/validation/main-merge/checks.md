# Maximal solver integration checks, 21 December 2026

This merge combines the contact optimizations and report draft from
`f4d39a1` with the configurable row limit, Newton bridge and scorecard
from `7ab4cb4`. The default remains 224 rows. In wider builds,
`__launch_bounds__` uses the block size of each assembly, solve and
recovery specialization. Small solves retain their own register budgets.

## Correctness

The macOS Release build with Coal passed all 23 CTest tests. On Modal,
the CUDA suite exercised the compiled maximum with frictionless points
and verified rollback on overflow, including a frictional G1 world.

| GPU and run | Rows | CUDA cases | Additional checks |
| --- | ---: | ---: | --- |
| [L4](https://modal.com/apps/nick-3/main/ap-tfaIUFkXLbCDEt9I00kO9m) | 224 | 57/57 | Newton contacts, complex geometry, ADMM and shape pairs |
| [RTX PRO 6000 Blackwell](https://modal.com/apps/nick-3/main/ap-A3Igq564MrglZzlZa1tdOb) | 1,024 | 57/57 | 6 robot model and 16 packing cases, batch rollout |
| [H100 80 GB HBM3](https://modal.com/apps/nick-3/main/ap-hwJvwY6PuRUh5dwEDlN8D8) | 1,024 | 57/57 | 6 robot model and 16 packing cases, batch rollout |

The two GPUs running the wide build returned identical CSVs for the free-body rollout.
All 1,024 positions after 1,000 steps of 1 ms agreed with the
semi-implicit Euler solution at CSV precision. The rollout is a check of
batch integration. The CUDA suite separately exercises contact.

On L4 the deep ellipsoid stress test flagged 34 of 64 worlds. The test
checks that these worlds clear their contacts and that any retained
normals are valid. The flags still limit deep-overlap support.

To repeat the GPU checks with Modal, run from the repository root.

```sh
RAPIDE_GPU_CONTACT_ROWS=224 uv run --locked --group modal modal run -m tools.modal_cuda --gpu L4 --newton --output-dir build/reconcile-224
RAPIDE_GPU_CONTACT_ROWS=1024 uv run --locked --group modal modal run -m tools.modal_cuda --gpu RTX-PRO-6000 --output-dir build/reconcile-1024
RAPIDE_GPU_CONTACT_ROWS=1024 uv run --locked --group modal modal run -m tools.modal_cuda --gpu H100 --output-dir build/reconcile-h100-1024
```

## Report data

Regenerating the [16,384-world tables](../foot-16k/protocol.md) and the
[scorecard](../../technical-report/scorecard.html) left the archived CSVs
and HTML byte-identical, including all 117 primary comparisons and 144
supplementary pairs. These throughput measurements retain their original
build identifiers. The merge checks measure correctness only.
