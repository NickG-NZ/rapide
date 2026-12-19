# Rapide and Steel 0.4.0 on homogeneous batches

The [protocol](protocol.md) describes the motion, timing boundaries,
settings and endpoint checks. The primary sweep keeps batch sizes fixed
and covers both default and screened settings. We also ran the 4,096
world cases on fresh instances with additional Steel options.

## Fresh 4,096-world runs with more Steel settings

Each speed is in millions of world-steps per second. Every ratio is Rapide divided by Steel. A number above one favors Rapide. The column headed Steel preset identifies the common choice on both GPUs.

| Workload | Steel preset | L4 Rapide | L4 Steel | L4 ratio | A100 Rapide | A100 Steel | A100 ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FR3 | reuse 1 | 5.784 | 19.892 | 0.291 | 20.315 | 19.262 | 1.055 |
| ANYmal C | reuse 1 | 4.161 | 11.027 | 0.377 | 14.096 | 12.754 | 1.105 |
| G1 arms | reuse 1 | 3.942 | 11.318 | 0.348 | 13.766 | 13.396 | 1.028 |
| H1 | reuse 1 | 2.740 | 6.674 | 0.411 | 10.427 | 9.252 | 1.127 |
| G1 | reuse 1 | 2.199 | 5.269 | 0.417 | 7.493 | 7.525 | 0.996 |
| Four-bar | direct | 10.007 | 24.171 | 0.414 | 44.599 | 19.981 | 2.232 |
| Shared payload | iterative 1 | 2.009 | 5.336 | 0.376 | 7.632 | 6.725 | 1.135 |
| Inline-four | direct | 2.230 | 8.578 | 0.260 | 7.889 | 10.674 | 0.739 |
| G1 support | 12 iterations | 0.870 | 1.428 | 0.609 | 2.903 | 2.276 | 1.276 |
| G1 landing | 12 iterations | 0.890 | 1.701 | 0.523 | 2.902 | 2.649 | 1.095 |
| ANYmal C support | 8 iterations | 1.562 | 4.035 | 0.387 | 4.856 | 5.135 | 0.946 |
| ANYmal C landing | 8 iterations | 1.606 | 4.437 | 0.362 | 4.876 | 5.564 | 0.876 |
| H1 support | 16 iterations | 0.909 | 1.451 | 0.626 | 3.275 | 2.307 | 1.420 |
| H1 landing | 24 iterations | 0.879 | 1.435 | 0.612 | 2.983 | 2.216 | 1.346 |

| GPU | Check | Five trees | Three loops | Six contact cases | All 14 | Faster cases |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L4 | Standard | 0.366 | 0.343 | 0.508 | 0.415 | 0 |
| L4 | Tight | 0.366 | 0.343 | 0.880 | 0.526 | 2 |
| A100 | Standard | 1.061 | 1.232 | 1.142 | 1.130 | 10 |
| A100 | Tight | 1.061 | 1.232 | 1.955 | 1.424 | 10 |

Rapide uses the tuned settings for all repeats, retaining the
1e-8 contact tolerances. Steel uses kinematics reuse throughout.
For contacts, we chose the smallest tested iteration count passing the
standard check at the same 0.01 stabilization. For the payload we selected
the one-iteration iterative solve after finding the direct version missed
the pose check. Both selections use the same settings on both cards.

The first table shows the standard check. The second table summarizes
geometric means. For the tight check only the Steel contact budgets change.
G1 landing needs 16, H1 support 128 and H1 landing 256 iterations in this
grid. Ratios count each workload once, and faster cases count any measured
lead. Small leads can change with the machine allocation.

[Repeat joint measurements](repeat/comparison.csv) ·
[Contact iteration sweeps](repeat-contact/comparison.csv)

## Primary sweep at 4,096 worlds

Both tables give millions of world-steps/s. The screened view uses
both defaults on the payload and the narrower 12/32/64/128 Steel grid for
contacts, selecting 12 on G1 and ANYmal C and 32 on H1. This difference in
settings and allocation accounts for the difference between these numbers
and the repeats. [Full primary measurements](comparison.csv)

### L4

| Workload | Default Rapide | Default Steel | Ratio | Screened Rapide | Screened Steel | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FR3 | 5.823 | 19.192 | 0.303 | 5.820 | 19.917 | 0.292 |
| ANYmal C | 4.145 | 10.335 | 0.401 | 4.154 | 11.246 | 0.369 |
| G1 arms | 3.958 | 11.093 | 0.357 | 3.958 | 11.700 | 0.338 |
| H1 | 2.778 | 6.421 | 0.433 | 2.781 | 6.877 | 0.404 |
| G1 | 2.230 | 5.111 | 0.436 | 2.225 | 5.485 | 0.406 |
| Four-bar | 0.088 | 15.254 | 0.006 | 10.049 | 24.473 | 0.411 |
| Shared payload | 2.012 | 4.690 | 0.429 | 2.012 | 4.690 | 0.429 |
| Inline-four | 2.239 | 4.936 | 0.454 | 2.234 | 8.730 | 0.256 |
| G1 support | 0.496 | 1.511 | 0.328 | 0.896 | 1.502 | 0.597 |
| G1 landing | 0.567 | 1.821 | 0.311 | 0.913 | 1.800 | 0.507 |
| ANYmal C support | 0.587 | 3.699 | 0.159 | 1.607 | 3.795 | 0.423 |
| ANYmal C landing | 0.685 | 4.131 | 0.166 | 1.647 | 4.276 | 0.385 |
| H1 support | 0.181 | 1.762 | 0.102 | 0.938 | 1.040 | 0.901 |
| H1 landing | 0.220 | 2.136 | 0.103† | 0.902 | 1.275 | 0.707 |

### A100

| Workload | Default Rapide | Default Steel | Ratio | Screened Rapide | Screened Steel | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FR3 | 15.814 | 14.029 | 1.127 | 19.675 | 14.995 | 1.312 |
| ANYmal C | 11.140 | 9.487 | 1.174 | 13.627 | 10.193 | 1.337 |
| G1 arms | 10.858 | 9.660 | 1.124 | 13.250 | 10.694 | 1.239 |
| H1 | 8.666 | 6.781 | 1.278 | 9.977 | 8.914 | 1.119 |
| G1 | 7.123 | 6.919 | 1.029 | 7.177 | 7.292 | 0.984 |
| Four-bar | 1.313 | 10.108 | 0.130 | 41.478 | 15.683 | 2.645 |
| Shared payload | 6.691 | 4.787 | 1.398 | 6.691 | 4.787 | 1.398 |
| Inline-four | 7.109 | 4.753 | 1.496 | 7.111 | 10.292 | 0.691 |
| G1 support | 1.643 | 2.197 | 0.748 | 2.914 | 2.278 | 1.279 |
| G1 landing | 2.008 | 2.573 | 0.780 | 2.905 | 2.645 | 1.098 |
| ANYmal C support | 2.367 | 4.512 | 0.525 | 4.872 | 4.629 | 1.053 |
| ANYmal C landing | 2.627 | 4.963 | 0.529 | 4.894 | 5.107 | 0.958 |
| H1 support | 0.724 | 2.551 | 0.284 | 3.288 | 1.591 | 2.067 |
| H1 landing | 0.858 | 2.987 | 0.287† | 2.990 | 1.887 | 1.584 |

† H1 landing at both engine defaults exceeds the cross-engine link position threshold. The default timing remains visible for diagnosis.

## Primary sweep by batch size

| GPU | Worlds | Default, raw | Five trees | Three loops | Six contact cases | Screened, all 14 | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L4 | 1,024 | 0.284 | 0.516 | 0.630 | 0.656 | 0.597 | 0 |
| L4 | 4,096 | 0.207 | 0.359 | 0.356 | 0.562 | 0.434 | 0 |
| L4 | 16,384 | 0.236 | 0.474 | 0.368 | 0.596 | 0.495 | 0 |
| A100 | 1,024 | 1.046 | 1.586 | 2.141 | 1.787 | 1.780 | 14 |
| A100 | 4,096 | 0.702 | 1.191 | 1.367 | 1.291 | 1.270 | 11 |
| A100 | 16,384 | 0.550 | 0.881 | 0.857 | 1.151 | 0.982 | 5 |

Default ratios include the one missed check per row. All group columns use the screened settings.

### Joint-only G1

| GPU | Worlds | Default Rapide | Default Steel | Screened Rapide | Screened Steel | Screened ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L4 | 1,024 | 2.167 | 3.890 | 2.169 | 4.091 | 0.530 |
| L4 | 4,096 | 2.230 | 5.111 | 2.225 | 5.485 | 0.406 |
| L4 | 16,384 | 2.107 | 3.867 | 2.092 | 3.926 | 0.533 |
| L4 | 65,536 | 2.011 | 2.911 | 2.010 | 2.832 | 0.710 |
| A100 | 1,024 | 4.533 | 3.021 | 4.469 | 3.064 | 1.459 |
| A100 | 4,096 | 7.123 | 6.919 | 7.177 | 7.292 | 0.984 |
| A100 | 16,384 | 7.883 | 8.072 | 7.868 | 8.837 | 0.890 |
| A100 | 65,536 | 7.562 | 7.950 | 7.564 | 7.435 | 1.017 |
