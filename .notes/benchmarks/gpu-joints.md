# Batched joint benchmark

Measured on Modal on 2026-12-02 UTC (2026-12-01 Pacific), using the CUDA 12.8.1
build of the four-bar benchmark. All correctness tests passed on both GPUs:
17,096 CUDA assertions and 9,942 packing/assembly assertions. Benchmark runs
also check every timed trajectory against CPU results; maximum observed state
error was 2.27e-13 (position, orientation angle, and velocity component norms).

Warp reconstruction is now the default. It was faster in nine of the ten
measured GPU/batch configurations. The exception was L4 at 4,096 worlds, where
warp round-trip time was 0.34% higher. Both kernels remain selectable; these
measurements do not establish a universal optimum for other models or GPUs.

All times below are median milliseconds for **50 timesteps**, from three trials
after warmup. GPU times include a full state/force upload and final state
download. CPU uses two workers on the same Modal host as the corresponding GPU
run; L4 and A100 had different CPU hosts. CPU setup and GPU construction are
excluded. The CPU API computes additional final pose/velocity diagnostics, so
these are end-to-end backend comparisons rather than identical arithmetic.

| GPU | Worlds | CPU, 2 workers | GPU thread | GPU warp | Warp / CPU throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| L4 | 1 | 1.25 | 47.38 | 38.65 | 0.03× |
| L4 | 16 | 10.42 | 50.77 | 42.27 | 0.25× |
| L4 | 128 | 77.22 | 136.91 | 113.98 | 0.68× |
| L4 | 1,024 | 622.65 | 619.35 | 603.88 | 1.03× |
| L4 | 4,096 | 2724.16 | 2342.28 | 2350.20 | 1.16× |
| A100 | 1 | 1.04 | 18.57 | 15.47 | 0.07× |
| A100 | 16 | 8.74 | 21.33 | 13.34 | 0.65× |
| A100 | 128 | 64.98 | 37.42 | 15.66 | 4.15× |
| A100 | 1,024 | 530.82 | 82.00 | 48.34 | 10.98× |
| A100 | 4,096 | 2233.94 | 180.62 | 160.65 | 13.91× |

At 4,096 worlds, A100 warp throughput was 1.27 million world-steps/second,
13.9× its two-worker CPU baseline. L4 warp throughput was 87,142
world-steps/second, 1.16× its CPU baseline. In this batch sweep, the first tested
size beating two CPU workers was 128 worlds on A100 and 1,024 on L4. Smaller
batches can be substantially slower on the GPU.

Warp reconstruction at 128 worlds reduced the A100 reconstruction/residual
stage from 0.465 ms to 0.0305 ms per step, and total round-trip time from
37.42 ms to 15.66 ms per trial. At 4,096 worlds the eigendecomposition dominated:
about 91% of summed stage time on A100 with warp, and 97% on L4. Improving that
solve or reducing its cost is a more promising next target than further tuning
reconstruction alone.

Stage timing comes from a separate instrumented pass. CUDA-event intervals can
include idle gaps between host launches; their sum need not match uninstrumented
wall time. Trials run in a fixed order and cloud scheduling and clocks can vary.
For example, the A100 thread run at 1,024 worlds ranged from 68.7 to 88.1 ms;
use the raw spread rather than treating every speedup as a stable hardware ratio.
No warm-start, graph capture, contact solve, or per-step state transfer is used.

See [benchmark methodology and commands](../../docs/development.md#gpu-joint-benchmark)
for reproduction. Raw results: [L4 CSV](gpu-joints-l4.csv),
[A100 CSV](gpu-joints-a100.csv), and
[hardware/build metadata and Modal run links](gpu-joints-hardware.json).

A subsequent [PCG comparison](gpu-pcg.md) evaluates an optional iterative
alternative to the eigendecomposition bottleneck identified here.
