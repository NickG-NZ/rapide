# H1 diagnostic sweeps

[Trials](trials.csv) and [stress runs](stress.csv) use the H1 landing
from `gpu_foot_benchmark` at 1 ms over 200 steps with warm starts, 0.03
initial penalty and 0.2 joint stabilization unless specified. All
diagnostic runs check convergence. Stage times come from a single
profiled replay. A failed row gives the one-based step, zero-based
world and solver report at failure. Empty fields indicate no final
state or no failure. `oldstress` uses c762f5a. `stress` uses the final
solver. Trials vary one part of the solver at a time.

## Scenarios

Number worlds from zero. Start with the eight standard heights repeating
in order. For 64-world runs let `g = floor(w / 8)`. Angles rotate the
horizontal velocity from +x towards +y.

- `regular` uses eight worlds. `wide` uses the benchmark's 4,096 distinct heights.
- `height` adds 0.025 g mm. `soft`, `strong` and `full` use these same
  heights with joint stabilization of 0.01, 0.5 and 1.0. The soft case
  reports joint drift separately without the 0.1 mm final closure gate.
- `speed` and `speed2` use 0.06 + 0.02 g and 0.07 + 0.02 g m/s.
- `yaw` and `yaw2` use 0.1 (g − 4) and 0.1 (g − 3.5) radians.
- `mix` uses the height offsets and speed `0.09 + 0.01 ((5 w) mod 8)`
  at angle `0.01 (((37 w) mod 64) − 31.5)`.

## Trial settings

- `start` moved the recurring redistribution schedule from iteration
  1,200 to the indicated parameter for all reduced friction solves.
- `gates` enabled early redistribution every 100 iterations starting
  at the parameter. Mode 1 requires previous positive load. Modes 2
  and 3 require both residuals below 100 and 1,000 times tolerance,
  respectively. Modes 4 and 7 additionally require load at 1,000 and
  100 times tolerance. Mode 5 tests penalty below 0.001. Mode 9 tests
  one interval with load.
- `hold` compares the original schedule (0), recurring early intervals
  with load (1) and one early interval with load (2). The parameter
  gives the starting iteration. Subsequent experiments use 100 and 2.
- `mix` changes the late penalty from the indicated iteration. Mode 0
  is a control. Modes 1–2 turn cycling off or on, 3–4 lower the first
  half to 1e-5 or 3e-5, 5 lowers the second to 0.01, 6–7 fix 1e-5 or
  1e-6, 8 cycles 1e-5 and 0.01, 9–11 cap at 1e-4, 1e-5 or 1e-6.
- `drift` tests a step radius in percent of the impulse/dual norm for
  nearly constant drift. Modes 1–5 compare squared curvature to squared
  drift times 1e-8, 1e-10, 1e-12, 1e-6 or 1e-14. Mode 0 records the
  control. Mode 6 uses a fixed number of cycles.
- `edge` extrapolates to the first cone crossing with a multiplier
  of `1 + (parameter − 100) 1e-6`. The relative slack cutoff is 1e-12
  in modes 0 and 3, zero in mode 1 and 1e-6 in mode 2.
- `shift` moves the proximal reference on a crossing, except mode 8.
  Mode 0 continues cycling. Mode 4 returns to residual balancing.
  For the others let p be the parameter times 1e-6. Modes 1 and 8 fix
  p, 2 cycles p and 0.1, 3 cycles 1e-4 and p, 5–6 cycle p and 0.01
  or 0.001, and 7 uses 25 iterations at p followed by 75 at 0.1.

[Drift samples](drift.csv) record the cycle estimates in world 47 at
step 15 for two rejected configurations. The first uses the original
bounded secant after early redistribution, and the second moves the
proximal reference but keeps cycling. The columns after iteration are
the extrapolation coefficient, squared change norm, squared state norm,
squared norm of the second difference and its dot product with the
change. The state combines projected impulse and unscaled dual.
