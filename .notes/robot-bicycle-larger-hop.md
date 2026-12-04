# Slightly larger actuator-driven hop

2026-12-03. Replaces the default `--jump` settings with a 450 N m opening motor
limit, 0.63 rad target, and gains 12000 N m/rad and 300 N m s/rad. Ordinary
(non-jump) model settings still use the 400 N m limit. The video reads its torque
limit from telemetry rather than assuming a fixed value.

| Timestep | Both wheels airborne (>1 mm) | Peak simultaneous clearance |
| --- | ---: | ---: |
| 0.5 ms | 0.2235 s | 0.0642340 m |
| 0.25 ms | 0.2235 s | 0.0642424 m |

This increases the original hop from 4.07 cm to 6.42 cm. Both runs land on both
wheels. Peak recorded input angle is 0.65966 rad, below the upper stop at
0.69813 rad. Motor torque saturates at the stated 450 N m. There is no imposed
vertical motion or external lifting force; the same per-step zero-contact-force
and landing checks from the original jump apply.

[Video](validation/robot-bike-larger-hop/robot-bike-jump.mp4),
[peak frame](validation/robot-bike-larger-hop/robot-bike-jump.png),
[recording](validation/robot-bike-larger-hop/jump.json),
[telemetry](validation/robot-bike-larger-hop/jump.csv),
[refined telemetry](validation/robot-bike-larger-hop/refined.csv),
[verification](validation/robot-bike-larger-hop/verification.txt), and
[refined verification](validation/robot-bike-larger-hop/refined-verification.txt).
The video retains 0.5x playback. Reproduce using the `--jump` commands in
`docs/robot-bicycle.md`; the preceding 4 cm video remains tracked separately.
