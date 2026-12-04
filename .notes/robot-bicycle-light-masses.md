# Lighter frame and torso

2026-12-03. User-specified mass revision:

| Component | Mass |
| --- | ---: |
| Carbon-frame target | 3 kg |
| Fork | 2 kg |
| Two wheels | 3 kg |
| Roll carrier | 1 kg |
| Input link | 3 kg |
| Coupler | 2 kg |
| Follower | 1.5 kg |
| Bike/linkage subtotal | 15.5 kg |
| Torso | 25 kg |
| Total | 40.5 kg |

The frame was 12 kg and the torso 45 kg. Frame inertia and combined coupler/torso
COM and inertia are recomputed from the specified masses. Tire preload and
servo gravity compensation also use the updated masses. Frame material is a
mass target in this rigid-body model, not a carbon laminate stiffness model.
No extra ballast is added to force the bike subtotal to 20 kg.

[559 assertions passed](validation/robot-bike-light/tests.txt), including mass,
COM, initial support, closed-loop motion and reaction checks. The
[neutral rollout](validation/robot-bike-light/neutral.csv) completed four seconds.
The existing 450 N m jump settings were retained: the
[jump rollout](validation/robot-bike-light/jump.csv) reports 0.378 s airborne and
0.166842 m peak simultaneous clearance, then landing on both wheels
([verification](validation/robot-bike-light/jump-verification.txt)). This is a
functional check, not a new timestep-convergence study. Previously committed
videos remain historical recordings of the heavier configuration; no new video
was requested in this mass revision.
