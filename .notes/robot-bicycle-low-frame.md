# Lower frame and forward linkage mount

2026-12-03. Refines the four-bar robot bicycle to match the reference layout.

- Main linkage pivot moves from x=-0.10 to x=+0.22 m relative to wheelbase
  midpoint: 32 cm forward, near the steering head. It also moves 6 cm down.
- Top tube rear attachment drops 22 cm; the head/fork origin drops 12 cm.
  Top tube height is now 26–30 cm above the axles. Separate frame braces carry
  the forward linkage mount, decoupling it from the low top tube.
- Lowered head position updates actual fork and steering-joint geometry; moving
  the mount updates the carrier, all linkage bodies and their actual COM poses.
  Four-bar dimensions, motor settings, wheelbase and wheel radius are unchanged.
- Body masses and frame inertia remain the existing lumped design approximations;
  tube visuals are not a structural mass or stiffness calculation.

Validation: [559 assertions passed](validation/robot-bike-low-frame/tests.txt).
Neutral and opening/closing rollouts both completed four seconds. Neutral final
loads are approximately 331 N rear and 351 N front; both wheels remain loaded
throughout the opening maneuver. Torso tilt reaches approximately 74.8 degrees.

[Folded](validation/robot-bike-low-frame/folded.png) and
[raised](validation/robot-bike-low-frame/raised.png) images were visually checked.
[Opening telemetry](validation/robot-bike-low-frame/opening.csv),
[neutral telemetry](validation/robot-bike-low-frame/neutral.csv), and the
[201-frame recording](validation/robot-bike-low-frame/opening.json) are tracked.
Interactive playback is exported to `build/robot-bike-low-frame/robot-bike.html`.

This supersedes the mounting geometry in the earlier four-bar validation while
retaining its CPU maximal solver and stated collision/control scope.
