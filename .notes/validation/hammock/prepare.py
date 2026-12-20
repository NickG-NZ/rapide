"""Add the sliding experiment to a private copy of the dynamic shell solver."""

from pathlib import Path

src = Path("rapide/deformable/simulator.hpp")
out = Path("build/hammock/include") / src
out.parent.mkdir(parents=True, exist_ok=True)
text = src.read_text()
for after, extra in [
    ("#pragma once", '#include ".notes/validation/hammock/sliding.hpp"'),
    ("  double contact_stiffness = 100;", "  double sliding_mu = 0;"),
    (
        "    inertia_ = 1 / (dt * dt);",
        """    sliding_.prepare(contact_.value(), x_, dt, options_.contact_distance,
                     options_.contact_stiffness, options_.sliding_mu);""",
    ),
    (
        "    double value = shell_.energy(y, membranes_) + contact_energy(y);",
        "    value += sliding_.eval(x_, y);",
    ),
    (
        "    const double scale = contact_scale();",
        "    sliding_.eval(x_, y, &gradient, hessian);",
    ),
    ("  std::optional<SelfContact> contact_;", "  Sliding sliding_;"),
]:
    assert text.count(after) == 1
    text = text.replace(after, after + "\n" + extra)
out.write_text(text)
