"""Add the sliding experiment to a private copy of the dynamic shell solver."""

import sys
from pathlib import Path

src = Path("rapide/deformable/simulator.hpp")
fast = "--accelerate" in sys.argv
out = Path("build/hammock") / ("accelerate" if fast else "include") / src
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
# Cache the candidate list across evaluations at exactly the same coordinates.
# The argument values change on each line search, even at a shared address.
old = """  std::vector<ContactPair> active_pairs(const Eigen::Matrix3Xd &y) const {
    return contact_->candidates(y, y, options_.contact_distance);
  }"""
new = """  mutable Eigen::Matrix3Xd cached_positions_;
  mutable std::vector<ContactPair> cached_pairs_;
  mutable double cached_gap_ = -1;
  const std::vector<ContactPair>& active_pairs(const Eigen::Matrix3Xd &y) const {
    if (cached_gap_ != options_.contact_distance || cached_positions_ != y) {
      cached_pairs_ = contact_->candidates(y, y, options_.contact_distance);
      cached_positions_ = y;
      cached_gap_ = options_.contact_distance;
    }
    return cached_pairs_;
  }"""
assert text.count(old) == 1
text = text.replace(old, new)
if fast:
    text = text.replace(
        "#pragma once",
        '#pragma once\n#include ".notes/validation/hammock/cholesky.hpp"',
    )
    begin = text.index("          // Contact pairs change the sparsity")
    end = text.index("          if (positive)", begin)
    text = (
        text[:begin]
        + """          const bool positive=cholesky_direction(hessian, rhs, direct);
"""
        + text[end:]
    )
    text = text.replace(
        "      bool contacts = false;",
        "      Eigen::VectorXd direct;\n      bool contacts = false;",
    )
    text = text.replace(
        "direction = ldlt_.solve(rhs);", "direction = std::move(direct);"
    )
out.write_text(text)


# Two disjoint meshes share the same contact solve. Supply the second
# component's precomputed masses, hinges and membrane law in our local copy.
def patch_header(name, changes):
    code = src.with_name(name).read_text()
    for before, after in changes:
        assert code.count(before) == 1
        code = code.replace(before, after)
    out.with_name(name).write_text(code)


patch_header(
    "shell.hpp",
    [
        (
            "  ShellMaterial material_;",
            """  friend struct TwoSheets;
  std::vector<StVKMembrane> sheet_laws_;
  ShellMaterial material_;""",
        ),
        (
            "      return membrane_;",
            "      return sheet_laws_.empty() ? membrane_ : sheet_laws_[t];",
        ),
    ],
)
patch_header(
    "drag.hpp",
    [
        (
            "struct AirDrag {",
            """struct AirDrag {
  struct Upper {
    int first_vertex;
    double area_density, normal_damping_rate, added_mass_ratio;
  };
  std::optional<Upper> upper;""",
        ),
        (
            "has_inertia_ = air.added_mass_ratio > 0;",
            """has_inertia_ = air.added_mass_ratio > 0 ||
                   (air.upper && air.upper->added_mass_ratio > 0);""",
        ),
        (
            "      const double mass = fraction * shell.material().area_density *",
            """      const auto *top = air.upper && a >= air.upper->first_vertex
                            ? &*air.upper : nullptr;
      const double mass = fraction * (top ? top->area_density : shell.material().area_density) *""",
        ),
        (
            "air.normal_damping_rate * mass",
            "(top ? top->normal_damping_rate : air.normal_damping_rate) * mass",
        ),
        (
            "air.added_mass_ratio * mass",
            "(top ? top->added_mass_ratio : air.added_mass_ratio) * mass",
        ),
    ],
)
