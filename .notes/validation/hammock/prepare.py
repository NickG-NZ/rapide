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
