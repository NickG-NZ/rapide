#pragma once
#include <stdexcept>

namespace rapide {

// Only for joint-only Baumgarte steps on grounded revolute trees. Other
// topologies keep the standard update. Curvature adds the quadratic motion
// of the hinge frames to the velocity target. Projected also closes the
// anchors and aligns the axes after integration, retaining the free twist
// and solved world velocities. Neither adds a second impulse solve.
enum class HingeIntegration { Standard, Curvature, Projected };

inline void validate_hinge_integration(HingeIntegration mode) {
  if (mode != HingeIntegration::Standard && mode != HingeIntegration::Curvature &&
      mode != HingeIntegration::Projected) {
    throw std::invalid_argument("Invalid hinge integration mode");
  }
}

} // namespace rapide
