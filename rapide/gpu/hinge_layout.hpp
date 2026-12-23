#pragma once

// The hinge kernels are compiled once per row count of a hinge: five rigid
// rows, or six with a drive row on the hinge axis. Loops over a hinge's
// rows, their registers and packed offsets are fixed at compile time.
// Each build has its own namespace and the batch selects one per model.
#ifndef RAPIDE_HINGE_ROWS
#define RAPIDE_HINGE_ROWS 5
#endif
#define RAPIDE_HINGE_JOIN_(a, b) a##b
#define RAPIDE_HINGE_JOIN(a, b) RAPIDE_HINGE_JOIN_(a, b)
#define RAPIDE_HINGE_NAMESPACE RAPIDE_HINGE_JOIN(hinge, RAPIDE_HINGE_ROWS)

namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE {
inline constexpr int hinge_rows = RAPIDE_HINGE_ROWS;
// One elimination panel per hinge.
inline constexpr int panel_rows = hinge_rows;
// The planner recognizes a final dense block of four hinges, or of five
// with two triangles of three hinges that share the middle one.
inline constexpr int serial_short = 4 * hinge_rows;
inline constexpr int serial_long = 5 * hinge_rows;
} // namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE
