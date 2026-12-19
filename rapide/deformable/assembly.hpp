#pragma once

#include "rapide/deformable/shell.hpp"
#include <Eigen/SparseCore>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace rapide::deformable {

/** Preallocated assembly of the free-vertex elastic Hessian plus the
 *  inertia diagonal into a fixed compressed-column pattern, laid out for
 *  GPU execution:
 *
 *  1. element pass: every element writes its dense Hessian into its own
 *     slots (`Shell::element_hessians`), no conflicts;
 *  2. gather pass: every nonzero sums its precomputed list of slots (CSR
 *     `offsets`/`slots`) plus its inertia term, no atomics.
 *
 *  The pattern, the slot lists and the matrices are built once per set of
 *  pinned vertices; each Newton iteration only rewrites the value arrays.
 *  The exact and the PSD-projected Hessians share one pattern. */
class HessianAssembler {
public:
  using Sparse = Eigen::SparseMatrix<double>;

  /** `dof[i]`: free index of vertex i, or -1 when pinned. */
  HessianAssembler(const Shell &shell, const std::vector<int> &dof,
                   int free_count) {
    const int n = 3 * free_count;
    const auto &triangles = shell.triangles();
    const auto &hinges = shell.hinges();
    triangle_slots_ = 81 * static_cast<long>(triangles.size());
    // (row, col, slot) of every element entry between free dofs; slot < 0
    // marks the inertia diagonal of dof -slot - 1.
    struct Entry {
      int row, col;
      long slot;
    };
    std::vector<Entry> entries;
    const auto add = [&](const auto &v, int count, long base) {
      const int size = 3 * count;
      for (int a = 0; a < count; ++a) {
        for (int b = 0; b < count; ++b) {
          const int da = dof[v[a]], db = dof[v[b]];
          if (da < 0 || db < 0) {
            continue;
          }
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              entries.push_back({3 * da + i, 3 * db + j,
                                 base + (3 * b + j) * size + 3 * a + i});
            }
          }
        }
      }
    };
    for (size_t t = 0; t < triangles.size(); ++t) {
      add(triangles[t], 3, 81 * static_cast<long>(t));
    }
    for (size_t e = 0; e < hinges.size(); ++e) {
      add(hinges[e], 4, triangle_slots_ + 144 * static_cast<long>(e));
    }
    for (int k = 0; k < n; ++k) {
      entries.push_back({k, k, -1 - k});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry &a,
                                                 const Entry &b) {
      return a.col != b.col ? a.col < b.col : a.row < b.row;
    });
    std::vector<int> vertex_of(free_count);
    for (size_t i = 0; i < dof.size(); ++i) {
      if (dof[i] >= 0) {
        vertex_of[dof[i]] = static_cast<int>(i);
      }
    }
    // Compressed-column pattern and the per-nonzero slot lists.
    std::vector<Eigen::Triplet<double>> pattern;
    for (size_t k = 0; k < entries.size(); ++k) {
      if (k == 0 || entries[k].row != entries[k - 1].row ||
          entries[k].col != entries[k - 1].col) {
        pattern.emplace_back(entries[k].row, entries[k].col, 0.);
      }
    }
    exact_.resize(n, n);
    exact_.setFromTriplets(pattern.begin(), pattern.end());
    exact_.makeCompressed();
    projected_ = exact_;
    const long nonzeros = exact_.nonZeros();
    offsets_.assign(nonzeros + 1, 0);
    mass_.assign(nonzeros, 0);
    slots_.clear();
    long nz = -1;
    for (size_t k = 0; k < entries.size(); ++k) {
      if (k == 0 || entries[k].row != entries[k - 1].row ||
          entries[k].col != entries[k - 1].col) {
        ++nz;
        offsets_[nz] = static_cast<long>(slots_.size());
      }
      if (entries[k].slot < 0) {
        const int d = static_cast<int>(-1 - entries[k].slot);
        mass_[nz] = shell.masses()(vertex_of[d / 3]);
      } else {
        slots_.push_back(entries[k].slot);
      }
    }
    offsets_[nonzeros] = static_cast<long>(slots_.size());
    triangle_exact_.resize(triangle_slots_);
    triangle_projected_.resize(triangle_slots_);
    hinge_.resize(144 * hinges.size());
  }

  /** Refill the value arrays at positions `x` with inertia weight
   *  `inertia` (1/dt^2, or 0 for statics): the exact Hessian if `exact`,
   *  a PSD one if `projected` (see Shell::element_hessians for
   *  `clamp_compression`). `shell` is the one the assembler was built
   *  for. */
  void assemble(const Shell &shell, const Eigen::Matrix3Xd &x, double inertia,
                bool exact, bool projected, bool clamp_compression = false,
                Shell::Membranes laws = {}) {
    shell.element_hessians(x, exact ? triangle_exact_.data() : nullptr,
                           projected ? triangle_projected_.data() : nullptr,
                           hinge_.data(), clamp_compression, laws);
    double *e = exact_.valuePtr(), *p = projected_.valuePtr();
    const long nonzeros = exact_.nonZeros();
    for (long k = 0; k < nonzeros; ++k) {
      const double diagonal = inertia * mass_[k];
      double se = diagonal, sp = diagonal;
      for (long s = offsets_[k]; s < offsets_[k + 1]; ++s) {
        const long slot = slots_[s];
        if (slot < triangle_slots_) {
          se += exact ? triangle_exact_[slot] : 0;
          sp += projected ? triangle_projected_[slot] : 0;
        } else {
          const double h = hinge_[slot - triangle_slots_];
          se += h;
          sp += h;
        }
      }
      if (exact) {
        e[k] = se;
      }
      if (projected) {
        p[k] = sp;
      }
    }
  }

  /** Add a vertex-local contribution after assembly. Every free vertex
   *  belongs to a triangle, so its complete 3x3 block is in the pattern. */
  void add_vertex_block(int index, const Mat3 &block, bool exact,
                        bool projected) {
    const int base = 3 * index;
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 3; ++i) {
        if (exact) {
          exact_.coeffRef(base + i, base + j) += block(i, j);
        }
        if (projected) {
          projected_.coeffRef(base + i, base + j) += block(i, j);
        }
      }
    }
  }

  const Sparse &exact() const { return exact_; }
  const Sparse &projected() const { return projected_; }

private:
  long triangle_slots_ = 0;
  Sparse exact_, projected_;
  std::vector<long> offsets_, slots_;
  std::vector<double> mass_;
  std::vector<double> triangle_exact_, triangle_projected_, hinge_;
};

} // namespace rapide::deformable
