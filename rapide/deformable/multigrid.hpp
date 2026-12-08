#pragma once

#include "rapide/deformable/patches.hpp"
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace rapide::deformable {

struct MultigridOptions {
  /** Hop radius of fine-level aggregates (coarser levels use 1). */
  int aggregate_radius = 1;
  /** Stop coarsening at this many unknowns; the coarsest level is solved
   *  directly with a dense factorization. */
  int coarse_size = 300;
  /** Pre- and post-smoothing steps per level. */
  int smoothing_steps = 1;
  /** Damping of the block-Jacobi smoother. */
  double jacobi_weight = .6;
  /** Fine-level smoother: overlapping patches (multiplicative Schwarz over
   *  patch colors, forward before and backward after the coarse
   *  correction) instead of block Jacobi. */
  bool patch_smoother = false;
  /** Keep the aggregates and prolongators across Newton iterations and
   *  timesteps, refreshing only the Galerkin operators, smoother factors and
   *  coarse factorization for each new matrix (Multigrid::update). The
   *  simulator rebuilds them when the free vertices change or a CG solve
   *  needs more than `rebuild_cg_iterations`. */
  bool reuse_prolongators = true;
  int rebuild_cg_iterations = 20;
};

/** C = A B for compressed-column matrices whose sparsity patterns stay
 *  fixed: the symbolic product runs once (and again only if A's pattern
 *  changes); each numeric product rewrites C's preallocated values column
 *  by column with a dense accumulator, the reuse pattern of GPU SpGEMM
 *  libraries. */
class CachedProduct {
public:
  using Sparse = Eigen::SparseMatrix<double>;

  /** Whether the last compute redid the symbolic product. */
  bool pattern_changed() const { return pattern_changed_; }

  const Sparse &compute(const Sparse &a, const Sparse &b) {
    if (!a.isCompressed() || !b.isCompressed()) {
      throw std::invalid_argument("CachedProduct needs compressed matrices");
    }
    pattern_changed_ = !matches(a, b);
    if (pattern_changed_) {
      // Symbolic product on all-ones copies, so no cancellation can drop
      // a structural entry.
      Sparse ones_a = a, ones_b = b;
      std::fill_n(ones_a.valuePtr(), ones_a.nonZeros(), 1.);
      std::fill_n(ones_b.valuePtr(), ones_b.nonZeros(), 1.);
      c_ = ones_a * ones_b;
      c_.makeCompressed();
      a_outer_.assign(a.outerIndexPtr(), a.outerIndexPtr() + a.outerSize() + 1);
      a_inner_.assign(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros());
      b_outer_.assign(b.outerIndexPtr(), b.outerIndexPtr() + b.outerSize() + 1);
      b_inner_.assign(b.innerIndexPtr(), b.innerIndexPtr() + b.nonZeros());
      accumulator_.assign(a.rows(), 0.);
    }
    const int *ao = a.outerIndexPtr(), *ai = a.innerIndexPtr();
    const double *av = a.valuePtr();
    const int *bo = b.outerIndexPtr(), *bi = b.innerIndexPtr();
    const double *bv = b.valuePtr();
    const int *co = c_.outerIndexPtr(), *ci = c_.innerIndexPtr();
    double *cv = c_.valuePtr();
    double *acc = accumulator_.data();
    for (int j = 0; j < c_.cols(); ++j) {
      for (int q = bo[j]; q < bo[j + 1]; ++q) {
        const int k = bi[q];
        const double scale = bv[q];
        for (int p = ao[k]; p < ao[k + 1]; ++p) {
          acc[ai[p]] += av[p] * scale;
        }
      }
      for (int q = co[j]; q < co[j + 1]; ++q) {
        cv[q] = acc[ci[q]];
        acc[ci[q]] = 0;
      }
    }
    return c_;
  }

private:
  static bool same(const std::vector<int> &v, const int *p, long n) {
    return static_cast<long>(v.size()) == n && std::equal(v.begin(), v.end(), p);
  }
  bool matches(const Sparse &a, const Sparse &b) const {
    return a.isCompressed() && b.isCompressed() && c_.rows() == a.rows() &&
           c_.cols() == b.cols() &&
           same(a_outer_, a.outerIndexPtr(), a.outerSize() + 1) &&
           same(a_inner_, a.innerIndexPtr(), a.nonZeros()) &&
           same(b_outer_, b.outerIndexPtr(), b.outerSize() + 1) &&
           same(b_inner_, b.innerIndexPtr(), b.nonZeros());
  }

  Sparse c_;
  bool pattern_changed_ = false;
  std::vector<int> a_outer_, a_inner_, b_outer_, b_inner_;
  std::vector<double> accumulator_;
};

/** Smoothed-aggregation algebraic multigrid (Vanek et al. 1996; for cloth,
 *  Tamstorf et al. 2015) for a symmetric positive definite matrix over the
 *  3D positions of mesh vertices. Coarse unknowns per aggregate span the
 *  rigid-body modes (3 translations, 3 rotations) of its vertices. One
 *  V-cycle is a symmetric positive definite operator, usable as a CG
 *  preconditioner. */
class Multigrid {
public:
  using Sparse = Eigen::SparseMatrix<double>;

  /** Full setup: aggregates, smoothed prolongators, then the numeric
   *  refresh of `update`. `a`: 3k x 3k SPD matrix; `positions`: the k
   *  vertices (3 x k); `graph`: vertex neighbors (local indices); `patches`:
   *  fine-level patch vertex lists (local indices) and their colors,
   *  required with the patch smoother. */
  void build(const Sparse &a, const Eigen::Matrix3Xd &positions,
             const std::vector<std::vector<int>> &graph,
             const MultigridOptions &options,
             const std::vector<std::vector<int>> *patches = nullptr,
             const std::vector<std::vector<int>> *patch_colors = nullptr) {
    options_ = options;
    levels_.clear();
    const int k = static_cast<int>(positions.cols());
    if (a.rows() != 3 * k || a.cols() != 3 * k) {
      throw std::invalid_argument("Multigrid matrix size mismatch");
    }
    // Fine-level near-nullspace: rigid-body modes about the centroid.
    const Vec3 center = positions.rowwise().mean();
    Eigen::MatrixXd modes = Eigen::MatrixXd::Zero(3 * k, 6);
    for (int i = 0; i < k; ++i) {
      const Vec3 p = positions.col(i) - center;
      modes.block<3, 3>(3 * i, 0).setIdentity();
      modes.block<3, 3>(3 * i, 3) << 0, p.z(), -p.y(), //
          -p.z(), 0, p.x(),                            //
          p.y(), -p.x(), 0;
    }
    std::vector<int> offsets(k + 1);
    for (int i = 0; i <= k; ++i) {
      offsets[i] = 3 * i;
    }
    Sparse current = a;
    std::vector<std::vector<int>> nodes_graph = graph;
    for (int depth = 0;; ++depth) {
      Level level;
      level.a = current;
      level.offsets = offsets;
      level.inverse = block_inverses(current, offsets);
      if (depth == 0 && options.patch_smoother) {
        if (!patches || !patch_colors) {
          throw std::invalid_argument("Patch smoother needs patches");
        }
        level.patch_colors = *patch_colors;
        for (const auto &vertices : *patches) {
          std::vector<int> dofs;
          for (int v : vertices) {
            for (int k = 0; k < 3; ++k) {
              dofs.push_back(3 * v + k);
            }
          }
          std::sort(dofs.begin(), dofs.end());
          level.patch_dofs.push_back(std::move(dofs));
        }
      }
      const int nodes = static_cast<int>(offsets.size()) - 1;
      if (current.rows() <= options.coarse_size || depth >= 12) {
        levels_.push_back(std::move(level));
        break;
      }
      int count = 0;
      const auto owner = aggregate_vertices(
          nodes_graph, depth == 0 ? options.aggregate_radius : 1, count);
      if (count >= nodes) {
        levels_.push_back(std::move(level));
        break;
      }
      // Tentative prolongator: orthonormal basis of the modes restricted to
      // each aggregate; the coarse modes are the QR factors R.
      std::vector<std::vector<int>> members(count);
      for (int v = 0; v < nodes; ++v) {
        members[owner[v]].push_back(v);
      }
      std::vector<int> coarse_offsets(count + 1, 0);
      std::vector<Eigen::Triplet<double>> triplets;
      std::vector<Eigen::MatrixXd> coarse_blocks(count);
      for (int g = 0; g < count; ++g) {
        std::vector<int> rows;
        for (int v : members[g]) {
          for (int r = offsets[v]; r < offsets[v + 1]; ++r) {
            rows.push_back(r);
          }
        }
        const int r = static_cast<int>(rows.size());
        Eigen::MatrixXd local(r, modes.cols());
        for (int i = 0; i < r; ++i) {
          local.row(i) = modes.row(rows[i]);
        }
        const int c = std::min<int>(r, static_cast<int>(modes.cols()));
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(local);
        const Eigen::MatrixXd q =
            qr.householderQ() * Eigen::MatrixXd::Identity(r, c);
        coarse_blocks[g] = q.transpose() * local;
        coarse_offsets[g + 1] = coarse_offsets[g] + c;
        for (int i = 0; i < r; ++i) {
          for (int j = 0; j < c; ++j) {
            triplets.emplace_back(rows[i], coarse_offsets[g] + j, q(i, j));
          }
        }
      }
      Sparse tentative(current.rows(), coarse_offsets[count]);
      tentative.setFromTriplets(triplets.begin(), triplets.end());
      // Smooth the prolongator: P = (I - w D^-1 A) P_tent,
      // w = 4 / (3 rho(D^-1 A)).
      const Sparse dinv = block_diagonal(level.inverse, offsets);
      const double rho = spectral_radius(current, dinv);
      const Sparse ap = current * tentative;
      Sparse p = tentative - (4. / (3. * rho)) * (dinv * ap);
      p.prune(1e-14, 1);
      level.p = p;
      level.pt = Sparse(p.transpose());
      const Sparse coarse = galerkin(level, current);
      // Coarse graph: aggregates adjacent through any fine edge.
      std::vector<std::vector<int>> coarse_graph(count);
      for (int v = 0; v < nodes; ++v) {
        for (int u : nodes_graph[v]) {
          if (owner[u] != owner[v]) {
            coarse_graph[owner[v]].push_back(owner[u]);
          }
        }
      }
      for (auto &list : coarse_graph) {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
      }
      Eigen::MatrixXd coarse_modes(coarse_offsets[count], modes.cols());
      for (int g = 0; g < count; ++g) {
        coarse_modes.middleRows(coarse_offsets[g], coarse_blocks[g].rows()) =
            coarse_blocks[g];
      }
      levels_.push_back(std::move(level));
      current = coarse;
      offsets = coarse_offsets;
      nodes_graph = std::move(coarse_graph);
      modes = std::move(coarse_modes);
    }
    update(a);
  }

  /** Numeric refresh for a new matrix with the prolongators kept: Galerkin
   *  coarse operators, smoother blocks and patch factors, and the coarsest
   *  factorization. The V-cycle stays symmetric positive definite for any
   *  SPD `a`; it only loses efficiency as `a` drifts from the matrix the
   *  prolongators were smoothed with. */
  void update(const Sparse &a) {
    if (levels_.empty() || a.rows() != levels_.front().a.rows()) {
      throw std::invalid_argument("Multigrid update before a matching build");
    }
    levels_.front().a = a;
    levels_.front().a.makeCompressed();
    for (size_t l = 0; l < levels_.size(); ++l) {
      Level &level = levels_[l];
      level.inverse = block_inverses(level.a, level.offsets);
      level.patch_factors.clear();
      for (const auto &dofs : level.patch_dofs) {
        level.patch_factors.emplace_back(submatrix(level.a, dofs));
      }
      if (l + 1 < levels_.size()) {
        // Coarse operator P^T (A P) through cached products, symmetrized
        // against rounding.
        const Sparse &ap = level.ap.compute(level.a, level.p);
        Sparse &coarse = levels_[l + 1].a;
        coarse = level.ptap.compute(level.pt, ap);
        if (level.ptap.pattern_changed() || level.ap.pattern_changed()) {
          level.transpose = transpose_map(coarse);
        }
        const Eigen::VectorXd values =
            Eigen::Map<const Eigen::VectorXd>(coarse.valuePtr(),
                                              coarse.nonZeros());
        for (long k = 0; k < coarse.nonZeros(); ++k) {
          coarse.valuePtr()[k] = .5 * (values(k) + values(level.transpose[k]));
        }
      }
    }
    coarse_.compute(Eigen::MatrixXd(levels_.back().a));
  }

  bool built() const { return !levels_.empty(); }

  /** One V-cycle for A z = r from z = 0. */
  Eigen::VectorXd apply(const Eigen::VectorXd &r) const { return cycle(0, r); }

  int level_count() const { return static_cast<int>(levels_.size()); }
  long unknowns(int level) const { return levels_[level].a.rows(); }

private:
  struct Level {
    Sparse a, p, pt;
    std::vector<int> offsets;
    std::vector<Eigen::MatrixXd> inverse;
    std::vector<std::vector<int>> patch_dofs;
    std::vector<Eigen::LLT<Eigen::MatrixXd>> patch_factors;
    std::vector<std::vector<int>> patch_colors;
    CachedProduct ap, ptap;
    /** Index of each coarse nonzero's transposed entry. */
    std::vector<long> transpose;
  };

  /** For a structurally symmetric compressed matrix, the value index of
   *  each entry's transpose. */
  static std::vector<long> transpose_map(const Sparse &a) {
    std::vector<long> map(a.nonZeros());
    for (int j = 0; j < a.outerSize(); ++j) {
      for (int k = a.outerIndexPtr()[j]; k < a.outerIndexPtr()[j + 1]; ++k) {
        const int i = a.innerIndexPtr()[k];
        const int *begin = a.innerIndexPtr() + a.outerIndexPtr()[i];
        const int *end = a.innerIndexPtr() + a.outerIndexPtr()[i + 1];
        const int *found = std::lower_bound(begin, end, j);
        if (found == end || *found != j) {
          throw std::logic_error("Coarse matrix is not structurally symmetric");
        }
        map[k] = found - a.innerIndexPtr();
      }
    }
    return map;
  }

  static std::vector<Eigen::MatrixXd>
  block_inverses(const Sparse &a, const std::vector<int> &offsets) {
    const int nodes = static_cast<int>(offsets.size()) - 1;
    std::vector<Eigen::MatrixXd> inverse(nodes);
    for (int v = 0; v < nodes; ++v) {
      const int s = offsets[v], n = offsets[v + 1] - s;
      const Eigen::MatrixXd block = a.block(s, s, n, n).toDense();
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(block);
      Eigen::VectorXd values = eigen.eigenvalues().cwiseAbs();
      const double floor = 1e-12 * std::max(1e-300, values.maxCoeff());
      values = values.cwiseMax(floor);
      inverse[v] = eigen.eigenvectors() * values.cwiseInverse().asDiagonal() *
                   eigen.eigenvectors().transpose();
    }
    return inverse;
  }

  static Sparse block_diagonal(const std::vector<Eigen::MatrixXd> &blocks,
                               const std::vector<int> &offsets) {
    std::vector<Eigen::Triplet<double>> t;
    for (size_t v = 0; v < blocks.size(); ++v) {
      for (int i = 0; i < blocks[v].rows(); ++i) {
        for (int j = 0; j < blocks[v].cols(); ++j) {
          t.emplace_back(offsets[v] + i, offsets[v] + j, blocks[v](i, j));
        }
      }
    }
    Sparse d(offsets.back(), offsets.back());
    d.setFromTriplets(t.begin(), t.end());
    return d;
  }

  /** Power-iteration estimate of the spectral radius of D^-1 A, padded
   *  slightly since it converges from below. */
  static double spectral_radius(const Sparse &a, const Sparse &dinv) {
    Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(a.rows(), 1, 2);
    double rho = 1;
    for (int k = 0; k < 20; ++k) {
      const Eigen::VectorXd y = dinv * (a * x);
      rho = y.norm() / x.norm();
      x = y / y.norm();
    }
    return 1.05 * rho;
  }

  static Sparse galerkin(const Level &level, const Sparse &a) {
    Sparse coarse = level.pt * (a * level.p);
    return .5 * (coarse + Sparse(coarse.transpose()));
  }

  /** Dense principal submatrix of `a` on sorted indices `dofs`. */
  static Eigen::MatrixXd submatrix(const Sparse &a,
                                   const std::vector<int> &dofs) {
    const int n = static_cast<int>(dofs.size());
    Eigen::MatrixXd local = Eigen::MatrixXd::Zero(n, n);
    for (int j = 0; j < n; ++j) {
      auto row = dofs.begin();
      for (Sparse::InnerIterator it(a, dofs[j]); it; ++it) {
        row = std::lower_bound(row, dofs.end(), static_cast<int>(it.row()));
        if (row == dofs.end()) {
          break;
        }
        if (*row == it.row()) {
          local(row - dofs.begin(), j) = it.value();
        }
      }
    }
    return local;
  }

  void smooth(const Level &level, const Eigen::VectorXd &b,
              Eigen::VectorXd &x, bool forward) const {
    for (int step = 0; step < options_.smoothing_steps; ++step) {
      if (!level.patch_dofs.empty()) {
        const int colors = static_cast<int>(level.patch_colors.size());
        for (int c = 0; c < colors; ++c) {
          const auto &color = level.patch_colors[forward ? c : colors - 1 - c];
          const Eigen::VectorXd r = b - level.a * x;
          for (int p : color) {
            const auto &dofs = level.patch_dofs[p];
            Eigen::VectorXd local(dofs.size());
            for (size_t i = 0; i < dofs.size(); ++i) {
              local(i) = r(dofs[i]);
            }
            local = level.patch_factors[p].solve(local);
            for (size_t i = 0; i < dofs.size(); ++i) {
              x(dofs[i]) += local(i);
            }
          }
        }
      } else {
        const Eigen::VectorXd r = b - level.a * x;
        for (size_t v = 0; v + 1 < level.offsets.size(); ++v) {
          const int s = level.offsets[v], n = level.offsets[v + 1] - s;
          x.segment(s, n) +=
              options_.jacobi_weight * (level.inverse[v] * r.segment(s, n));
        }
      }
    }
  }

  Eigen::VectorXd cycle(int l, const Eigen::VectorXd &b) const {
    const Level &level = levels_[l];
    if (l + 1 == static_cast<int>(levels_.size())) {
      return coarse_.solve(b);
    }
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
    smooth(level, b, x, true);
    const Eigen::VectorXd r = b - level.a * x;
    x += level.p * cycle(l + 1, level.pt * r);
    smooth(level, b, x, false);
    return x;
  }

  MultigridOptions options_;
  std::vector<Level> levels_;
  Eigen::LDLT<Eigen::MatrixXd> coarse_;
};

} // namespace rapide::deformable
