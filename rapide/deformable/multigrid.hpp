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

  /** `a`: 3k x 3k SPD matrix; `positions`: the k vertices (3 x k);
   *  `graph`: vertex neighbors (local indices); `patches`: fine-level patch
   *  vertex lists (local indices) and their colors, required with the patch
   *  smoother. */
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
        setup_patches(level, *patches, *patch_colors);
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
      Sparse coarse = level.pt * (current * p);
      coarse = .5 * (coarse + Sparse(coarse.transpose()));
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
    coarse_.compute(Eigen::MatrixXd(levels_.back().a));
  }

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
  };

  static std::vector<Eigen::MatrixXd>
  block_inverses(const Sparse &a, const std::vector<int> &offsets) {
    const int nodes = static_cast<int>(offsets.size()) - 1;
    std::vector<Eigen::MatrixXd> inverse(nodes);
    for (int v = 0; v < nodes; ++v) {
      const int s = offsets[v], n = offsets[v + 1] - s;
      Eigen::MatrixXd block(n, n);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          block(i, j) = a.coeff(s + i, s + j);
        }
      }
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

  static void setup_patches(Level &level,
                            const std::vector<std::vector<int>> &patches,
                            const std::vector<std::vector<int>> &colors) {
    level.patch_colors = colors;
    for (const auto &vertices : patches) {
      std::vector<int> dofs;
      for (int v : vertices) {
        for (int k = 0; k < 3; ++k) {
          dofs.push_back(3 * v + k);
        }
      }
      const int n = static_cast<int>(dofs.size());
      Eigen::MatrixXd local(n, n);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          local(i, j) = level.a.coeff(dofs[i], dofs[j]);
        }
      }
      level.patch_factors.emplace_back(local);
      level.patch_dofs.push_back(std::move(dofs));
    }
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
