#pragma once
#include <Accelerate/Accelerate.h>
#include <Eigen/SparseCore>
#include <stdexcept>
#include <vector>

namespace rapide::deformable {
// Same lower triangle and positive-definiteness requirement as the direct
// Newton solve. An indefinite system requests the usual projected Hessian.
inline bool cholesky_direction(const Eigen::SparseMatrix<double> &a,
                               const Eigen::VectorXd &rhs, Eigen::VectorXd &d) {
  int n = a.rows();
  SparseAttributes_t att{};
  att.kind = SparseSymmetric;
  att.triangle = SparseLowerTriangle;
  Eigen::SparseMatrix<double> lower = a.triangularView<Eigen::Lower>();
  std::vector<long> cols(lower.outerIndexPtr(), lower.outerIndexPtr() + n + 1);
  SparseMatrix_Double mat{{n, n, cols.data(), lower.innerIndexPtr(), att, 1},
                          lower.valuePtr()};
  d = rhs;
  auto factor = SparseFactor(SparseFactorizationCholesky, mat);
  auto status = factor.status;
  if (status == SparseStatusOK) {
    SparseSolve(factor, DenseVector_Double{n, d.data()});
  }
  SparseCleanup(factor);
  if (status == SparseFactorizationFailed || status == SparseMatrixIsSingular) {
    return false;
  }
  if (status != SparseStatusOK) {
    throw std::runtime_error("Cholesky factorization failed");
  }
  auto residual = (lower.selfadjointView<Eigen::Lower>() * d - rhs).eval();
  if (!d.allFinite() || !residual.allFinite() ||
      residual.norm() > 1.e-8 * (1 + rhs.norm())) {
    throw std::runtime_error("Inaccurate Newton direction");
  }
  return true;
}
} // namespace rapide::deformable
