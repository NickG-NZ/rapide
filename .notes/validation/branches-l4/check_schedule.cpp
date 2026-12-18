// Host verification of the packed schedule, including arbitrary fill patterns.
// c++ -std=c++20 -O2 -I. .notes/validation/branches-l4/check_schedule.cpp -o build/check_schedule
#include "rapide/gpu/sparse_plan.hpp"
#include <cmath>
#include <iostream>
#include <random>

using namespace rapide::gpu::detail;

int main() {
  std::mt19937 generator(190128);
  double worst = 0;
  int cases = 0, fill_cases = 0;
  for (int n = 1; n <= rapide::gpu::max_joint_rows; ++n) {
    for (unsigned density : {0, 2, 5, 15, 60, 100}) {
      // Construct a strictly diagonally dominant symmetric matrix and form
      // its RHS from a known solution, independently of the sparse plan.
      std::vector<double> a(n * n), x(n), b(n);
      std::vector<int> physical;
      for (int i = 0; i < n; ++i) {
        x[i] = (int(generator() % 2001) - 1000) / 1000.;
        a[i * n + i] = 1;
        physical.push_back(i * n + i);
        for (int j = 0; j < i; ++j) {
          if (generator() % 100 >= density) {
            continue;
          }
          const double v = (int(generator() % 201) - 100) / 100.;
          physical.push_back(i + j * n);
          a[i + n * j] = a[j + n * i] = v;
          a[i * n + i] += std::abs(v);
          a[j * n + j] += std::abs(v);
        }
      }
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          b[i] += a[i * n + j] * x[j];
        }
      }

      const auto plan = plan_sparse(n, physical);
      ++cases;
      fill_cases += plan.pairs.size() > physical.size();
      std::vector<double> buffer;
      for (int index : plan.pairs) {
        buffer.push_back(a.at(index));
      }
      buffer.insert(buffer.end(), b.begin(), b.end());
      for (int k = 0; k < int(plan.waves.size()); ++k) {
        const auto wave = plan.waves[k];
        for (int j = 0; j < max_branches; ++j) {
          const auto col = plan.columns.at(k * max_branches + j);
          if (col.end) {
            buffer.at(col.first) = 1 / buffer.at(col.first);
          }
        }
        // Read all sources from a snapshot. Any clobbering of an update
        // source or multiple writes to one target invalidates the schedule.
        const auto prior = buffer;
        std::vector<bool> written(buffer.size());
        for (int i = wave.begin; i < wave.end; ++i) {
          if (written.at(plan.updates.at(i).target)) {
            return 1;
          }
          written.at(plan.updates.at(i).target) = true;
        }
        for (int i = wave.begin; i < wave.end; ++i) {
          const auto u = plan.updates.at(i);
          if (written.at(u.left) || written.at(u.right) || written.at(u.inverse)) {
            return 2;
          }
          buffer.at(u.target) -= prior.at(u.left) * prior.at(u.inverse) * prior.at(u.right);
        }
      }
      auto *rhs = buffer.data() + plan.pairs.size();
      for (int k = int(plan.waves.size()) - 1; k >= 0; --k) {
        const std::vector<double> prior(rhs, rhs + n);
        for (int j = 0; j < max_branches; ++j) {
          const auto col = plan.columns.at(k * max_branches + j);
          if (!col.end) {
            continue;
          }
          double value = prior.at(col.row);
          for (int i = col.first + 1; i < col.end; ++i) {
            value -= buffer.at(i) * prior.at(plan.pairs.at(i) % n);
          }
          rhs[col.row] = value * buffer.at(col.first);
        }
      }
      for (int i = 0; i < n; ++i) {
        const double error = std::abs(rhs[i] - x[i]);
        if (!(error <= 1e-12)) {
          return 3;
        }
        worst = std::max(worst, error);
      }
    }
  }
  std::cout << cases << " systems, " << fill_cases
            << " with fill, maximum absolute solution error " << worst << '\n';
}
