// Random block graphs, with or without a closing edge. Run with asserts on.
#include "rapide/gpu/sparse_plan.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>

using namespace rapide::gpu::detail;

int main() {
  std::mt19937 rng(521);
  std::cout << "type,graphs,graphs_with_panels,groups,panels,fill_graphs\n";
  for (int test = 0; test < 4; ++test) {
    int used = 0, groups = 0, panels = 0, fill = 0;
    for (int k = 0; k < 512; ++k) {
      const int blocks = 7 + int(rng() % 15);
      std::vector<int> offsets{0}, order(blocks);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      for (int i = 0; i < blocks; ++i) {
        int width = test == 3 && rng() % 3 == 0 ? (rng() % 2 ? 3 : 6) : 5;
        offsets.push_back(offsets.back() + width);
      }
      int n = offsets.back();
      std::vector<int> entries;
      auto add = [&](int a, int b) {
        for (int i = offsets[a]; i < offsets[a + 1]; ++i) {
          for (int j = offsets[b]; j < offsets[b + 1]; ++j) {
            entries.push_back(n * std::min(i, j) + std::max(i, j));
          }
        }
      };
      for (int i = 0; i < blocks; ++i) {
        add(i, i);
        if (i) add(order[i], order[test == 0 ? i - 1 : rng() % i]);
      }
      if (test >= 2) add(order[blocks - 1], order[0]);
      std::sort(entries.begin(), entries.end());
      entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
      auto plan = plan_sparse(n, entries);
      plan_branch_panels(n, plan);
      used += !plan.branches.empty();
      fill += plan.pairs.size() > entries.size();
      // Independently check the original symmetric slot and the live
      // support set for every factor and right-hand-side write.
      std::vector<int> slot(n * n, -1);
      for (std::size_t t = 0; t < plan.pairs.size(); ++t) {
        int a = plan.pairs[t] / n, b = plan.pairs[t] % n;
        slot[n * a + b] = slot[n * b + a] = int(t);
      }
      for (std::size_t g = 0; g < plan.branches.size(); g += 4) {
        ++groups;
        std::vector<int> busy(n);
        for (int l = 0; l < 4; ++l) {
          const auto p = plan.branches[g + l];
          int a = p.row, b = p.neighbor;
          if (a == b) continue;
          ++panels;
          for (int i = 0; i < 5; ++i) {
            assert(busy.at(a + i)++ == 0 && busy.at(b + i)++ == 0);
            assert(plan.columns.at(5 * g + 4 * i + l).row == a + i);
            int col = p.first + i * (21 - i) / 2;
            int out = p.neighbor_first + i * p.width - i * (i - 1) / 2;
            for (int j = 0; j < 5; ++j) {
              assert(slot.at(n*(a+i)+b+j) == col + (a > b ? 1 : 5 - i) + j);
              if (i <= j) {
                assert(slot.at(n*(a+i)+a+j) == col + (i == j ? 0 : (a > b ? 5 : 0) + j - i));
                assert(slot.at(n*(b+i)+b+j) == out + (i == j ? 0 : p.prefix + j - i));
              }
            }
          }
        }
      }
    }
    std::cout << test << ",512," << used << ',' << groups << ',' << panels << ',' << fill << '\n';
  }
}
