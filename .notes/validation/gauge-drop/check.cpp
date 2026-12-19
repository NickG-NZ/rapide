// Inspect saved mid-surfaces for cloth crossings and edge samples inside the
// board.
#include "rapide/deformable/contact.hpp"
#include "scene.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
using namespace rapide;
using namespace rapide::deformable;

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    return 1;
  }
  int n = std::stoi(argv[1]);
  if (n < 20 || n % 10) {
    return 1;
  }
  auto mesh = oxford::grid(n);
  Shell sheet(mesh, oxford::material);
  std::ofstream energies;
  if (argc == 4) {
    energies.open(argv[3]);
    if (!energies) {
      return 1;
    }
    energies << "frame,membrane_J,bending_J\n" << std::setprecision(10);
  }
  SelfContact topo(mesh.triangles);
  std::ifstream f(argv[2], std::ios::binary);
  if (!f) {
    return 1;
  }
  Vec3 a;
  auto &p = mesh.vertices;
  int frame = 0;
  int hits = 0;
  double rim = 0, outer = 0;
  while (f.peek() != std::char_traits<char>::eof()) {
    if (!f.read(reinterpret_cast<char *>(a.data()), 3 * sizeof(double)) ||
        !f.read(reinterpret_cast<char *>(p.data()),
                p.size() * sizeof(double)) ||
        !a.allFinite() || !p.allFinite()) {
      return 1;
    }
    if (energies.is_open()) {
      energies << frame << ',' << sheet.membrane_energy(p) << ','
               << sheet.bending_energy(p) << '\n';
    }
    bool hit = false;
    HashGrid grid(.8 / n);
    for (int i = 0; i < mesh.triangles.size(); i++) {
      auto [a, b, c] = mesh.triangles[i];
      grid.insert(p.col(a).cwiseMin(p.col(b)).cwiseMin(p.col(c)),
                  p.col(a).cwiseMax(p.col(b)).cwiseMax(p.col(c)), i);
    }
    auto check = [&](Vec3 a) {
      if (a.z() >= .185 || a.z() < .175) {
        return;
      }
      double lim = a.head<2>().cwiseAbs().maxCoeff(), r = a.head<2>().norm();
      double pen = std::min({.185 - a.z(), a.z() - .175, .3 - lim, r - .072});
      if (r < .15) {
        rim = std::max(rim, pen);
      } else {
        outer = std::max(outer, pen);
      }
    };
    for (auto [i, j] : topo.edges()) {
      grid.query(
          p.col(i).cwiseMin(p.col(j)), p.col(i).cwiseMax(p.col(j)), [&](int t) {
            if (hit) {
              return;
            }
            auto [a, b, c] = mesh.triangles[t];
            if (a == i || b == i || c == i || a == j || b == j || c == j) {
              return;
            }
            hit = segment_intersects_triangle(p.col(i), p.col(j), p.col(a),
                                              p.col(b), p.col(c));
          });
      if (std::min(p(2, i), p(2, j)) < .185 &&
          std::max(p(2, i), p(2, j)) > .175) {
        for (int k = 0; k <= 64; ++k) {
          check(p.col(i) + (p.col(j) - p.col(i)) * (k / 64.));
        }
      }
    }
    if (hit) {
      ++hits;
    }
    ++frame;
  }
  std::cout
      << frame << " frames, " << hits
      << " with cloth crossings. Max sampled board penetration in mm, inner "
      << rim * 1000 << ", outer " << outer * 1000 << "\n";
  return hits || !frame || f.bad() || (energies.is_open() && !energies) ? 1 : 0;
}
