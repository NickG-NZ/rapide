#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace rapide::examples {
// Keep the original benchmark entry points intact. The paired runner requests
// one batch size and one preset per process, including library defaults.
struct BenchmarkSweep {
  int worlds;
  bool defaults;
  bool relaxed;

  BenchmarkSweep(const std::string &size, std::string_view preset)
      : defaults(preset == "default"), relaxed(preset == "relaxed") {
    std::size_t end = 0;
    worlds = std::stoi(size, &end);
    if (end != size.size() || worlds < 8 || worlds % 8 || worlds > 65536 ||
        !(defaults || relaxed || preset == "tuned")) {
      throw std::invalid_argument("Expected a multiple of 8 up to 65536 and "
                                  "default, tuned or relaxed");
    }
  }
};
} // namespace rapide::examples
