"""Compile two instrumented GAUGE replays in build/ without changing Rapide."""

import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUILD = Path("build/gauge-time").resolve()
SRC = Path("tools/gauge/replay.cpp").resolve()


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected exactly one match for {before}")
    return source.replace(before, after)


def compile_replay(directional, out=None, source=SRC):
    if out is None:
        out = BUILD / ("directional" if directional else "baseline")
    out.mkdir(exist_ok=True, parents=True)
    replay = replace(
        source.read_text(),
        "#include <array>",
        """#include <array>
#include <chrono>""",
    )
    replay = replace(
        replay,
        "  sim.solve_static();",
        """  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto equilibrium = sim.solve_static();
  const double init = std::chrono::duration<double>(Clock::now() - start).count();
  double elapsed = 0;
  int iterations = 0, projected = 0, steps = 0;""",
    )
    replay = replace(
        replay,
        "        sim.step(1 / (fps * substeps));",
        """        const auto begin = Clock::now();
        const auto r = sim.step(1 / (fps * substeps));
        elapsed += std::chrono::duration<double>(Clock::now() - begin).count();
        iterations += r.iterations;
        projected += r.projected_iterations;
        ++steps;""",
    )
    replay = replace(
        replay,
        "\n}\n\n} // namespace",
        """
  std::cerr << std::setprecision(16) << steps << ' ' << elapsed << ' ' << iterations
            << ' ' << projected << ' ' << init << ' ' << equilibrium.iterations << '\\n';
}

} // namespace""",
    )
    if directional:
        headers = Path("rapide/deformable")
        (out / headers).mkdir(exist_ok=True, parents=True)
        elements = headers / "elements.hpp"
        law = replace(
            elements.read_text(),
            "double mu = 0, lambda = 0;",
            "double c11 = 0, c12 = 0, c22 = 0, shear = 0;",
        )
        law = replace(
            law,
            "return mu * e.squaredNorm() + .5 * lambda * e.trace() * e.trace();",
            """return .5 * (c11 * e(0,0) * e(0,0) + c22 * e(1,1) * e(1,1))
         + c12 * e(0,0) * e(1,1) + 2 * shear * e(0,1) * e(0,1);""",
        )
        law = replace(
            law,
            "return 2 * mu * e + lambda * e.trace() * Eigen::Matrix2d::Identity();",
            """Eigen::Matrix2d s;
    s(0,0) = c11 * e(0,0) + c12 * e(1,1);
    s(1,1) = c12 * e(0,0) + c22 * e(1,1);
    s(0,1) = s(1,0) = 2 * shear * e(0,1);
    return s;""",
        )
        # The entire GAUGE rest grid is planar and lies in XY.
        law = replace(
            law,
            """  const Vec3 t1 = e1.normalized();
  const Vec3 t2 = normal.normalized().cross(t1);
  Eigen::Matrix2d dm;
  dm << e1.dot(t1), e2.dot(t1), 0, e2.dot(t2);""",
            """  Eigen::Matrix2d dm;
  dm << e1.x(), e2.x(), e1.y(), e2.y();""",
        )
        (out / elements).write_text(law)
        shell = headers / "shell.hpp"
        code = replace(
            shell.read_text(),
            "double membrane_damping_time = 0;",
            "double membrane_damping_time = 0, c22 = 0, shear = 0;",
        )
        code = replace(
            code,
            "membrane_ = {material.stretch_mu, material.stretch_lambda};",
            """membrane_ = {2 * material.stretch_mu + material.stretch_lambda,
                 material.stretch_lambda, material.c22, material.shear};""",
        )
        (out / shell).write_text(code)
        replay = replace(
            replay,
            "    replay(sides,",
            """    if (!(std::cin >> material.c22 >> material.shear))
      throw std::runtime_error("Missing stiffness");
    replay(sides,""",
        )
    path = out / "replay.cpp"
    path.write_text(replay)
    commands = json.loads(Path("build/Release/compile_commands.json").read_text())
    entry = next(cmd for cmd in commands if Path(cmd["file"]) == SRC)
    cmd = shlex.split(entry["command"])
    subprocess.run(
        [
            cmd[0],
            "-I" + str(out),
            *cmd[1 : cmd.index("-o")],
            path,
            "-o",
            out / "replay",
        ],
        cwd=entry["directory"],
        check=True,
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(compile_replay, [False, True]))
