"""Convert the ANYmal C walking policy in Newton Assets to a text fixture.

Run with: uv run --no-project --with onnx python tools/export_policy.py
"""

from pathlib import Path
import urllib.request

import onnx
from onnx import numpy_helper

REVISION = "aec0b5b63528862ffb39235b5c6784d0d2f66ef4"
SOURCE = "anybotics_anymal_c/rl_policies/anymal_walking_policy_physx.onnx"
URL = f"https://raw.githubusercontent.com/newton-physics/newton-assets/{REVISION}/{SOURCE}"
OUTPUT = Path(__file__).resolve().parents[1] / "examples/models/robots/anymal_c.policy"


def main():
    with urllib.request.urlopen(URL) as response:
        model = onnx.load_from_string(response.read())
    # The actor is a chain of affine layers separated by ELU with alpha 1.
    kinds = [node.op_type for node in model.graph.node]
    if kinds != ["Gemm", "Elu"] * (len(kinds) // 2) + ["Gemm"]:
        raise ValueError(f"Unexpected network: {kinds}")
    tensors = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    lines = [str(len(kinds) // 2 + 1)]
    for node in model.graph.node:
        if node.op_type == "Elu":
            if any(a.name == "alpha" and a.f != 1 for a in node.attribute):
                raise ValueError("Expected ELU with alpha 1")
            continue
        weight, bias = tensors[node.input[1]], tensors[node.input[2]]
        lines.append(f"{weight.shape[0]} {weight.shape[1]}")
        lines += [" ".join(f"{x:.9g}" for x in row) for row in weight]
        lines.append(" ".join(f"{x:.9g}" for x in bias))
    OUTPUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
