"""Convert published walking policies to the text fixtures read by
examples/models/policy.hpp.

ANYmal C, from Newton Assets (ONNX multilayer perceptron):
    uv run --no-project --with onnx python tools/assets/export_policy.py anymal_c
Unitree H1, from unitree_rl_gym (TorchScript LSTM with a perceptron head):
    uv run --no-project --with torch==2.6.0 --with numpy python tools/assets/export_policy.py h1
"""

import io
from pathlib import Path
import sys
import urllib.request

ROBOTS = Path(__file__).resolve().parents[2] / "examples/models/robots"
ANYMAL = ("https://raw.githubusercontent.com/newton-physics/newton-assets/"
          "aec0b5b63528862ffb39235b5c6784d0d2f66ef4/"
          "anybotics_anymal_c/rl_policies/anymal_walking_policy_physx.onnx")
H1 = ("https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/"
      "276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/h1/motion.pt")


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def layer(weight, bias):
    lines = [f"{weight.shape[0]} {weight.shape[1]}"]
    lines += [" ".join(f"{x:.9g}" for x in row) for row in weight]
    lines.append(" ".join(f"{x:.9g}" for x in bias))
    return lines


def anymal_c():
    import onnx
    from onnx import numpy_helper

    model = onnx.load_from_string(fetch(ANYMAL))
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
        lines += layer(tensors[node.input[1]], tensors[node.input[2]])
    return lines


def h1():
    import torch

    module = torch.jit.load(io.BytesIO(fetch(H1)), map_location="cpu")
    state = {k: v.numpy() for k, v in module.state_dict().items()}
    # One LSTM layer, then affine layers separated by ELU. The exported module
    # carries its hidden and cell state as zero buffers.
    weights = sorted(k for k in state if k.startswith("actor.") and k.endswith(".weight"))
    expected = {"memory.weight_ih_l0", "memory.weight_hh_l0", "memory.bias_ih_l0",
                "memory.bias_hh_l0", "hidden_state", "cell_state"}
    expected |= set(weights) | {k.replace("weight", "bias") for k in weights}
    if set(state) != expected or state["hidden_state"].any() or state["cell_state"].any():
        raise ValueError(f"Unexpected network: {sorted(state)}")
    inputs = state["memory.weight_ih_l0"]
    recurrent = state["memory.weight_hh_l0"]
    # Gate rows are ordered input, forget, cell, output. The two biases add.
    lines = [f"lstm {inputs.shape[1]} {recurrent.shape[1]}"]
    lines += [" ".join(f"{x:.9g}" for x in row) for row in inputs]
    lines += [" ".join(f"{x:.9g}" for x in row) for row in recurrent]
    lines.append(" ".join(
        f"{x:.9g}" for x in state["memory.bias_ih_l0"] + state["memory.bias_hh_l0"]))
    lines.append(str(len(weights)))
    for name in weights:
        lines += layer(state[name], state[name.replace("weight", "bias")])
    return lines


def main():
    for name in sys.argv[1:] or ["anymal_c"]:
        lines = {"anymal_c": anymal_c, "h1": h1}[name]()
        (ROBOTS / f"{name}.policy").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
