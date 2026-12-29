"""Run the bundled ANYmal C velocity policy, or replace Walk with your own."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

import rapide_cuda as rp

ASSETS = Path(__file__).resolve().parents[1] / "examples/models/robots"
STANCE = [0., .4, -.8, 0., .4, -.8, 0., -.4, .8, 0., -.4, .8]


def network(device):
    weights = iter(np.fromstring((ASSETS / "anymal_c.policy").read_text(), sep=" ",
                                 dtype=np.float32))
    layers = []
    for i in range(int(next(weights))):
        rows, cols = int(next(weights)), int(next(weights))
        layer = nn.Linear(cols, rows)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(
                np.fromiter(weights, np.float32, rows * cols).reshape(rows, cols)))
            layer.bias.copy_(torch.from_numpy(np.fromiter(weights, np.float32, rows)))
        if i:
            layers.append(nn.ELU())
        layers.append(layer)
    return nn.Sequential(*layers).eval().to(device)


def rotate(q, v):
    xyz = q[..., :3]
    t = 2 * torch.linalg.cross(xyz, v)
    return v + q[..., 3:] * t + torch.linalg.cross(xyz, t)


def inverse_rotate(q, v):
    return rotate(torch.cat((-q[..., :3], q[..., 3:]), dim=-1), v)


class Walk:
    """Policy state belongs to the caller. Each row has its own command and history."""

    def __init__(self, num_envs, device):
        self.net = network(device)
        self.stance = torch.tensor(STANCE, device=device)
        self.order = torch.tensor([0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11], device=device)
        self.inverse = self.order.argsort()
        self.last = torch.zeros(num_envs, 12, device=device)
        self.down = torch.tensor([0., 0., -1.], device=device).expand(num_envs, 3)
        self.commands = torch.zeros(num_envs, 3, device=device)
        self.commands[:, 0] = .4 + .1 * (torch.arange(num_envs, device=device) % 8)

    def __call__(self, obs, base=1):
        q = obs.body_quat[:, base]
        features = torch.cat((
            inverse_rotate(q, obs.body_lin_vel[:, base]),
            inverse_rotate(q, obs.body_ang_vel[:, base]),
            inverse_rotate(q, self.down),
            self.commands,
            (obs.joint_pos - self.stance).index_select(1, self.order),
            obs.joint_vel.index_select(1, self.order),
            self.last,
        ), dim=1)
        self.last = self.net(features)
        return self.stance + .5 * self.last.index_select(1, self.inverse)


def simulation(num_envs, device="cuda", *, solver="aba", precision="fp64", tolerance=1e-8):
    return rp.Simulator(rp.anymal_c(), num_envs, device=device, solver=solver,
                        precision=precision, tolerance=tolerance)


@torch.inference_mode()
def main(solver="aba"):
    sim = simulation(4096, solver=solver)
    controller = Walk(sim.num_envs, sim.device)
    for _ in range(500):
        sim.step(controller(sim.observe()), substeps=20)
    print("Mean distance after 10 s (m)", sim.observe().body_pos[:, 1, 0].mean().item())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("aba", "maximal"), default="aba")
    main(parser.parse_args().solver)
