"""One engine per process. Share policy code, timing boundaries and diagnostics."""
import sys
import time

import numpy as np
import torch

from anymal_walk import ASSETS, STANCE, Walk, inverse_rotate, rotate, simulation
from rapide_cuda import Observation


def asset_data(device):
    rows = (ASSETS / "anymal_c.txt").read_text().splitlines()
    com = torch.tensor([[float(x) for x in line.split()[3:6]] for line in rows], device=device)
    feet = torch.tensor(np.loadtxt(ASSETS / "anymal_c.feet", skiprows=1),
                        device=device, dtype=torch.float32)
    return com, feet


class Newton:
    """Reuse the original Newton scene, graph capture and reset protocol."""

    def __init__(self, engine, n, com):
        import warp as wp
        from walk_compare import setup

        wp.config.quiet = True
        wp.init()
        wp.set_device("cuda:0")
        self.wp = wp
        self.steel = engine.startswith("steel")
        self.scene = setup(engine, n, np.array(STANCE, np.float32), .5488201518630488)
        a, _, control, self.solver, self.graphs, _ = self.scene
        # We always read state A after an even number of physics steps.
        self.targets = wp.to_torch(control.joint_target_q).view(n, -1)[:, -12:]
        self.pos = wp.to_torch(a.body_q).view(n, 13, 7)
        self.vel = wp.to_torch(a.body_qd).view(n, 13, 6)
        self.q = wp.to_torch(a.joint_q).view(n, -1)[:, -12:]
        self.qd = wp.to_torch(a.joint_qd).view(n, -1)[:, -12:]
        self.com = com.expand(n, 13, 3)

    def observe(self):
        orientation = self.pos[..., 3:]
        spin = self.vel[..., 3:]
        linear = self.vel[..., :3] - torch.linalg.cross(spin, rotate(orientation, self.com))
        return Observation(self.q, self.qd, self.pos[..., :3], orientation, linear, spin)

    def set_targets(self, targets):
        self.targets.copy_(targets)
        torch.cuda.current_stream().synchronize()

    def step(self, *, substeps):
        assert substeps % 2 == 0
        for i in range(substeps):
            self.wp.capture_launch(self.graphs[i % 2])
            self.wp.synchronize()

    def check(self):
        if self.steel and self.solver.constraint_overflow.numpy().any():
            raise RuntimeError("Steel overflow")


def sample(state, base, commands, com, feet):
    if not all(t.isfinite().all().item() for t in state):
        raise ValueError("Nonfinite state")
    q = state.body_quat[:, base]
    pos = state.body_pos[:, base]
    speed = inverse_rotate(q, state.body_lin_vel[:, base])[:, 0]
    up = 1 - 2 * (q[:, :2] ** 2).sum(1)
    z = (pos + rotate(q, com[0].expand_as(pos)))[:, 2]
    falls = ((up < .7) | (z < .3)).sum()
    ids = feet[:, 0].long() - 1 + base
    centers = state.body_pos[:, ids] + rotate(
        state.body_quat[:, ids], feet[:, 1:4].expand(pos.shape[0], -1, -1))
    depth = (feet[:, 4] - centers[..., 2]).max().clamp_min(0)
    return (pos[:, 0].mean().item(), (speed - commands[:, 0]).abs().mean().item(),
            up.min().item(), falls.item(), depth.item())


@torch.inference_mode()
def run(engine, n, steps, *, precision="fp64", tolerance=1e-8):
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    print(torch.__version__, torch.cuda.get_device_name(device), "TF32 off", flush=True)
    com, feet = asset_data(device)
    controller = Walk(n, device)
    base = int(engine == "aba")
    sim = (simulation(n, precision=precision, tolerance=tolerance)
           if base else Newton(engine, n, com))
    initial = sim.observe()
    torch.testing.assert_close(initial.joint_pos, controller.stance.expand(n, -1), atol=1e-5, rtol=0)
    torch.testing.assert_close(initial.joint_vel, torch.zeros_like(initial.joint_vel))
    torch.cuda.synchronize()
    print("step,mean_x,mean_abs_speed_error,min_up,fallen,max_depth,physics_s,control_s")
    physics = control = 0.
    for k in range(0, steps, 20):
        start = time.perf_counter()
        targets = controller(sim.observe(), base)
        sim.set_targets(targets)
        control += time.perf_counter() - start
        if k == 0:
            print("height", initial.body_pos[0, base, 2].item(), "first targets",
                  *targets[:8].flatten().tolist(), flush=True)
        start = time.perf_counter()
        try:
            sim.step(substeps=20)
        except RuntimeError as exc:
            raise RuntimeError(f"Failed in steps {k + 1} through {k + 20}") from exc
        physics += time.perf_counter() - start
        if (k + 20) % 100 == 0:
            if not base:
                sim.check()
            obs = sim.observe()
            if k == 80 and not obs.joint_vel.abs().max().item() > 0:
                raise RuntimeError("Stale joint velocities")
            metrics = sample(obs, base, controller.commands, com, feet)
            print("sample", k + 20, *metrics, physics, control, sep=",", flush=True)


if __name__ == "__main__":
    engine, n, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if engine in ("aba32", "aba64"):
        run("aba", n, steps, precision="fp" + engine[-2:], tolerance=1e-4)
    else:
        run(engine, n, steps)
