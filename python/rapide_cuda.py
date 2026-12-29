"""Batched Rapide ABA simulation with PyTorch CUDA observations and targets."""
from pathlib import Path
from typing import NamedTuple

import torch
import _rapide_cuda
from _rapide_cuda import (
    _Batch, Drive, JointType, Model, ModelBuilder, Pose, Sphere,
)

__all__ = ["Batch", "Drive", "JointType", "Model", "ModelBuilder", "Observation",
           "Pose", "Sphere", "anymal_c"]


def anymal_c():
    """Return the standing ANYmal C model and its four foot spheres."""
    assets = Path(_rapide_cuda.__file__).resolve().parent / "rapide_assets"
    return _rapide_cuda._anymal_c(assets)


class Observation(NamedTuple):
    """FP32 snapshots in model order. Body velocities are at the body origin.

    Body vectors are world expressed. Quaternions are xyzw. Body 0 is world.
    Joint coordinates/speeds are radians or metres and their derivatives.
    """

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    body_pos: torch.Tensor
    body_quat: torch.Tensor
    body_lin_vel: torch.Tensor
    body_ang_vel: torch.Tensor


class Batch:
    """A batch of identical trees. Each environment can receive its own targets.

    Drives are implicit position PD on revolute joints. Optional ground spheres
    collide against z=0. The default timestep is one millisecond.
    """

    def __init__(self, model: Model, num_envs: int, drives=(), *, device="cuda",
                 dt=0.001, spheres=(), friction=0.75, margin=0.005,
                 precision="fp64", tolerance=1e-8):
        if precision not in ("fp32", "fp64"):
            raise ValueError("precision must be 'fp32' or 'fp64'")
        if not isinstance(num_envs, int) or not 0 < num_envs <= (2**31 - 1) // 32:
            raise ValueError("Expected a positive batch size within CUDA index limits")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Rapide requires a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        drives = tuple(drives)
        self.device = device
        self.num_envs = num_envs
        self.model = model
        self.drive_joints = tuple(d.joint for d in drives)
        with torch.cuda.device(device):
            self._sim = _Batch(model, num_envs, device.index, dt, drives, tuple(spheres),
                               margin, friction, precision == "fp32", tolerance)

    def reset(self):
        """Restore initial states and drive targets in all worlds."""
        with torch.cuda.device(self.device):
            self._sim.reset()

    def observe(self) -> Observation:
        """Return an independent snapshot. Later steps never overwrite it."""
        bodies = torch.empty((self.num_envs, self.model.body_count, 13),
                             device=self.device, dtype=torch.float32)
        joints = torch.empty((self.num_envs, self.model.joint_count, 2),
                             device=self.device, dtype=torch.float32)
        self._sim.observe(bodies, joints, torch.cuda.current_stream(self.device).cuda_stream)
        return Observation(joints[..., 0], joints[..., 1], bodies[..., :3],
                           bodies[..., 3:7], bodies[..., 7:10], bodies[..., 10:])

    def set_targets(self, targets: torch.Tensor):
        """Apply [num_envs, num_drives] joint angles (radians), in drive order."""
        shape = (self.num_envs, len(self.drive_joints))
        if not isinstance(targets, torch.Tensor) or not targets.is_floating_point():
            raise TypeError("Expected a floating-point target tensor")
        if targets.device != self.device or targets.shape != shape:
            raise ValueError(f"Expected targets of shape {shape} on {self.device}")
        values = targets.detach().to(dtype=torch.float32).contiguous()
        self._sim.targets(values, torch.cuda.current_stream(self.device).cuda_stream)

    def step(self, targets: torch.Tensor | None = None, *, substeps: int = 1):
        """Optionally set targets, then advance with those targets held constant."""
        if not isinstance(substeps, int) or not 0 < substeps < 2**31:
            raise ValueError("substeps must be a positive integer")
        if targets is not None:
            self.set_targets(targets)
        with torch.cuda.device(self.device):
            self._sim.step(substeps)
