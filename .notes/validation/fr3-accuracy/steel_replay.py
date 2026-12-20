"""Sample actual body outputs of the two Steel robot benchmark presets."""
from pathlib import Path
import sys
import numpy as np
import warp as wp
import newton
from newton.solvers import SolverSteel
from steel_robots import build

wp.config.quiet = True
wp.init()
wp.set_device('cuda:0')
worlds = 4096
model, links = build(Path(sys.argv[1]), worlds)
control = model.control()
print("gravity", model.gravity.numpy().reshape(-1, 3)[0], flush=True)
for name, settings in [('default', {}), ('tuned', dict(iterations=1, reuse_kinematics=True))]:
    solver = SolverSteel(model, **settings)
    a, b = model.state(), model.state()
    def reset():
        a.joint_q.assign(model.joint_q)
        a.joint_qd.assign(model.joint_qd)
        newton.eval_fk(model, a.joint_q, a.joint_qd, a)
        solver.reset(a)
    reset()
    for _ in range(10):
        solver.step(a, b, control, None, .001)
        a, b = b, a
    reset()
    with open(f"steel-{name}.bin", "wb") as f:
        for i in range(1001):
            if i:
                solver.step(a, b, control, None, .001)
                a, b = b, a
            x = a.body_q.numpy().reshape(worlds, -1, 7)
            if not (np.isfinite(x).all() and np.isfinite(a.body_qd.numpy()).all()):
                raise ValueError(f"Invalid {name} state at {i}")
            if solver.constraint_overflow.numpy().any():
                raise ValueError(f"Overflow in {name} at {i}")
            x[:8, links, :].astype('<f8').tofile(f)
    del solver
