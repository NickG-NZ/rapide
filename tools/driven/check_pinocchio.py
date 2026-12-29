"""Cross-check the eight dense contact solves with a separate Pinocchio model."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pinocchio as pin

import contact_reference as dense


def model_at_stance():
    """Pinocchio joint frames differ from the authored body frames."""
    model = pin.Model()
    frames = [pin.SE3.Identity()]
    for line in (dense.ASSETS / "anymal_c.txt").read_text().splitlines():
        name, parent, *values = line.split()
        v = np.array(values, dtype=float)
        if int(parent) < 0:
            joint = model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), name)
            body = pin.SE3.Identity()
        else:
            a = pin.SE3(pin.Quaternion(v[13:17]).normalized(), v[10:13])
            joint = model.addJoint(int(parent), pin.JointModelRZ(), frames[int(parent)] * a, name)
            body = pin.SE3(pin.Quaternion(v[17:21]).normalized(), np.zeros(3)).inverse()
        assert joint == len(frames)
        frames.append(body)
        xx, xy, xz, yy, yz, zz = v[4:10]
        I = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        model.appendBodyToJoint(joint, pin.Inertia(v[0], v[1:4], I), body)
    q = pin.neutral(model)
    q[2] = dense.HEIGHT
    q[7:] = [0, .4, -.8]*2 + [0, -.4, .8]*2
    data = model.createData()
    mass = pin.crba(model, data, q).copy()
    mass[6:, 6:] += (.06 + .001 * (5. + .001 * 150.)) * np.eye(12)
    pin.computeJointJacobians(model, data, q)

    def jacobian(i, point):
        return pin.getFrameJacobian(model, data, i, pin.SE3(np.eye(3), point),
                                    pin.LOCAL_WORLD_ALIGNED)

    bodies = np.stack([jacobian(i, model.inertias[i].lever) for i in range(1, 14)])
    feet = []
    for index, x, y, z, r in np.loadtxt(dense.ASSETS / "anymal_c.feet", skiprows=1):
        i = int(index)
        center = frames[i].act(np.array([x, y, z]))
        bottom = center - data.oMi[i].rotation.T @ np.array([0., 0., r])
        assert abs(data.oMi[i].act(bottom)[2]) < 1e-12
        feet.append(jacobian(i, bottom)[:3])
    J = np.vstack(feet)
    return bodies, J, np.linalg.solve(mass, J.T)


def check(root):
    bodies, J, X = model_at_stance()
    D = J @ X
    cones = pin.StdVec_CoulombFrictionCone()
    for _ in range(4):
        cones.append(pin.CoulombFrictionCone(.75))
    with np.load(root / "replay/aba-robot.npz") as record:
        rows = record["rows"]
    assert rows.shape == (8, 5)
    _, _, _, linear, angular, j, response = dense.assemble()
    np.testing.assert_allclose(bodies, np.concatenate([linear, angular], axis=1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(J, j, atol=1e-12, rtol=0)
    np.testing.assert_allclose(D, j @ response, atol=1e-12, rtol=0)
    _, _, _, velocities, net = dense.reference(rows)
    results = []
    for i, (z, vx, vz, _, _) in enumerate(rows):
        v = np.zeros(18)
        v[:3] = vx, 0, vz - .00981
        g = J @ v
        g[2::3] += (z-dense.HEIGHT)/.001
        p = np.zeros(12)
        solver = pin.PGSContactSolver(12)
        solver.setAbsolutePrecision(1e-14)
        solver.setRelativePrecision(1e-14)
        solver.setMaxIterations(50000)
        if not solver.solve(D, g, cones, p, .5):
            raise ValueError(f"Pinocchio failed at start {i}")
        velocity = bodies @ (v + X @ p)
        local = p.reshape(4, 3)
        other = dense.solve(j @ response, g, 0.)
        delta = velocity - velocities[i]
        results.append(dict(world=i, pinocchio=pin.__version__, numpy=np.__version__,
                            response_max_abs=np.max(abs(D-j@response)),
                            foot_component_Ns=np.max(abs(local-other)),
                            net_l2_Ns=np.linalg.norm(local.sum(axis=0)-net[i]),
                            com_component_m_s=np.max(abs(delta[:, :3])),
                            angular_component_rad_s=np.max(abs(delta[:, 3:]))))
        np.testing.assert_allclose(local, other, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(local.sum(axis=0), net[i], atol=1e-9, rtol=0.)
        np.testing.assert_allclose(velocity, velocities[i], atol=1e-9, rtol=0.)
    with (root / "pinocchio.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
