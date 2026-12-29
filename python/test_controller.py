"""Run with python -m unittest discover -s python on a CUDA build."""
import unittest

import torch
import rapide_cuda as rp


def arm():
    builder = rp.ModelBuilder()
    link = builder.add_body("arm", mass=1.0, inertia=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    joint = builder.add_joint(rp.JointType.REVOLUTE, 0, link)
    return rp.Batch(builder.build(), 33, [rp.Drive(joint, kp=80, kd=4)])


class ControllerTests(unittest.TestCase):
    def test_user_policy(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            sim = arm()
            self.assertEqual(sim.drive_joints, (0,))
            self.assertEqual(sim.model.body_names, ["world", "arm"])
            obs = sim.observe()
            self.assertEqual(obs.body_pos.shape, (33, 2, 3))
            self.assertEqual(obs.joint_pos.shape, (33, 1))
            self.assertTrue(obs.joint_pos.is_cuda)
            self.assertEqual(obs.joint_pos.dtype, torch.float32)
            command = torch.linspace(-.5, .5, 33, device=sim.device)[:, None]

            def controller(state):
                return command - 0.02 * state.joint_vel

            sim.step(controller(obs), substeps=20)
            self.assertTrue((obs.joint_pos == 0).all())
            result = sim.observe()
            self.assertGreater(result.joint_pos[-1, 0].item(), 0)
            self.assertLess(result.joint_pos[0, 0].item(), 0)
            self.assertGreater(result.joint_vel[-1, 0].item(), 0)
            self.assertEqual(result.body_quat.shape, (33, 2, 4))
            self.assertTrue((result.body_quat[:, 0, 3] == 1).all())
            sim.reset()
            sim.step()
            torch.testing.assert_close(sim.observe().joint_pos, obs.joint_pos)

    def test_invalid_action(self):
        sim = arm()
        sim.set_targets(torch.full((33, 1), .2, device=sim.device))
        for bad in (torch.zeros(33, 1), torch.zeros(33, device=sim.device),
                    torch.full((33, 1), torch.nan, device=sim.device)):
            with self.assertRaises(ValueError):
                sim.step(bad)
        with self.assertRaises(TypeError):
            sim.step(torch.ones(33, 1, dtype=torch.int32, device=sim.device))
        with self.assertRaises(ValueError):
            sim.step(torch.full((33, 1), -.2, device=sim.device), substeps=0)
        self.assertTrue((sim.observe().joint_pos == 0).all())
        sim.step()
        self.assertTrue((sim.observe().joint_pos > 0).all())

    def test_no_joints(self):
        builder = rp.ModelBuilder()
        builder.add_body("base", 1., [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                         pose=rp.Pose([0., 0., 1.]))
        sim = rp.Batch(builder.build(), 1)
        sim.step()
        self.assertEqual(sim.observe().joint_vel.shape, (1, 0))
        self.assertLess(sim.observe().body_lin_vel[0, 1, 2].item(), 0)

    def test_precision_selection(self):
        model, feet = rp.anymal_c()
        with self.assertRaises(ValueError):
            rp.Batch(model, 2, precision="half")
        with self.assertRaises(ValueError):
            rp.Batch(model, 2, precision="fp32", tolerance=0)
        drives = [rp.Drive(i, kp=150, kd=5, armature=.06) for i in range(12)]
        sim = rp.Batch(model, 17, drives, spheres=feet, precision="fp32", tolerance=1e-5)
        ref = rp.Batch(model, 17, drives, spheres=feet)
        angles = ref.observe().joint_pos + .01
        strict = rp.Batch(model, 17, drives, spheres=feet, precision="fp32",
                          tolerance=1e-14)
        before = strict.observe()
        with self.assertRaisesRegex(RuntimeError, "not committed"):
            strict.step(angles)
        for actual, expected in zip(strict.observe(), before):
            self.assertTrue(torch.equal(actual, expected))
        for batch in (sim, ref):
            batch.step(angles, substeps=20)
        for a, b in zip(sim.observe(), ref.observe()):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=5e-4)

    def test_neural_policy(self):
        model, spheres = rp.anymal_c()
        drives = [rp.Drive(j, kp=150, kd=5, armature=.06) for j in range(12)]
        sim = rp.Batch(model, 9, drives, spheres=spheres)
        policy = torch.nn.Linear(24, 12, device=sim.device)
        obs = sim.observe()
        features = torch.cat([obs.joint_pos, obs.joint_vel], dim=-1)
        targets = obs.joint_pos + 0.01 * policy(features)
        padded = torch.stack((targets, targets), dim=-1).double()
        sim.step(padded[..., 0], substeps=20)
        self.assertTrue(torch.isfinite(sim.observe().joint_vel).all())


if __name__ == "__main__":
    unittest.main()
