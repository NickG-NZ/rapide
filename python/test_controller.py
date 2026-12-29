"""Run with python -m unittest discover -s python on a CUDA build."""
import unittest

import torch
import rapide_cuda as rp


def arm():
    builder = rp.ModelBuilder()
    link = builder.add_body("arm", mass=1.0, inertia=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    joint = builder.add_joint(rp.JointType.REVOLUTE, 0, link)
    return rp.Simulator(builder.build(), 33, [rp.Drive(joint, kp=80, kd=4)])


class ModelTests(unittest.TestCase):
    def test_anymal_model(self):
        model = rp.anymal_c()
        self.assertIsInstance(model, rp.Model)
        self.assertEqual([model.body_names[s.body] for s in model.spheres],
                         ["LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"])
        self.assertEqual([d.joint for d in model.drives], list(range(12)))
        self.assertEqual([d.target for d in model.drives],
                         [0, .4, -.8, 0, .4, -.8, 0, -.4, .8, 0, -.4, .8])

    def test_builder_defaults(self):
        builder = rp.ModelBuilder()
        body = builder.add_body("link", 1., [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        hinge = builder.add_joint(rp.JointType.REVOLUTE, 0, body)
        model = builder.build(drives=[rp.Drive(hinge, kp=10, kd=2)],
                              spheres=[rp.Sphere(body, [0., 0., .1], .1)])
        self.assertEqual(model.drives[0].kp, 10)
        self.assertEqual(model.spheres[0].body, body)
        self.assertEqual(model.spheres[0].radius, .1)
        plain = builder.build()
        self.assertEqual(plain.drives, [])
        self.assertEqual(plain.spheres, [])


class ControllerTests(unittest.TestCase):
    def test_ground_contacts_use_body_origins(self):
        builder = rp.ModelBuilder()
        spheres = []
        for i in range(5):
            body = builder.add_body(str(i), 1., [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                                    pose=rp.Pose([i, 0., .1]), com=[0., 0., .05])
            spheres.append(rp.Sphere(body, [0., 0., 0.], .1))
        sim = rp.Simulator(builder.build(spheres=spheres), 3)
        sim.step(substeps=100)
        heights = sim.observe().body_pos[:, 1:, 2]
        torch.testing.assert_close(heights, torch.full_like(heights, .1), rtol=0, atol=1e-5)

    def test_anymal_defaults_and_overrides(self):
        model = rp.anymal_c()
        sim = rp.Simulator(model, 3)
        self.assertEqual(sim.drive_joints, tuple(range(12)))
        stance = sim.observe().joint_pos
        sim.step(stance, substeps=100)
        supported = sim.observe()
        sim.reset()
        sim.step(substeps=100)
        torch.testing.assert_close(sim.observe().joint_pos, supported.joint_pos,
                                   atol=1e-5, rtol=0)

        free = rp.Simulator(model, 3, spheres=())
        self.assertEqual(free.drive_joints, sim.drive_joints)
        free.step(substeps=100)
        base = model.body_names.index("base")
        drop = supported.body_pos[:, base, 2] - free.observe().body_pos[:, base, 2]
        self.assertTrue((drop > .01).all())
        self.assertEqual(rp.Simulator(model, 3, drives=()).drive_joints, ())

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
        sim = rp.Simulator(builder.build(), 1)
        sim.step()
        self.assertEqual(sim.observe().joint_vel.shape, (1, 0))
        self.assertLess(sim.observe().body_lin_vel[0, 1, 2].item(), 0)

    def test_precision_selection(self):
        model = rp.anymal_c()
        with self.assertRaises(ValueError):
            rp.Simulator(model, 2, precision="half")
        with self.assertRaises(ValueError):
            rp.Simulator(model, 2, precision="fp32", tolerance=0)
        sim = rp.Simulator(model, 17, precision="fp32", tolerance=1e-5)
        ref = rp.Simulator(model, 17)
        angles = ref.observe().joint_pos + .01
        strict = rp.Simulator(model, 17, precision="fp32", tolerance=1e-14)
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
        sim = rp.Simulator(rp.anymal_c(), 9)
        policy = torch.nn.Linear(24, 12, device=sim.device)
        obs = sim.observe()
        features = torch.cat([obs.joint_pos, obs.joint_vel], dim=-1)
        targets = obs.joint_pos + 0.01 * policy(features)
        padded = torch.stack((targets, targets), dim=-1).double()
        sim.step(padded[..., 0], substeps=20)
        self.assertTrue(torch.isfinite(sim.observe().joint_vel).all())


if __name__ == "__main__":
    unittest.main()
