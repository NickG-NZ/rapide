"""Offline checks. Build gauge_cloth first for the solver replays."""

import unittest
from pathlib import Path

import numpy as np
from report import aligned, baseline, catenary, marker_rms
from run import endpoints, markers, metrics, predict, recording, shell_material

BINARY = Path("build/Release/gauge_cloth")


def tracks(points):
    return {
        str(i): dict(zip("xyz", track.T))
        for i, track in enumerate(points.transpose(1, 0, 2))
    }


def rod(x):
    zero = [0] * len(x)
    return {
        "x": x,
        "y": zero,
        "z": zero,
        "qx": zero,
        "qy": zero,
        "qz": zero,
        "qw": [1] * len(x),
    }


class Measurements(unittest.TestCase):
    def test_rotation(self):
        r = rod([10])
        r["qz"] = r["qw"] = [np.sqrt(0.5)]
        np.testing.assert_allclose(
            endpoints(r, [[5, -200, 0], [5, 200, 0]]),
            [[[210, 5, 0], [-190, 5, 0]]],
            atol=1e-10,
        )

    def test_marker_identity_survives_crossing(self):
        for task in ["bending", "flinging"]:
            pins = [[0, -200, 0], [0, 200, 0]]
            if task == "bending":
                pins += [[400, -200, 0], [400, 200, 0]]
            else:
                pins = [[-200, 0, 0], [200, 0, 0]]
            initial = baseline(np.array([pins], float))[0]
            p = np.stack([initial, initial[::-1]])
            shuffled = np.random.default_rng(10).permutation(len(initial))
            np.testing.assert_allclose(markers(tracks(p[:, shuffled]), task), p)

    def test_window_uses_first_crossing_and_checks_units(self):
        edges = np.array([[[0, -200, 0], [0, 200, 0], [400, -200, 0], [400, 200, 0]]])
        positions = np.repeat(baseline(edges), 4, axis=0)
        data = {
            "translation unit": "mm",
            "FPS": 30,
            "rod_fixed": rod([410] * 4),
            "rod_move": rod([0, 310, 311, 305]),
            "textile": tracks(positions),
        }
        edges, truth, gap = recording(data, "bending")
        self.assertEqual(len(truth), 2)
        np.testing.assert_array_equal(gap, [410, 100])
        np.testing.assert_array_equal(edges[0, :, 0], [5, 5, 405, 405])
        data["translation unit"] = "m"
        with self.assertRaises(ValueError):
            recording(data, "bending")

    def test_material_mapping(self):
        for shear, nu in [(400, 0.25), (10, 0.3), (2000, 0.3)]:
            density, mu, lam, bend = shell_material(
                {
                    "stretch stiffness": 1000,
                    "shear stiffness": shear,
                    "density": 0.15,
                    "bend stiffness": 2e-5,
                }
            )
            self.assertEqual((density, bend), (0.15, 2e-5))
            self.assertAlmostEqual(lam / (lam + 2 * mu), nu)
            self.assertAlmostEqual(2 * mu * (1 + nu), 1000)

    def test_rms_is_per_marker_and_sag_is_vertical(self):
        truth = np.zeros((2, 14, 3))
        prediction = truth + [3, 0, 4]
        scores = metrics(prediction, truth, np.zeros((2, 4, 3)))
        self.assertEqual(scores["rmse_mm"], 5)
        self.assertEqual(scores["sag_rmse_mm"], 4)
        self.assertEqual(marker_rms(prediction - truth), 5)

    def test_fling_alignment_uses_rod_motion(self):
        for delay in (0, 18):
            travel = np.maximum(0, np.arange(181) - delay) * 3
            p = aligned(travel[:, None, None], 700 - travel, False)
            np.testing.assert_allclose(p.ravel(), 20 + 3 * np.arange(151))

    def test_chain_and_repeat_interpolation(self):
        # Equal height endpoints, catenary parameter a = 200 mm.
        width = 400 * np.arcsinh(1)
        points = catenary(np.zeros((1, 3)), np.array([[width, 0, 0]]))
        np.testing.assert_allclose(points[0, 3], [width / 2, 0, 200 * (1 - np.sqrt(2))])
        gap = np.array([410, 310, 311, 110])
        samples = aligned(gap[:, None, None], gap, True)
        np.testing.assert_allclose(samples.ravel(), np.arange(390, 100, -10))


@unittest.skipUnless(BINARY.exists(), "Build gauge_cloth to exercise the C++ solver")
class Replay(unittest.TestCase):
    def test_stationary_hanging_sheet(self):
        edges = np.array([[[-200, 0, 500], [200, 0, 500]]] * 3)
        result = predict(BINARY, edges, (0.15, 500, 200, 2e-5), 8, 4)
        np.testing.assert_allclose(result, baseline(edges), atol=0.3)
        np.testing.assert_allclose(result[0], result[-1], atol=0.001)

    def test_drag_changes_motion_but_not_initial_equilibrium(self):
        edges = np.array([[[-200, 0, 500], [200, 0, 500]]] * 6)
        edges[:, :, 1] = np.arange(6)[:, None] * 25
        material = (0.15, 500, 200, 2e-5)
        vacuum = predict(BINARY, edges, material, 8, 4)
        air = predict(BINARY, edges, material, 8, 4, drag=1.2)
        np.testing.assert_array_equal(air[0], vacuum[0])
        self.assertGreater(np.linalg.norm(air[-1] - vacuum[-1]), 1)
        with self.assertRaises(RuntimeError):
            predict(BINARY, edges, material, 8, 4, drag=-1)

    def test_normal_response_without_quadratic_drag(self):
        edges = np.array([[[-200, 0, 500], [200, 0, 500]]] * 6)
        edges[:, :, 1] = np.arange(6)[:, None] * 25
        material = (0.15, 500, 200, 2e-5)
        reference = predict(BINARY, edges, material, 8, 4)
        for field in ("added_mass_ratio", "normal_damping_rate"):
            with self.subTest(field=field):
                changed = predict(BINARY, edges, material, 8, 4, **{field: 2})
                np.testing.assert_array_equal(changed[0], reference[0])
                self.assertGreater(np.linalg.norm(changed[-1] - reference[-1]), 1)
                with self.assertRaises(RuntimeError):
                    predict(BINARY, edges, material, 8, 4, **{field: -1})

    def test_membrane_damping_responds_to_moving_pins(self):
        edges = np.array(
            [[[0, -200, 0], [0, 200, 0], [400, -200, 0], [400, 200, 0]]] * 4
        )
        edges[1:, 2:, 0] += 10
        material = (0.15, 500, 200, 2e-5)
        elastic = predict(BINARY, edges, material, 8, 4)
        damped = predict(BINARY, edges, material, 8, 4, membrane_damping_time=0.01)
        np.testing.assert_array_equal(elastic[0], damped[0])
        self.assertGreater(np.linalg.norm(elastic[1] - damped[1]), 0.01)
        with self.assertRaises(RuntimeError):
            predict(BINARY, edges, material, 8, 4, membrane_damping_time=-0.01)

    def test_independent_shear_on_a_skewed_sheet(self):
        edges = np.array(
            [[[0, -200, 0], [0, 200, 0], [400, -200, 0], [400, 200, 0]]] * 4
        )
        edges[1:, 2:, 1] += 10
        args = (BINARY, edges, (0.15, 500, 200, 2e-5), 8, 4)
        reference = predict(*args)
        same = predict(*args, shear_modulus=500)
        np.testing.assert_allclose(same, reference, atol=1e-7, rtol=0)
        soft = predict(*args, shear_modulus=10)
        self.assertGreater(np.linalg.norm(soft[-1] - reference[-1]), 0.1)
        damped = predict(*args, membrane_damping_time=0.01, shear_modulus=10)
        np.testing.assert_array_equal(soft[0], damped[0])
        self.assertGreater(np.linalg.norm(soft[1] - damped[1]), 0.01)
        for invalid in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(RuntimeError):
                predict(*args, shear_modulus=invalid)

    def test_sag_under_gravity(self):
        edges = np.array(
            [[[0, -200, 0], [0, 200, 0], [395, -200, 0], [395, 200, 0]]] * 2
        )
        result = predict(BINARY, edges, (0.15, 500, 200, 2e-5), 8, 4)
        self.assertTrue(np.all(result[:, [3, 10], 2] < -10))
        np.testing.assert_allclose(result[0], result[1], atol=0.001)
        with self.assertRaises(RuntimeError):
            predict(BINARY, edges, (0.15, 500, 200, 2e-5), 7, 4)


if __name__ == "__main__":
    unittest.main()
