"""Cpu-only Cadence graph, encoding, checkpoint and refusal regressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
from cadence import Brain

from cadence_xrp import OUTPUTS, XRPBrain, encode
from cadence_xrp.offline import demo
from pilot import create_brain


POSE = dict(left=.25, right=.75, cm=38)


class FullBrainTests(TestCase):
    def test_graph_and_connected_sensor_channels(self):
        model = XRPBrain()
        b = model.brain
        self.assertIsInstance(b, Brain)
        self.assertEqual(tuple(b.learner.slot_sizes), (2, 2, 2))
        self.assertIsNotNone(b.recall)
        self.assertIsNotNone(b.working_memory)
        populations = b.connectome.populations
        for name in ("sensory", "module_0", "association", "observer_0", "motor"):
            self.assertIn(name, populations)
        self.assertEqual(len(b.sensory_index), 46)
        self.assertEqual(len(b.motor_index), 6)
        self.assertTrue(set(b.sensory_index).issubset(b.connectome.pre))
        self.assertTrue(set(b.motor_index).issubset(b.connectome.post))
        axes = [-.2, .5, 1, -60, 120, 5]
        row = dict(POSE, imu=axes, delta_encoder_counts=[0, 35], previous="forward")
        x = encode(row)
        self.assertEqual(set(x), set(b.senses))
        np.testing.assert_equal(x["available"], [[1., 1.]])
        np.testing.assert_equal(encode(POSE)["available"], [[0., 0.]])
        np.testing.assert_allclose(x["imu"], [[-.05, .125, .25, -.12, .24, .01]])
        np.testing.assert_allclose(x["encoders"], [[0, 35/585]])
        signal = encode(dict(row, previous="signal", commanded_degrees=90))
        self.assertNotEqual(x["command"][0, -1], signal["command"][0, -1])
        self.assertFalse(np.array_equal(b.stimulus(x), b.stimulus(signal)))
        for key in ("imu", "encoders", "floor", "sonar"):
            self.assertFalse(np.array_equal(b.stimulus(x),
                b.stimulus(dict(x, **{key: np.zeros_like(x[key])}))))

    def test_invalid_input_does_not_reuse_an_answer(self):
        model = XRPBrain()
        self.assertTrue(model.observe(POSE).qualified)
        for patch in (dict(cm=False), dict(left=None), dict(right=float("nan")),
                      dict(imu=[0]*5), dict(imu=[float("inf")]*6),
                      dict(delta_encoder_counts=[1, True]), dict(delta_encoder_counts=[0]),
                      dict(previous="signal"), dict(previous="signal", commanded_degrees=150),
                      dict(previous="forward", commanded_degrees=90), dict(previous="wrong")):
            with self.subTest(patch=patch):
                answer = model.observe(dict(POSE, **patch))
                self.assertFalse(answer.qualified)
                self.assertIsNone(answer.choice)
        with mock.patch.object(model.brain, "act", side_effect=RuntimeError("Refusal")):
            self.assertIsNone(model.observe(POSE).choice)

    def test_mixed_outputs_and_failed_qualification(self):
        model = XRPBrain()
        model.observe(POSE)
        for values in ([0, 1, 1], [1, 0, 1], [1, 1, 1]):
            with mock.patch.object(model.brain, "act", return_value=np.array([values])):
                result = model.observe(POSE)
                self.assertTrue(result.qualified)
                self.assertIsNone(result.choice)
                self.assertIn("refused", result.reason)
        with mock.patch.object(model, "brain") as brain:
            brain.act.return_value = np.array([[1, 1, 0]])
            for err in (1., float("nan"), -1.):
                brain.last_settlement = dict(qualified=True, max_residual=err, tolerance=.003)
                self.assertIsNone(model.observe(POSE).choice)

    def test_resume_continuing_stream_and_reject_original_pilot(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"full.npz"
            model = XRPBrain.fit([dict(POSE, action="forward"), dict(POSE, cm=17, action="stop")])
            model.observe(POSE)
            model.save(path)
            loaded = XRPBrain.load(path)
            for cm in (17, 38, 38):
                original = model.observe(dict(POSE, cm=cm))
                restored = loaded.observe(dict(POSE, cm=cm))
                self.assertEqual(original.slots, restored.slots)
                self.assertAlmostEqual(original.residual, restored.residual)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                XRPBrain.load(create_brain().save(Path(folder)/"legacy.npz"))

    def test_teaching_refuses_bad_robot_data(self):
        for e in [dict(POSE, powered=True), dict(POSE, button=True), dict(POSE, cm=25)]:
            with self.assertRaises(ValueError):
                XRPBrain.fit([dict(e, action="forward")])

    def test_demo_does_not_touch_usb(self):
        with mock.patch("serial.Serial", side_effect=AssertionError("Unexpected serial access")):
            _, report = demo()
        self.assertEqual([r["choice"] for r in report["results"]], list(OUTPUTS))
        self.assertTrue(all(r["qualified"] for r in report["results"]))
