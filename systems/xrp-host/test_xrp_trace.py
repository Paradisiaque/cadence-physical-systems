"""Offline regressions for native 278-unit viewer captures. No hardware or training."""
import json
from pathlib import Path
from unittest import TestCase, mock, skipUnless

import numpy as np
from cadence import record_settlements

from cadence_xrp import OUTPUTS, XRPBrain
from xrp_trace import frame, sequence, topology


ROOT = Path(__file__).resolve().parent / "data" / "full" / "offline"
PROFILES = ("floor", "stand", "demo")
LIVE = {
    "left": .91, "right": .94, "cm": 44.05, "powered": False, "button": False,
    "imu": None, "delta_encoder_counts": None, "previous": None, "commanded_degrees": None,
}


def demo_rows():
    feedback = dict(delta_encoder_counts=[0, 0])
    for pose, bits in zip(
        ((.1, .1, 40), (.85, .85, 40), (.85, .1, 40), (.1, .85, 40), (.85, .85, 20)),
        OUTPUTS.items(), strict=True,
    ):
        x, y, distance = pose
        yield dict(left=x, right=y, cm=distance, imu=[0, 0, 1, 0, 0, 0], **feedback)
        action, (left, right, _) = bits
        feedback = dict(previous=action, delta_encoder_counts=[left*30, right*30])


@skipUnless(all((ROOT / p / "brain.npz").is_file() for p in PROFILES),
            "The three private full-XRP checkpoints are required.")
class XRPTraceTests(TestCase):
    def setUp(self):
        serial = mock.patch("serial.Serial", side_effect=AssertionError("Unexpected USB access"))
        serial.start()
        self.addCleanup(serial.stop)

    def test_exact_graph_and_caller_isolation(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                b = XRPBrain.load(ROOT / profile / "brain.npz").brain
                graph = topology(profile)
                self.assertEqual(json.loads(json.dumps(graph, allow_nan=False)), graph)
                edges = np.array(graph["edges"])
                self.assertEqual(edges.shape, (8176, 3))
                np.testing.assert_array_equal(edges[:, 0], b.connectome.pre)
                np.testing.assert_array_equal(edges[:, 1], b.connectome.post)
                np.testing.assert_array_equal(edges[:, 2], b.brain.weights)
                covered = []
                for name, start, count in graph["groups"]:
                    indices = list(range(start, start + count))
                    self.assertEqual(list(b.connectome.populations[name]), indices)
                    covered.extend(indices)
                self.assertEqual(covered, list(range(278)))
                graph["edges"][0][2] = 999
                self.assertEqual(topology(profile)["edges"][0][2], b.brain.weights[0])

    def check_capture(self, reference, row, result):
        records = []
        with record_settlements(records.append):
            decision = reference.observe(row)
        self.assertTrue(result["qualified"])
        self.assertEqual(result["choice"], decision.choice)
        self.assertEqual(result["slots"], list(decision.slots))
        self.assertEqual(result["steps"], decision.steps)
        self.assertEqual(result["tolerance"], decision.tolerance)
        self.assertEqual(result["residual"], decision.residual)
        self.assertEqual(result["reason"], decision.reason)
        self.assertGreater(result["settle_ms"], 0)
        np.testing.assert_array_equal(result["drive"], records[0].drive[0])
        ts = result["sweeps"]
        self.assertEqual(ts, sorted(set(ts)))
        self.assertEqual((ts[0], ts[-1]), (0, decision.steps))
        self.assertLessEqual(len(ts), 40)
        self.assertEqual(len(result["residuals"]), len(ts))
        self.assertAlmostEqual(result["residuals"][-1], decision.residual, places=13)
        states = [records[0].activation[0, 0]]
        for part in records:
            states.extend(part.activation[1:, 0])
        self.assertEqual(len(states), decision.steps + 1)
        np.testing.assert_array_equal(result["states"], np.array(states)[ts])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_live_shapes_and_direct_observations(self):
        for profile in PROFILES:
            model = XRPBrain.load(ROOT / profile / "brain.npz")
            # Second pose also exercises the floor checkpoint's damped solver.
            for row in (LIVE, list(demo_rows())[0] | dict(left=.85),
                        dict(LIVE, previous="forward", delta_encoder_counts=[34, 38]),
                        dict(LIVE, previous="signal", commanded_degrees=90,
                             imu=[-.1, .2, 1, 10, -12, 9], delta_encoder_counts=[0, 0])):
                with self.subTest(profile=profile, row=row):
                    model.reset()
                    result = frame(profile, row)
                    self.assertTrue(result["independent"])
                    self.assertEqual(result["profile"], profile)
                    self.check_capture(model, row, result)
                    expected = [int(row.get(k) is not None) for k in ("imu", "delta_encoder_counts")]
                    self.assertEqual(result["drive"][44:46], expected)
                    if profile == "floor" and row["left"] == .85:
                        self.assertGreater(result["damping_halvings"], 0)

    def test_continuing_stream_memory_and_isolation(self):
        model = XRPBrain.load(ROOT / "demo" / "brain.npz")
        model.reset()
        rows = list(demo_rows())
        independent = frame("demo", rows[1])
        traces = sequence("demo", rows)
        self.assertEqual([r["choice"] for r in traces], list(OUTPUTS))
        for i, (row, result) in enumerate(zip(rows, traces, strict=True)):
            self.assertEqual(result["stream_index"], i)
            self.assertFalse(result["independent"])
            self.check_capture(model, row, result)
        for first, last in ((102, 126), (140, 186), (186, 232), (232, 278)):
            self.assertFalse(any(independent["states"][-1][first:last]))
            self.assertTrue(any(traces[1]["states"][-1][first:last]))
        self.assertEqual(independent["states"], frame("demo", rows[1])["states"])

    def test_no_stale_outputs_or_cross_stream_leak_after_failure(self):
        expected = frame("demo", LIVE)
        for bad in (dict(LIVE, cm=None), dict(LIVE, imu=[.1]),
                    dict(LIVE, delta_encoder_counts=[1, True])):
            with self.assertRaises(ValueError):
                sequence("demo", [LIVE, bad])
        self.assertEqual(frame("demo", LIVE)["states"], expected["states"])
        for p in ("../demo", "foo", None):
            with self.assertRaises(ValueError):
                topology(p)
