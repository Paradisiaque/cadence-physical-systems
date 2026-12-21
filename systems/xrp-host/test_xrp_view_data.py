"""Test the viewer input adapter without USB, a server, or changes to lab data."""

from datetime import datetime, timedelta
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import xrp_view_data as view


FIELDS = {"left", "right", "cm", "powered", "button", "imu", "delta_encoder_counts",
          "previous", "commanded_degrees"}


class InputAdapterTests(TestCase):
    def setUp(self):
        network = mock.patch.object(view, "urlopen")
        self.open = network.start()
        self.addCleanup(network.stop)
        self.current = dict(connected=True, stand=False, age_ms=10, frame=123,
                            time="2000-01-01T00:00:00.123456+00:00",
                            left=.8, right=.2, cm=40, powered=False, button=False,
                            token="private-token", message="private-message",
                            choice="signal", taught={"stop": 10}, samples=100)

    def respond(self, **updates):
        self.open.return_value = BytesIO(json.dumps(dict(self.current, **updates)).encode())
        return view.read_packet("live")

    def test_profiles_are_whitelisted(self):
        with mock.patch.object(view.xrp_trace, "topology", return_value={"groups": [], "edges": []}) as graph:
            for name in ("floor", "stand", "demo"):
                self.assertEqual(view.graph_packet(name), graph.return_value)
                graph.assert_called_with(name)
            for name in ("../data", "live", "pulses", None):
                with self.assertRaises(ValueError):
                    view.graph_packet(name)
            self.assertEqual(graph.call_count, 3)
        with self.assertRaises(ValueError):
            view.read_packet("other")
        self.open.assert_not_called()

    def test_live_uses_only_sensor_inputs_and_the_correct_profile(self):
        with mock.patch.object(view.xrp_trace, "frame", return_value={"choice": "left"}) as trace:
            ids = set()
            for stand, profile in ((False, "floor"), (True, "stand")):
                pkt = self.respond(stand=stand, age_ms=1300)
                self.open.assert_called_with("http://127.0.0.1:8791/state", timeout=2.5)
                self.assertEqual((pkt["source"], pkt["mode"], pkt["profile"]), ("xrp", "live", profile))
                frame, = pkt["frames"]
                ids.add(frame["frame"])
                self.assertEqual(frame["time"], self.current["time"])
                self.assertEqual(frame["choice"], "left")
                self.assertEqual(set(frame["row"]), FIELDS)
                self.assertEqual(frame["row"], {key: self.current.get(key) for key in FIELDS})
                trace.assert_called_with(profile, frame["row"])
                body = json.dumps(pkt, allow_nan=False)
                for hidden in ("private-", "signal", "taught", "token"):
                    self.assertNotIn(hidden, body)
            self.assertEqual(len(ids), 2)

    def test_invalid_or_unavailable_live_input_never_uses_another_source(self):
        with mock.patch.object(view.xrp_trace, "frame") as trace, \
             mock.patch.object(view.xrp_trace, "sequence") as replay:
            for changes in ({"connected": False}, {"age_ms": 1301}, {"age_ms": -1},
                            {"frame": False}, {"age_ms": float("nan")}, {"cm": None},
                            {"stand": "false"}, {"left": 1.5}, {"right": False},
                            {"previous": "private-token"}, {"imu": [1]}, {"time": "private"}):
                with self.subTest(changes=changes):
                    pkt = self.respond(**changes)
                    self.assertEqual(set(pkt), {"source", "mode", "message"})
                    self.assertEqual(pkt["mode"], "live")
                    self.assertNotIn("private", json.dumps(pkt))
            self.open.side_effect = TimeoutError("private endpoint down")
            self.assertNotIn("private", json.dumps(view.read_packet("live")))
            self.open.side_effect = None
            self.open.return_value = BytesIO(b"{")
            self.assertNotIn("frames", view.read_packet("live"))
            trace.assert_not_called()
            replay.assert_not_called()
            trace.side_effect = ValueError("private settlement")
            self.assertNotIn("frames", self.respond())

    def test_demo_uses_previous_simulated_wheel_outputs(self):
        names = ["stop", "forward", "left", "right", "signal"]
        with mock.patch.object(view.xrp_trace, "sequence", return_value=[
                dict(choice=name, independent=False) for name in names]) as sequence:
            packet = view.read_packet("demo")
            self.assertEqual(packet["profile"], "demo")
            frames = packet["frames"]
            self.assertEqual(len({f["frame"] for f in frames}), 5)
            rows = [f["row"] for f in frames]
            sequence.assert_called_once_with("demo", rows)
            self.assertEqual([row["previous"] for row in rows], [None, *names[:-1]])
            self.assertEqual([row["delta_encoder_counts"] for row in rows],
                             [[0, 0], [0, 0], [30, 30], [0, 30], [30, 0]])
            self.assertEqual([(r["left"], r["right"], r["cm"]) for r in rows],
                             [(.1, .1, 40), (.85, .85, 40), (.85, .1, 40),
                              (.1, .85, 40), (.85, .85, 20)])
            for frame in frames:
                self.assertEqual(set(frame["row"]), FIELDS)
                self.assertIsNone(frame["time"])
                self.assertTrue(frame["label"].startswith("Synthetic"))
                self.assertEqual(frame["row"]["imu"], [0, 0, 1, 0, 0, 0])
            self.open.assert_not_called()

    def test_recorded_pulses_are_confirmed_post_action_frames(self):
        paths = ("steps.jsonl", "stand/first-trial.json", "stand/trial-002.json",
                 "stand/trial-003.json")
        if not all((view.DATA / path).is_file() for path in paths):
            self.skipTest("Private raised-wheel trial inputs are absent.")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "stand").mkdir()
            for name in paths:
                copyfile(view.DATA / name, root / name)
            with mock.patch.object(view, "DATA", root), \
                 mock.patch.object(view.xrp_trace, "frame", return_value={"choice": "stop"}) as trace:
                packet = view.read_packet("pulses")
                self.assertEqual(packet["profile"], "stand")
                frames = packet["frames"]
                self.assertEqual(len({f["frame"] for f in frames}), 2)
                for frame, trial, counts in zip(frames, (2, 3), ([36, 47], [34, 38]), strict=True):
                    src = root / "stand" / f"trial-{trial:03d}.json"
                    step = json.loads(src.read_text())["completed_attempt"]
                    self.assertEqual(set(frame["row"]), FIELDS)
                    self.assertEqual(frame["row"], dict(step["after"], delta_encoder_counts=counts,
                                      previous="forward", imu=None, commanded_degrees=None))
                    self.assertEqual(frame["choice"], "stop")
                    self.assertEqual(datetime.fromisoformat(frame["time"]).utcoffset(), timedelta(0))
                    self.assertGreater(datetime.fromisoformat(frame["time"]), datetime.fromisoformat(step["time"]))
                    trace.assert_any_call("stand", frame["row"])
                self.assertNotIn("session", json.dumps(packet, allow_nan=False))
                self.assertEqual(trace.call_count, 2)
                # A trial artifact on its own is insufficient. Both logs must agree.
                (root / "steps.jsonl").write_text("")
                self.assertNotIn("frames", view.read_packet("pulses"))
                self.open.assert_not_called()
