"""Replay real Cadence updates on synthetic cues in temporary directories only."""

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from balance import effort, target
from cadence_xrp import XRPBrain
from cadence_xrp.wheel_effort import teach_effort
from xrp_learning_view import learning_packet
import xrp_learning_view as viewer


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build_history(root):
    # Real solver and real weight updates, with no dependency on private data.
    prior = root / "full" / "offline" / "stand" / "brain.npz"
    prior.parent.mkdir(parents=True)
    model = XRPBrain.fit([dict(left=.95, right=.95, cm=cm, action=label)
                          for cm, label in ((17., "stop"), (43., "forward"))])
    model.save(prior)
    for i, (counts, trim) in enumerate([([36, 47], 0), ([34, 38], 0), ([37, 39], 1)], 1):
        sensor = dict(left=.95, right=.95, cm=43., powered=True, button=False)
        step = dict(time=datetime.now(timezone.utc).isoformat(), approved="forward",
                    stand=True, wheel_ports={"left": 3, "right": 2},
                    decision=dict(choice="forward", qualified=True), row=sensor, before=sensor,
                    after=sensor, servo_port=0, degrees=0, outcome="Command finished",
                    delta_encoder_counts=counts)
        if i == 3:
            step.update(full_run="run-000002", trim=trim, effort_pct=effort(trim),
                        duration_ms=100, coast_ms=160)
        cue = dict(sensor, previous="forward", delta_encoder_counts=counts)
        brain = XRPBrain.load(prior)
        result = teach_effort(brain, cue, target(counts, trim))
        run = root / "stand" / "full-learning" / f"run-{i:06d}"
        run.mkdir(parents=True)
        candidate = run / "candidate.npz"
        brain.save(candidate)
        result.update(id=run.name, origin="recorded" if i < 3 else "live",
                      time=datetime.now(timezone.utc).isoformat(), step=step,
                      sha256=digest(candidate), parent_sha256=digest(prior),
                      effort=effort(trim), next=effort(result["after"]["trim"]))
        (run / "update.json").write_text(json.dumps(result, allow_nan=False))
        prior = candidate


class LearningViewTests(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.fixture = Path(tmp.name)
        build_history(cls.fixture)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stand = self.root / "stand"
        self.history = self.stand / "full-learning"
        self.base = self.root / "full" / "offline" / "stand" / "brain.npz"
        copytree(self.fixture / "full", self.root / "full")

    def add(self, i):
        run = self.history / f"run-{i:06d}"
        return copytree(self.fixture / "stand" / "full-learning" / run.name, run)

    def assert_closed(self):
        result = learning_packet(self.stand)
        self.assertEqual(set(result), {"source", "mode", "message"})
        self.assertEqual((result["source"], result["mode"]), ("xrp", "learning"))
        self.assertTrue(result["message"])

    def test_first_following_and_live_updates(self):
        self.assert_closed()
        prior = self.base
        for i in range(1, 4):
            run = self.add(i)
            record = json.loads((run / "update.json").read_text())
            candidate = run / "candidate.npz"
            with self.subTest(run=i):
                packet = learning_packet(self.stand)
                self.assertEqual((packet["source"], packet["mode"], packet["profile"]),
                                 ("xrp", "learning", "stand"))
                self.assertEqual(json.loads(json.dumps(packet, allow_nan=False)), packet)
                info, graph = packet["learning"], packet["graph"]
                frame, = packet["frames"]
                for key in ("id", "time", "origin", "effort", "next", "learn_ms"):
                    self.assertEqual(info[key], record[key])
                counts = record["step"]["delta_encoder_counts"]
                self.assertEqual(info["counts"], counts)
                self.assertEqual(info["tolerance"], 2)
                self.assertEqual(info["gap"], abs(counts[0] - counts[1]))
                self.assertEqual(frame["frame"], run.name)
                self.assertEqual(frame["time"], info["time"])
                self.assertTrue(frame["independent"])
                self.assertEqual(frame["version"], digest(candidate))
                self.assertEqual(graph["version"], frame["version"])
                self.assertEqual(frame["row"], dict(record["step"]["after"], imu=None,
                                 delta_encoder_counts=counts, previous="forward", commanded_degrees=None))
                for key in ("choice", "slots", "steps", "residual", "tolerance"):
                    self.assertEqual(frame[key], record["after"][key])
                self.assertAlmostEqual(frame["residuals"][-1], frame["residual"], places=13)
                old, new = [XRPBrain.load(p).brain for p in (prior, candidate)]
                delta = new.brain.weights - old.brain.weights
                edges = np.asarray(graph["edges"])
                self.assertEqual(edges.shape, (8176, 3))
                np.testing.assert_array_equal(edges[:, 0], new.connectome.pre)
                np.testing.assert_array_equal(edges[:, 1], new.connectome.post)
                np.testing.assert_array_equal(edges[:, 2], new.brain.weights)
                np.testing.assert_array_equal(info["delta"], delta)
                self.assertGreater(info["changed"], 0)
                self.assertEqual(info["changed"], np.count_nonzero(delta))
                self.assertTrue(np.any(delta > 0) and np.any(delta < 0))
                direct = XRPBrain.load(candidate)
                direct.reset()
                direct.observe(frame["row"])
                np.testing.assert_array_equal(frame["states"][-1],
                                              direct.brain.basal_ganglia.state.activation[0])
            prior = candidate

    def test_missing_incomplete_or_replaced_weights_cannot_show_stale_update(self):
        first = self.add(1)
        self.assertIn("learning", learning_packet(self.stand))
        parent = first / "candidate.npz"
        second = self.add(2)
        for path in (parent, second / "candidate.npz"):
            saved = path.read_bytes()
            path.write_bytes(saved + b"changed")
            self.assert_closed()
            path.write_bytes(saved)
        (self.history / "run-000003").mkdir()
        self.assert_closed()

    def test_mutated_proposals_checkpoints_and_counts_are_not_displayed(self):
        run = self.add(1)
        path = run / "update.json"
        original = json.loads(path.read_text())
        for group, field, value in (
            (None, "sha256", "wrong"), (None, "parent_sha256", "wrong"),
            (None, "id", "../data"), (None, "learn_ms", -1), (None, "origin", "other"),
            (None, "next", [28, 28]), (None, "effort", [29, 29]),
            ("step", "delta_encoder_counts", [0, 40]), ("step", "outcome", "Unconfirmed"),
            ("before", "choice", "left"), ("after", "slots", [1, 0, 0]),
            ("before", "margins", [0, 0, 0]), ("after", "residual", 0.),
            ("before", "trim", 999), ("after", "trim", 0),
        ):
            with self.subTest(group=group, key=field):
                record = deepcopy(original)
                (record if group is None else record[group])[field] = value
                path.write_text(json.dumps(record))
                self.assert_closed()
        path.write_text(json.dumps(dict(original, next=None)))
        self.assertIsNone(learning_packet(self.stand)["learning"]["next"])

    def test_topology_mismatch_is_rejected_before_subtracting_edges(self):
        self.add(1)
        capture = viewer.checkpoint_frame

        def different_order(path, version, cue):
            graph, trace = capture(path, version, cue)
            if path == self.base:
                graph["edges"].reverse()
            return graph, trace

        with mock.patch.object(viewer, "checkpoint_frame", side_effect=different_order):
            self.assert_closed()

    def test_memory_uses_the_averaged_cue_but_shows_raw_counts_and_changes(self):
        # Exercise the theater's cache directly without opening any sockets.
        import theater
        from memory_learning import memory_cue, summary

        self.enterContext(mock.patch.object(theater, "DATA", self.root))
        self.addCleanup(theater.full_snapshot.cache_clear)
        full = self.add(1)
        original = json.loads(theater.full_view())["learning"]
        self.assertNotIn("memory", original)
        prior = full / "candidate.npz"
        source = json.loads((full / "update.json").read_text())["step"]
        data = [([47,42], 0), ([38,42], -1), ([37,47], 0), ([47,46], 0),
                ([35,35], 0), ([44,38], 0)]
        log = []
        for i, (counts, trim) in enumerate(data):
            step = dict(source, session=str(1000+i), delta_encoder_counts=counts,
                        trim=trim, effort_pct=effort(trim), duration_ms=100, coast_ms=160)
            if i == 5:
                step.update(memory_mode=True, full_run="run-000001")
            elif i >= 2:
                step.update(fixed_baseline=True)
            log.append(step)
            if len(log) < 5:
                continue
            journal = self.root / "steps.jsonl"
            journal.write_text("".join(json.dumps(s)+"\n" for s in log))
            memory = [{key: s[key] for key in ("session", "delta_encoder_counts", "trim")}
                      for s in log[-5:]]
            stats = summary(memory)
            cue = memory_cue(memory, step["after"])
            model = XRPBrain.load(prior)
            old = model.brain.brain.weights.copy()
            result = teach_effort(model, cue, stats["target"])
            run = self.stand / "memory-learning" / f"run-{i-3:06d}"
            run.mkdir(parents=True)
            candidate = run / "candidate.npz"
            model.save(candidate)
            result.update(id=run.name, origin="recorded" if i == 4 else "live",
                          step=step, time=datetime.now(timezone.utc).isoformat(),
                          memory=memory, evidence=stats, parent_sha256=digest(prior), sha256=digest(candidate),
                          effort=effort(trim), next=effort(stats["target"]))
            path = run / "update.json"
            path.write_text(json.dumps(result))
            packet = json.loads(theater.full_view())
            info = packet["learning"]
            self.assertEqual((info["study"], info["id"]), ("memory", run.name))
            self.assertEqual(info["next"], [28, 28])
            self.assertEqual(info["counts"], counts)
            self.assertEqual(len(info["memory"]), 5)
            self.assertNotIn("session", info["memory"][-1])
            self.assertEqual(info["memory_summary"]["comparable"], 4)
            self.assertNotEqual(stats["cue_counts"], counts)
            self.assertEqual(packet["frames"][0]["row"]["delta_encoder_counts"], stats["cue_counts"])
            np.testing.assert_array_equal(info["delta"], model.brain.brain.weights - old)
            prior = candidate

        # The current update must disappear even if an older valid run exists.
        changed = dict(result, memory=list(reversed(memory)))
        path.write_text(json.dumps(changed))
        self.assertNotIn("learning", json.loads(theater.full_view()))
        path.write_text(json.dumps(dict(result, evidence=dict(stats, comparable=99))))
        self.assert_closed()
        path.write_text(json.dumps(result))
        journal.write_text("".join(json.dumps(s)+"\n" for s in log[2:]))
        self.assertNotIn("learning", json.loads(theater.full_view()))
