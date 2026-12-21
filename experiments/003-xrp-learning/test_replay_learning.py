"""Replay synthetic feedback only, including altered and missing evidence."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase, mock

from replay_learning import analyze, Steering, YawStudy


def _feedback(model):
    study = YawStudy(model)
    readings = dict(left=.51, right=.57, cm=45., powered=True, button=False,
                    yaw=330., counts=[10, 20])
    records = []
    for seq, angle, delta, counts in [
        (1, -10., 1.25, [0, 16]), (3, 10., -1.5, [17, 0]),
        (4, 0., -.125, [18, 18]), (8, -10., 1., [0, 13]),
    ]:
        decision = model.decide(readings, angle)
        study.predict(readings, angle)
        before = dict(readings, yaw=readings["yaw"] + .0625)
        after = dict(before, yaw=before["yaw"] + delta,
                     counts=[a+b for a, b in zip(before["counts"], counts)])
        learning = study.observe(delta)
        records.append(dict(seq=seq, reading=readings, error_deg=angle, decision=decision,
                            before=before, after=after, counts=counts, yaw_delta=delta,
                            drive_ms=100, reason="pulse", learning=learning))
        readings = after
    return json.loads(json.dumps(records, allow_nan=False))


class ReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Steering.fit()
        cls.records = _feedback(cls.model)

    def test_new_fit_and_baselines_with_gaps_between_pulses(self):
        original = deepcopy(self.records)
        report = analyze(self.records)
        self.assertEqual(self.records, original)
        for key in ("total", "qualified", "accepted", "changed_updates"):
            self.assertEqual(report[key], 4)
        self.assertEqual(report["changed_weights"],
                         sum(r["learning"]["changed_weights"] for r in self.records))
        self.assertEqual(report["actions"], dict(left=2, right=1, forward=1))
        self.assertEqual(report["outcomes"], dict(left=2, right=1, still=1))
        self.assertTrue(report["hash_chain_verified"])
        self.assertEqual(report["initial_sha256"], self.records[0]["learning"]["before_sha256"])
        self.assertEqual(report["final_sha256"], self.records[-1]["learning"]["after_sha256"])
        scores = report["scores"]
        self.assertEqual(scores["online"]["correct"], sum(r["learning"]["correct"] for r in self.records))
        self.assertEqual(scores["frozen"], dict(total=4, correct=1, accuracy=.25))
        self.assertEqual(scores["repeat"], dict(total=3, correct=0, accuracy=0.))
        self.assertEqual(scores["rule"], dict(total=4, correct=4, accuracy=1.))
        json.dumps(report, allow_nan=False)

    def test_different_cpu_digests_and_tiny_numeric_variations(self):
        records = deepcopy(self.records)
        for row in records:
            for key in ("before_sha256", "after_sha256", "frozen_sha256"):
                old = row["learning"][key]
                row["learning"][key] = sha256(("alternate " + old).encode()).hexdigest()
            row["decision"]["settle_ms"] += 1
            row["learning"]["residual"] += 1e-11
        with mock.patch.object(Steering, "fit", return_value=self.model):
            verified = analyze(records)
            self.assertTrue(verified["hash_chain_verified"])
            self.assertEqual(verified["final_sha256"], records[-1]["learning"]["after_sha256"])
            repeat = analyze(records[:1])["scores"]["repeat"]
            self.assertEqual(repeat, dict(total=0, correct=0, accuracy=None))

    def test_inconsistent_sensor_vote_and_lesson_fields_fail(self):
        # Reuse the same trained steering graph in these negative cases. Each
        # call to analyze still constructs both new yaw graphs from scratch.
        cases = [
            ("reason", "interrupted"), ("yaw_delta", -1.25), ("before.yaw", 331),
            ("counts", [0, -16]), ("counts", [False, 16]), ("after.counts", [10, 28]),
            ("reading.left", float("nan")), ("reading.powered", False),
            ("error_deg", 10), ("decision.slots", [1, 0, 0]),
            ("decision.qualified", False), ("decision.residual", .02),
            ("learning.prediction", "left"), ("learning.qualified", False),
            ("learning.frozen", "right"), ("learning.repeat", "still"),
            ("learning.rule", "right"), ("learning.actual", "still"),
            ("learning.accepted", False), ("learning.changed_weights", 1),
            ("learning.before_sha256", "a"*64), ("learning.after_sha256", "invalid"),
            ("learning.after_sha256", self.records[0]["learning"]["before_sha256"]),
        ]
        with mock.patch.object(Steering, "fit", return_value=self.model):
            for path, value in cases:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    records = deepcopy(self.records)
                    key, dot, field = path.partition(".")
                    if dot:
                        records[0][key][field] = value
                    else:
                        records[0][key] = value
                    analyze(records)

    def test_sequence_and_hash_chain_cannot_skip_or_repeat_updates(self):
        records = self.records
        with mock.patch.object(Steering, "fit", return_value=self.model):
            for altered in ([], records[1:], [records[0], records[0]],
                            [records[0], records[2]], list(reversed(records))):
                with self.assertRaises(ValueError):
                    analyze(altered)
            for key in ("before_sha256", "frozen_sha256"):
                altered = deepcopy(records)
                altered[1]["learning"][key] = "e"*64
                with self.assertRaises(ValueError):
                    analyze(altered)
