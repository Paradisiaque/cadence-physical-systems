"""Archive integrity checks independent of the numerical refit."""
from copy import deepcopy
import json
from unittest import TestCase, mock

import reproduce_mapping as study


class MappingEvidence(TestCase):
    def setUp(self):
        self.rows = list(map(json.loads, (study.RAW/"timeline.jsonl").read_text().splitlines()))
        self.moves = study.read("feedback")
        self.holds = study.read("holds")
        self.requests = study.read("dispatch")

    def verify_records(self):
        # Supply the archived votes to isolate the chronology and evidence
        # checks. reproduce_mapping.py separately refits and runs both models.
        events = sorted(self.moves+self.holds, key=lambda m: m["seq"])
        model, learner = mock.Mock(), mock.Mock()
        model.decide.side_effect = [m["decision"] for m in events]
        learner.predict.side_effect = [m["prediction"] for m in self.requests]
        learner.observe.side_effect = [m["learning"] for m in self.moves]
        study.verify_physical(self.rows, self.moves, self.holds, self.requests, model, learner)

    def test_changed_dispatch_or_retrospective_prediction_is_rejected(self):
        self.verify_records()
        self.requests[0]["prediction"]["prediction"] = "still"
        with self.assertRaisesRegex(ValueError, "changed dispatch"):
            self.verify_records()
        self.requests = study.read("dispatch")
        self.moves[0]["learning"]["prediction"] = "still"
        with self.assertRaisesRegex(ValueError, "forecast changed"):
            self.verify_records()

    def test_expired_poll_schedule_and_invalid_board_time_fail(self):
        index = self.requests[0]["seq"]
        self.rows[index-1]["elapsed_ms"] = 5000
        with self.assertRaisesRegex(ValueError, "scheduled poll"):
            self.verify_records()
        self.rows[index-1]["elapsed_ms"] = 4900
        self.moves[0]["before"]["board_ms"] += 600
        with self.assertRaisesRegex(ValueError, "dispatch timing"):
            self.verify_records()

    def test_stable_window_cannot_explain_archived_hold(self):
        end = self.holds[0]["seq"]
        for row in self.rows[end-5:end]:
            row["reading"]["cm"] = self.rows[end]["reading"]["cm"]
        with self.assertRaisesRegex(ValueError, "host veto"):
            self.verify_records()

    def test_session_duration_count_budget_and_shutdown(self):
        info = study.read("session")
        study.check_session(info, self.rows, self.moves)
        for key, value in [("duration_ms", 59000), ("used_counts", 0), ("shutdown_ack", False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.check_session(dict(info, **{key:value}), self.rows, self.moves)
        altered = deepcopy(self.moves)
        altered[0]["counts"][1] += 1
        with self.assertRaises(ValueError):
            study.check_session(info, self.rows, altered)

    def test_report_is_self_contained_and_distinguishes_forecast_classes(self):
        summary, projection = [json.loads((study.ROOT/file).read_text())
                               for file in ("summary.json","projection.json")]
        page = study.render(self.rows, self.moves, self.holds, summary, projection)
        self.assertIn("004 · XRP sonar mapping", page)
        self.assertIn("54 times", page)
        self.assertEqual(summary["range_forecast"]["transitions"], 0)
        self.assertNotRegex(page, r"@[A-Z]+@|<script src=|https?://")
        self.assertEqual(page, (study.ROOT/"replay.html").read_text(encoding="utf-8"))
