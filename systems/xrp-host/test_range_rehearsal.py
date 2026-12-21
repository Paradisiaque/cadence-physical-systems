"""Exercise the real tracking network using only simulated sonar and temporary state."""
from unittest import TestCase, mock, skipUnless

from range_rehearsal import DT, HOLD_FRAMES, MAX_FRAMES, simulate
from sensor_stream import SOURCE


@skipUnless(SOURCE.is_file(), "Requires the original offline floor model.")
class RangeRehearsalTests(TestCase):
    def setUp(self):
        for api in ("serial.Serial", "socket.create_connection"):
            self.enterContext(mock.patch(api, side_effect=AssertionError("Unexpected live I/O")))

    def test_three_approaches_and_no_prediction_across_turns(self):
        weights = SOURCE.read_bytes()
        run = simulate()
        self.assertEqual(SOURCE.read_bytes(), weights)
        self.assertEqual([leg["heading_deg"] for leg in run["headings"]], [0, 90, 180])
        self.assertEqual(run["scored"], run["frames"] - 3)
        self.assertGreater(run["updates"], 0)
        for leg in run["headings"]:
            rows = [r for r in run["trace"] if r["heading_deg"] == leg["heading_deg"]]
            self.assertEqual(rows[0]["proposal"], "Wait")
            self.assertIsNone(rows[0]["correct"])
            self.assertEqual(leg["status"], "held")
            self.assertTrue(10 <= leg["final_cm"] <= 12)
            self.assertEqual(leg["overshoot_cm"], 0)
            self.assertTrue(all(r["proposal"] == "Hold" for r in rows[-HOLD_FRAMES:]))
            self.assertTrue(all(a["actual_cm"] >= b["actual_cm"] for a, b in zip(rows, rows[1:])))
            advances = [r for r in rows if r["proposal"] == "Approach"]
            self.assertTrue(advances)
            self.assertTrue(all(r["forecast"] == 2 and r["echo_cm"] > 12 for r in advances))
            # Integrating velocity to rest must include the whole coasting distance.
            distance = run["speed_cm_s"] * DT * len(advances)
            self.assertAlmostEqual(leg["start_cm"] - leg["final_cm"], distance, places=4)

    def test_no_echo_during_approach_stops_and_includes_coast(self):
        run = simulate(missing_echo=8)
        leg, = run["headings"]
        self.assertEqual(leg["status"], "missing echo")
        self.assertEqual(run["frames"], 8)
        self.assertEqual(run["scored"], 6)
        last = run["trace"][-1]
        self.assertEqual(last["proposal"], "Stop")
        self.assertIsNone(last["forecast"])
        self.assertLess(leg["final_cm"], last["actual_cm"])

    def test_already_below_ten_never_backs_up_or_turns(self):
        run = simulate((9., 20.))
        leg, = run["headings"]
        self.assertEqual(leg["status"], "below 10 cm")
        self.assertEqual(leg["final_cm"], 9.)
        self.assertEqual(run["frames"], 1)
        self.assertEqual(run["trace"][0]["proposal"], "Stop")

    def test_excess_speed_reports_overshoot_instead_of_assuming_instant_stop(self):
        run = simulate((18., 20.), speed=10.)
        leg, = run["headings"]
        self.assertEqual(leg["status"], "below 10 cm")
        self.assertLess(leg["final_cm"], 10.)
        self.assertAlmostEqual(leg["overshoot_cm"], 10. - leg["final_cm"])

    def test_distant_target_exhausts_budget_without_another_heading(self):
        run = simulate((60., 15.))
        leg, = run["headings"]
        self.assertEqual(leg["status"], "frame limit")
        self.assertEqual(leg["frames"], MAX_FRAMES)
