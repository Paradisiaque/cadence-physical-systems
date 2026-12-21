"""Pure, seeded checks for the 007 simulator. No device or learner required."""
from math import degrees, hypot, radians
from statistics import mean
from unittest import TestCase

from spatial_room import CM_PER_COUNT, RADIUS, Room, _ray


class RoomTests(TestCase):
    def test_start_and_seven_field_sensor_boundary(self):
        scenes = set()
        for seed in range(256):
            room = Room(seed)
            scenes.add(tuple(tuple(box) for box in room.rectangles))
            self.assertEqual((room.x, room.y, room.heading), (0., 0., 0.))
            self.assertFalse(room.collision)
            self.assertGreater(room.clearance(), 58)
            for sign in (-1, 1):
                self.assertGreaterEqual(_ray(room.rectangles, 0, 0, radians(sign*90)), 80)
            for box in room.rectangles:
                x, y, right, top = box
                self.assertLess(x, right)
                self.assertLess(y, top)
            first = room.sense()
            self.assertEqual(set(first), {"cm", "yaw", "left", "right", "counts", "powered", "button"})
            self.assertTrue(58 <= first["cm"] <= 100)
            self.assertTrue(.47581 <= first["left"] <= .63577)
            self.assertTrue(.52196 <= first["right"] <= .68192)
            self.assertLess(abs(first["yaw"]), .05)
            self.assertIs(first["powered"], True)
            self.assertIs(first["button"], False)
            self.assertEqual(first["counts"], [0, 0])
        self.assertEqual(len(scenes), 256)

    def test_identical_seed_repeatability_no_counter_alias_and_poll_independence(self):
        a, b = Room(14), Room(14)
        self.assertEqual(a.rectangles, b.rectangles)
        for action in ("left", "right", "forward", "stop") * 12:
            self.assertEqual(a.step(action), b.step(action))
            self.assertEqual(a.sense(), b.sense())
        first = a.sense()
        first["counts"][0] = -999
        readings = [a.sense() for _ in range(20)]
        self.assertTrue(all(r["counts"][0] >= 0 for r in readings))
        for name in ("left", "right", "yaw", "cm"):
            self.assertGreater(len({r[name] for r in readings}), 1)
        for action in ("left", "forward", "forward", "right") * 10:
            self.assertEqual(a.step(action), b.step(action))
        self.assertEqual(a.sense()["counts"], b.sense()["counts"])
        self.assertEqual((a.x, a.y, a.heading), (b.x, b.y, b.heading))

    def test_front_beam_nearest_surface_cardinal_signs_and_no_echo(self):
        room = Room(3)
        room.rectangles = [[-50, 80, 50, 90], [-50, 55, 50, 70], [42, -35, 45, 35],
                           [-20, -79, 20, -70], [-110, -30, -105, 30]]
        for heading, expected in ((0, 55), (90, 42), (-90, 105), (180, 70), (450, 42)):
            room.heading = heading
            row = room.sense()
            self.assertAlmostEqual(row["cm"], expected, delta=.17)
            self.assertAlmostEqual(row["yaw"], -heading, delta=.05)
        room.heading = 0
        room.rectangles = [[-40, 201, 40, 204], [-20, -80, 20, -75], [20, 30, 30, 40]]
        self.assertIsNone(room.sense()["cm"])
        room.rectangles = [[-40, 200, 40, 204]]
        self.assertTrue(199.8 <= room.sense()["cm"] <= 200)
        room.rectangles = [[5, 48, 9, 60]]
        self.assertTrue(48 < room.sense()["cm"] < 50)  # inside the cone, off the center ray

    def test_signed_hull_distance_around_edges_and_corners(self):
        room = Room(52)
        room.rectangles = [[0, 0, 40, 50]]
        for x, y, expected in ((-12, -5, 13-RADIUS), (20, -11, 0), (51, 40, 0),
                               (20, 55, -6), (0, 0, -RADIUS), (20, 10, -10-RADIUS)):
            room.x, room.y = x, y
            self.assertAlmostEqual(room.clearance(), expected)

    def test_turn_pulses_use_one_wheel_and_accumulate_unwrapped_heading(self):
        for action, sign, wheel in (("left", -1, 1), ("right", 1, 0)):
            with self.subTest(action=action):
                room = Room(887)
                before = room.sense()
                for _ in range(280):
                    x, y, heading = room.x, room.y, room.heading
                    self.assertTrue(room.step(action))
                    row = room.sense()
                    self.assertEqual(row["counts"][1-wheel], 0)
                    self.assertTrue(11 <= row["counts"][wheel]-before["counts"][wheel] <= 21)
                    self.assertTrue(.7 < (room.heading-heading)*sign < 3.1)
                    self.assertLess(hypot(room.x-x, room.y-y), .36)
                    before = row
                self.assertGreater(sign*room.heading, 360)
                self.assertAlmostEqual(before["yaw"], -room.heading, delta=.8)

    def test_forward_uses_both_wheels_and_drift_has_no_fixed_side(self):
        turns = []
        for seed in range(128):
            room = Room(seed)
            for _ in range(100):
                self.assertTrue(room.step("forward"))
            row = room.sense()
            for value in row["counts"]:
                self.assertIs(type(value), int)
                self.assertTrue(1500 < value < 2000)
            travel = sum(row["counts"])*CM_PER_COUNT/2
            self.assertTrue(.85*travel < room.y < 1.03*travel)
            self.assertAlmostEqual(room.heading, degrees(
                (row["counts"][0]-row["counts"][1])*CM_PER_COUNT/15.5))
            turns.append(room.heading)
        self.assertGreater(sum(yaw > 0 for yaw in turns), 40)
        self.assertGreater(sum(yaw < 0 for yaw in turns), 40)
        self.assertLess(abs(mean(turns)), 2)

    def test_impact_latches_and_invalid_actions_do_not_move(self):
        room = Room(16)
        for action in (None, "reverse", "signal", "Forward", 1):
            with self.assertRaises(ValueError):
                room.step(action)
        self.assertTrue(room.step("stop"))
        self.assertEqual((room.x, room.y, room.heading, room.sense()["counts"]), (0, 0, 0, [0, 0]))
        room.rectangles = [[-50, 13, 50, 16]]
        for _ in range(10):
            if not room.step("forward"):
                break
            self.assertGreater(room.clearance(), 0)
        self.assertTrue(room.collision)
        self.assertLessEqual(room.clearance(), 0)
        pose = room.x, room.y, room.heading, room.sense()["counts"]
        for action in ("stop", "left", "right", "forward"):
            self.assertFalse(room.step(action))
            self.assertEqual((room.x, room.y, room.heading, room.sense()["counts"]), pose)
