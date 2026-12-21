"""Synthetic observations and temporary Cadence checkpoints only."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from cadence_xrp.spatial import SpatialBrain, encode, weights


def reading(cm=None, yaw=0., counts=(0, 0)):
    return dict(left=.51, right=.57, cm=cm, yaw=yaw, counts=counts)


def side_history(model, sign):
    """Look 60 degrees to one side, then return to the same front reading."""
    for angle, cm in [(0, None), (30, None), (60, 48), (30, None), (0, None), (0, 72)]:
        features = model.observe(reading(cm, yaw=sign*angle))
    return features


class SpatialTests(TestCase):
    def setUp(self):
        self.model = SpatialBrain()

    def test_cumulative_counts_relative_yaw_and_arc_pose(self):
        m = self.model
        counts = [315, -27]
        m.observe(reading(yaw=730, counts=counts))
        self.assertEqual(m.pose, [0, 0, 0])
        counts[0] += 585
        counts[1] += 585
        m.observe(reading(yaw=730, counts=counts))
        np.testing.assert_allclose(m.pose, [0, 6*math.pi, 0], atol=1e-10)
        counts[0] += 252
        features = m.observe(reading(yaw=700, counts=counts))
        angle = math.radians(30)
        radius = (252*6*math.pi/585/2)/angle
        expected = [radius*(1-math.cos(angle)), 6*math.pi+radius*math.sin(angle), 30]
        np.testing.assert_allclose(m.pose, expected, atol=1e-10)
        self.assertEqual(features[4], 1)
        reverse_turn = m.observe(reading(yaw=701.5, counts=counts))
        self.assertEqual(reverse_turn[4], -.5)
        np.testing.assert_allclose(m.pose[:2], expected[:2], atol=1e-10)

    def test_separated_echoes_survive_missing_and_repeated_observations(self):
        m = self.model
        m.observe(reading(56))
        m.observe(reading(96))
        for _ in range(10):
            no_echo = m.observe(reading())
            self.assertEqual(no_echo[:2], [0., 0.])
        m.observe(reading(56))
        np.testing.assert_allclose(m.hits(), [[0, 56], [0, 96]], atol=1e-8)
        m.observe(reading(yaw=-30))
        # The world points stay put. The closer one now appears on the left.
        np.testing.assert_allclose(m.hits(), [[0, 56], [0, 96]], atol=1e-8)
        self.assertEqual(np.flatnonzero(m.sectors()).tolist(), [0])
        self.assertAlmostEqual(m.sectors()[0], (90-56)/65)

    def test_identical_front_and_motion_opposite_independent_memories(self):
        left, right = self.model, SpatialBrain()
        a = side_history(left, 1)
        b = side_history(right, -1)
        self.assertEqual(left.pose, right.pose)
        self.assertEqual(a[:5], b[:5])
        self.assertEqual(a[:5], [72, 1., .51, .57, 0.])
        self.assertEqual(np.flatnonzero(a[5:]).tolist(), [1])
        self.assertEqual(np.flatnonzero(b[5:]).tolist(), [5])
        np.testing.assert_allclose(a[5:9], b[9:])
        encoded = encode([a, b])
        for key in ("range", "floor", "motion"):
            np.testing.assert_array_equal(encoded[key][0], encoded[key][1])
        np.testing.assert_allclose(encoded["echo_memory"][:,:8],.30*np.array([a[5:],b[5:]]))
        np.testing.assert_allclose(encoded["echo_memory"][0,8::2],encoded["echo_memory"][1,9::2])
        self.assertGreater(encoded["echo_memory"][0,8],encoded["echo_memory"][0,9])
        left.reset()
        np.testing.assert_allclose(right.sectors(), b[5:])

    def test_explicit_forget_keeps_pose_and_current_hit_then_reset_clears_episode(self):
        m = self.model
        side_history(m, 1)
        self.assertTrue(m.sectors().any())
        m.observe(reading(64, yaw=-12, counts=[100, 100]), forget=True)
        expected_pose = m.pose.copy()
        self.assertGreater(expected_pose[1], 0)
        self.assertEqual(expected_pose[2], 12)
        self.assertTrue(len(m.hits()))
        self.assertTrue(np.all(m.hits()[:, 0] > 0))
        m.observe(reading(None, yaw=-12, counts=[100, 100]), forget=True)
        self.assertEqual(m.pose, expected_pose)
        self.assertEqual(m.hits().shape, (0, 2))
        m.observe(reading(64, yaw=-12, counts=[100, 100]))
        m.reset()
        self.assertEqual(m.pose, [0, 0, 0])
        self.assertIsNone(m.previous)
        self.assertIsNone(m.origin)
        self.assertEqual(m.hits().shape, (0, 2))
        self.assertFalse(m.sectors().any())
        with self.assertRaises(RuntimeError):
            m.decide()

    def test_outside_world_is_counted_and_does_not_clamp_to_map_edge(self):
        m = self.model
        for i in range(4):
            m.observe(reading(counts=[585*i]*2))
        m.observe(reading(200, counts=[585*4]*2))
        self.assertEqual(m.outside, 1)
        self.assertFalse(len(m.hits()))
        m.reset()
        self.assertEqual(m.outside, 0)

    def test_invalid_readings_and_pose_jumps_cannot_reuse_a_decision(self):
        m = self.model
        for overrides in [dict(cm=0), dict(cm=201), dict(cm=-1), dict(cm=True),
                          dict(cm=math.nan), dict(left=math.inf), dict(right=-.01),
                          dict(right=1.01), dict(left=False), dict(yaw=None), dict(yaw=math.nan),
                          dict(counts=[1]), dict(counts=[1, 2, 3]), dict(counts=[False, 0]),
                          dict(counts=[2., 2]), dict(counts=[601, 0]), dict(yaw=-40.1)]:
            with self.subTest(overrides=overrides):
                m.observe(reading(56))
                original = m.hits().copy()
                with self.assertRaises(ValueError):
                    m.observe(dict(reading(96), **overrides))
                with self.assertRaises(RuntimeError):
                    m.decide()
                self.assertEqual(m.pose, [0, 0, 0])
                np.testing.assert_array_equal(m.hits(), original)
        for row in [{}, reading(40, counts=None), reading(20, counts=False)]:
            m.observe(reading(56))
            with self.assertRaises((KeyError, TypeError, ValueError)):
                m.observe(row)
            with self.assertRaises(RuntimeError):
                m.decide()

    def test_empty_trained_transfer_only_and_identical_post_load_decision(self):
        m = self.model
        with TemporaryDirectory() as folder:
            path = Path(folder)/"transfer.npz"
            with self.assertRaises(ValueError):
                m.save_for_transfer(path)
            m.brain.save(path)
            with self.assertRaises(ValueError):
                SpatialBrain.load(path)
            a = side_history(m, 1)
            m.reset()
            b = side_history(m, -1)
            for _ in range(3):
                report = m.brain.lesson(encode([a, b]), np.array([2, 1]))
                self.assertTrue(report["qualified"] and report["accepted"])
            with self.assertRaises(ValueError):
                m.save_for_transfer(path)
            # Even a direct Brain.save must not smuggle simulated echoes into a new episode.
            m.brain.save(path)
            with self.assertRaises(ValueError):
                SpatialBrain.load(path)
            m.reset()
            m.observe(reading())
            with self.assertRaises(ValueError):
                m.save_for_transfer(path)
            m.reset()
            restored = SpatialBrain.load(m.save_for_transfer(path))
            self.assertEqual(weights(restored.brain), weights(m.brain))
            self.assertEqual(restored.brain.learner.updates, 3)
            self.assertEqual(restored.pose, [0, 0, 0])
            self.assertFalse(restored.brain.space.observation().any())
            with self.assertRaises(RuntimeError):
                restored.decide()
            np.testing.assert_allclose(side_history(restored, 1), side_history(m, 1))
            self.assertEqual(restored.decide(), m.decide())
