"""No hardware access. Exercise host matching and the board's pre-output checks."""

from itertools import product
from types import SimpleNamespace
from unittest import TestCase

from pose_guard import bounds_for, matching_actions
from supervised import permit
from test_step import Rig


def pose(action="forward", left=.3, right=.4, cm=40):
    return dict(action=action, left=left, right=right, cm=cm, powered=True, button=False)


class PoseGuardTests(TestCase):
    def test_raw_range_does_not_saturate_at_sixty(self):
        examples = [pose(cm=60), pose("stop", left=.1, cm=60)]
        pilot = SimpleNamespace(examples=examples, counts=lambda: {"stop":1})
        answer = dict(qualified=True, choice="forward")
        self.assertEqual(permit(pilot, pose(cm=65), answer), "forward")
        for distance in (66.1, 150, 400):
            self.assertEqual(matching_actions(examples, pose(cm=distance)), set())
            with self.assertRaises(RuntimeError):
                permit(pilot, pose(cm=distance), answer)

    def test_bounds_exclude_all_conflicts_including_stop(self):
        examples = [pose(), pose(left=.28), pose("stop", left=.39),
                    pose("left", right=.31), pose("right", cm=47)]
        box = bounds_for(examples, pose(), "forward")
        self.assertLess(box[1], .31)
        self.assertGreater(box[2], .39)
        self.assertLess(box[5], 41)
        for left,right,cm in product(box[:2],box[2:4],box[4:]):
            row = pose(left=left, right=right, cm=cm)
            self.assertEqual(matching_actions(examples, row), {"forward"})
        conflict = pose(left=.32)
        self.assertEqual(matching_actions(examples, conflict), {"forward","stop"})
        with self.assertRaises(RuntimeError):
            bounds_for(examples, conflict, "forward")

    def test_board_fails_closed_on_competing_label_or_loss_of_match(self):
        for action, cm in [("forward",40), ("left",40), ("right",40), ("signal",20)]:
            examples = [pose(action, cm=cm), pose("stop", left=.39, cm=cm)]
            box = bounds_for(examples, examples[0], action)
            # Each change is under .10. The first enters the competing
            # neighborhood. The second leaves the approved neighborhood.
            for new_left in (.32, .21):
                rig = Rig(cm)
                rig.arm()
                rig.sample.return_value = [new_left,.4,cm,True,False]
                with self.assertRaisesRegex(RuntimeError,"demonstration"):
                    rig.step(action, bounds=box)
                rig.no_outputs()
                self.assertIsNone(rig.env["armed_time"])

    def test_board_rejects_outside_prior_and_malformed_bounds(self):
        box = bounds_for([pose()], pose(), "forward")
        for bad in [(), box[:-1], (0,1,*box[2:]), (float("nan"),*box[1:]),
                    (.31,.30,*box[2:]), (*box[:4],29,49), ("0",*box[1:])]:
            rig = Rig(40)
            rig.arm()
            with self.assertRaisesRegex(RuntimeError,"demonstration"):
                rig.step(bounds=bad)
            rig.no_outputs()
        rig = Rig(40)
        rig.arm()
        with self.assertRaisesRegex(RuntimeError,"demonstration"):
            rig.step(prior=[.39,.4,40], bounds=box)
        rig.no_outputs()

    def test_matching_box_accepts_small_change_and_preserves_one_shot(self):
        row = pose()
        box = bounds_for([row, pose("stop", left=.39)], row, "forward")
        rig = Rig(40)
        rig.arm()
        rig.sample.return_value=[.305,.39,40.5,True,False]
        rig.step(bounds=box)
        rig.stopped()
        with self.assertRaises(RuntimeError):
            rig.step(bounds=box)
