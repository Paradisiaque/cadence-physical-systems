"""Reproduce pass and refusal from recorded frames in a temporary directory."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase, mock

from distance_preflight import check_setup
from floor_history import _read, _digest
from pilot import DATA


class DistanceSetupTests(TestCase):
    def setUp(self):
        if not (DATA/"floor/trial-001.json").is_file():
            raise SkipTest("Needs the local floor experiment and its recorded test.")
        self.data = copytree(DATA,Path(self.enterContext(TemporaryDirectory()))/"data")
        root = self.data/"floor"
        for name in ("approvals","steps","movements"):
            path = root/f"{name}.jsonl"
            path.write_text(path.read_text().splitlines()[0]+"\n")
        original = _read(root/"trial-001.json")
        self.source = root/"rehearsals"/_read(root/original["preflight_file"])["preflight"]
        self.dest = root/("preflight-"+self.source.name)
        self.dest.unlink()
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.capture = self.enterContext(mock.patch("distance_preflight.capture",return_value=(self.source,None)))

    def test_pass_saves_the_verified_batch_and_settings(self):
        self.assertEqual(check_setup(self.data),self.dest)
        self.capture.assert_called_once_with("forward",self.data)
        plan = _read(self.dest)
        self.assertEqual(plan["preflight_sha256"],_digest(self.source))
        self.assertTrue(plan["check"]["passed"])
        self.assertEqual(plan["target_mm"],50)
        self.assertEqual(plan["max_duration_ms"],800)
        self.assertEqual(plan["attempts"],1)

    def test_outside_surface_does_not_save_approval(self):
        batch = _read(self.source)
        for row in batch["readings"]:
            row["right"] = .572
        import json
        self.source.write_text(json.dumps(batch))
        with self.assertRaisesRegex(ValueError,"Need 20 matches"):
            check_setup(self.data)
        self.assertIn("OUTSIDE",self.output.getvalue())
        self.assertFalse(self.dest.exists())
