"""Public timeline integrity, physical response checks and visual reproducibility."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

import project
import replay
from reproduce import check_trace

ROOT = Path(__file__).resolve().parent


class TraceTests(TestCase):
    def setUp(self):
        self.t = json.loads((ROOT/"trace.json").read_text())

    def test_archive(self):
        manifest = json.loads((ROOT/"manifest.json").read_text())
        exposed = [p for p in ROOT.iterdir() if p.is_file() and p.name not in ("manifest.json",".DS_Store")]
        self.assertEqual({p.name:sha256(p.read_bytes()).hexdigest() for p in exposed}, manifest)
        check_trace(self.t)

    def test_sequence(self):
        for key,value in (("seq",16),("counts",[0,0]),("weights_before","changed"),("drive_ms",150)):
            copy = deepcopy(self.t)
            copy["decisions"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_trace(copy)

    def test_invalid_readings(self):
        for key,value in (("cm",40),("powered",False),("button",True),("yaw",-28)):
            copy = deepcopy(self.t)
            copy["polls"][26][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_trace(copy)

    def test_visuals(self):
        self.assertEqual(project.render(self.t),(ROOT/"projection.svg").read_text())
        self.assertEqual(replay.render(self.t,json.loads((ROOT/"activity.json").read_text())),(ROOT/"replay.html").read_text())
        self.assertIn("56.48 cm",project.render(self.t))

    def test_check_last_packet_and_intermediate_stop(self):
        self.assertEqual(self.t["polls"][-1]["counts"],[332,267])
        self.assertEqual(sum(d["drive_ms"] for d in self.t["decisions"]),1724)
        self.assertEqual(self.t["decisions"][1]["reason"],"stop")
        self.assertTrue(self.t["decisions"][-1]["done"])
