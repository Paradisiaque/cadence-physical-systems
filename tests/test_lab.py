"""No real serial port or actuator use. All writes go to temporary storage."""

import json
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from unittest import TestCase, mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from systems.xrp.app import Bench, Handler, Server
from systems.xrp.pilot import ACTIONS, ENCODER, Pilot, allowed, evaluate
from systems.xrp.xrp import SENSORS, reading

POSES = [[0.1, 0.1, 40], [0.8, 0.8, 40], [0.8, 0.1, 40], [0.1, 0.8, 40], [0.8, 0.8, 20]]


def pose(i):
    return reading([*POSES[i], True, False])


class Tests(TestCase):
    def test_real_cadence_training_on_synthetic_poses(self):
        with TemporaryDirectory() as d:
            pilot = Pilot(d)
            before = pilot.brain.predict(ENCODER(POSES))
            for i, action in enumerate(ACTIONS):
                pilot.teach(pose(i), action)
            loaded = Pilot(d)
            self.assertFalse(np.array_equal(before, np.arange(5)))
            np.testing.assert_array_equal(
                loaded.brain.predict(ENCODER(POSES)), np.arange(5)
            )
            for i in range(1, 5):
                obs = pose(i)
                answer = evaluate(loaded.brain, obs)
                self.assertTrue(answer["qualified"])
                self.assertEqual(answer["choice"], ACTIONS[i])

    def test_bad_data_and_clearance(self):
        for cm in (None, 1.9, 65535, float("nan"), float("inf"), True):
            row = reading([0.7, 0.1, cm, False, False])
            self.assertFalse(evaluate(None, row)["qualified"])
            self.assertFalse(allowed("stop", row))
        for cm in (2, 15, 25, 30, 31, 400):
            r = reading([0.1, 0.1, cm, False, False])
            self.assertEqual(allowed("signal", r), 15 <= cm <= 25)
            self.assertEqual(allowed("left", r), cm > 30)
        for name in ["motor", "servo", "defaults", "drive"]:
            self.assertNotIn(name, SENSORS.replace("are_motors_powered", ""))

    def test_refusal_after_success(self):
        network = mock.Mock()
        network.predict.side_effect = RuntimeError("unsettled")
        network.last_settlement = {
            "qualified": True,
            "max_residual": 0.001,
            "tolerance": 0.003,
        }
        self.assertIsNone(evaluate(network, pose(0))["choice"])

    def test_http_teaches_correct_frame_and_rejects_replays(self):
        with (
            TemporaryDirectory() as d,
            Server(("127.0.0.1", 0), Handler) as server,
            mock.patch("systems.xrp.app.XRP") as fake,
        ):
            fake.return_value.__enter__.return_value.sample.return_value = dict(
                pose(1), powered=False
            )
            server.bench = Bench(d)
            server.bench.history.append((monotonic(), dict(pose(1), frame=99)))
            with self.assertRaisesRegex(ValueError, "power off"):
                server.bench.teach(99, "forward")
            server.host = f"127.0.0.1:{server.server_port}"
            server.bench.history.clear()
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            url = "http://" + server.host
            try:
                with urlopen(url + "/state", timeout=3) as res:
                    state = json.load(res)
                self.assertTrue(state["connected"])
                payload = json.dumps(
                    {"action": "forward", "frame": state["frame"]}
                ).encode()
                req = Request(
                    url + "/teach",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(HTTPError) as denied:
                    urlopen(req, timeout=2)
                self.assertEqual(denied.exception.code, 403)
                req.add_header("X-PAI-Token", state["token"])
                with urlopen(req, timeout=5) as res:
                    self.assertTrue(json.load(res)["ok"])
                with self.assertRaises(HTTPError):
                    urlopen(req, timeout=3)
                self.assertEqual(Pilot(d).counts()["forward"], 1)
                server.bench.history.append((monotonic() - 3, state))
                with self.assertRaises(ValueError):
                    server.bench.teach(state["frame"], "stop")
            finally:
                server.shutdown()
                worker.join()
                server.bench.close()
