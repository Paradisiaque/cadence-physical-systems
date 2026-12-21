"""No real serial port or actuator use. All writes go to temporary storage."""
import json
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from threading import Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from time import monotonic

import numpy as np
from app import Bench,Handler,Server
from pilot import ACTIONS, ENCODER, Pilot, evaluate, allowed, features
from supervised import permit
from xrp import reading, SENSORS

POSES=[[.1,.1,40],[.8,.8,40],[.8,.1,40],[.1,.8,40],[.8,.8,20]]


def pose(i):
    return reading([*POSES[i],True,False])


class Tests(TestCase):
    def test_real_cadence_training_on_synthetic_poses(self):
        with TemporaryDirectory() as d:
            pilot=Pilot(d)
            before=pilot.brain.predict(ENCODER(POSES))
            for i,action in enumerate(ACTIONS):
                pilot.teach(pose(i),action)
            loaded=Pilot(d)
            self.assertFalse(np.array_equal(before,np.arange(5)))
            np.testing.assert_array_equal(loaded.brain.predict(ENCODER(POSES)),np.arange(5))
            for i in range(1,5):
                obs=pose(i)
                answer=evaluate(loaded.brain,obs)
                self.assertEqual(permit(loaded,obs,answer),ACTIONS[i])
                for invalid in [dict(obs,powered=False),dict(obs,button=True),dict(obs,left=.5,right=.5)]:
                    with self.assertRaises(RuntimeError):
                        permit(loaded,invalid,answer)
                with self.assertRaises(RuntimeError):
                    permit(loaded,obs,dict(answer,qualified=False))

    def test_bad_data_and_clearance(self):
        for cm in (None,1.9,65535,float('nan'),float('inf'),True):
            row=reading([.7,.1,cm,False,False])
            self.assertFalse(evaluate(None,row)['qualified'])
            self.assertFalse(allowed("stop",row))
        for cm in (2,15,25,30,31,400):
            r=reading([.1,.1,cm,False,False])
            self.assertEqual(allowed("signal",r),15<=cm<=25)
            self.assertEqual(allowed("left",r),cm>30)
        for name in ["motor","servo","defaults","drive"]:
            self.assertNotIn(name,SENSORS.replace("are_motors_powered",""))

    def test_refusal_after_success(self):
        network=mock.Mock()
        network.predict.side_effect=RuntimeError("unsettled")
        network.last_settlement=dict(qualified=True,max_residual=.001,tolerance=.003)
        self.assertIsNone(evaluate(network,pose(0))["choice"])

    def test_http_teaches_correct_frame_and_rejects_replays(self):
        with TemporaryDirectory() as d,Server(("127.0.0.1",0),Handler) as server, mock.patch("app.XRP") as fake:
            fake.return_value.__enter__.return_value.sample.return_value=dict(pose(1),powered=False)
            server.bench=Bench(d)
            server.bench.history.append((monotonic(),dict(pose(1),frame=99)))
            with self.assertRaisesRegex(ValueError,"power off"):
                server.bench.teach(99,"forward")
            server.host=f"127.0.0.1:{server.server_port}"
            server.bench.history.clear()
            worker=Thread(target=server.serve_forever,daemon=True)
            worker.start()
            url="http://"+server.host
            try:
                with urlopen(url+"/state",timeout=3) as res:
                    state=json.load(res)
                self.assertTrue(state["connected"])
                payload=json.dumps({"action":"forward","frame":state["frame"]}).encode()
                req=Request(url+"/teach",data=payload,headers={"Content-Type":"application/json"})
                with self.assertRaises(HTTPError) as denied:
                    urlopen(req,timeout=2)
                self.assertEqual(denied.exception.code,403)
                req.add_header("X-PAI-Token",state["token"])
                with urlopen(req,timeout=5) as res:
                    self.assertTrue(json.load(res)["ok"])
                with self.assertRaises(HTTPError):
                    urlopen(req,timeout=3)
                self.assertEqual(Pilot(d).counts()["forward"],1)
                server.bench.history.append((monotonic()-3,state))
                with self.assertRaises(ValueError):
                    server.bench.teach(state["frame"],"stop")
            finally:
                server.shutdown()
                worker.join()
                server.bench.close()
