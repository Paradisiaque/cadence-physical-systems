"""Test observer boundaries offline. No USB, training or access to the active lab."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, mock
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from pilot import create_brain, evaluate
import theater


class TheaterTests(TestCase):
    def setUp(self):
        self.row=dict(left=.86,right=.75,cm=34.5,powered=False,button=False)
        self.answer=evaluate(create_brain(),self.row)
        self.recent=dict(**self.row,**self.answer,connected=True,frame=912,age_ms=10,
                         token="private",taught={"forward":0},time="UTC",proximity="Far")

    def test_stationary_and_virtual(self):
        for key,n in [("course",73),("archive",180)]:
            result=json.loads(theater.study(key))
            self.assertEqual(len(result["frames"]),n)
            self.assertEqual(len(result["graph"]["edges"]),1536)
            for f in result["frames"]:
                self.assertFalse(f["powered"])
                self.assertEqual(len(f["states"]),f["steps"]+1)
                self.assertAlmostEqual(f["residuals"][-1],f["residual"],places=12)
            self.assertEqual("track" in result,key=="course")

    def test_archive_preserves_measurements_and_rejects_changed_decisions(self):
        brain = create_brain()
        row = dict(self.row, **self.answer)
        row["residual"] += 1e-15
        replay = theater.archive_packet(brain, row)
        self.assertEqual(replay["residual"], row["residual"])
        self.assertEqual(replay["settle_ms"], row["settle_ms"])
        for change in (dict(residual=row["residual"] + 1e-8), dict(choice=None),
                       dict(steps=row["steps"] + 1), dict(qualified=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                theater.archive_packet(brain, dict(row, **change))

    def test_live_and_refusal(self):
        with mock.patch("theater.read_event",return_value=None), mock.patch("theater.urlopen") as upstream, mock.patch("theater.model",return_value=(create_brain(),{})):
            for change,ok in [({},True),({"age_ms":2000},False),({"qualified":False},False),({"connected":False},False)]:
                upstream.return_value=BytesIO(json.dumps(dict(self.recent,**change)).encode())
                payload=theater.live_packet()
                self.assertEqual("frames" in payload,ok)
                self.assertNotIn("private",json.dumps(payload))
                if ok:self.assertEqual(payload['frames'][0]['frame'],912)

    def test_uses_step_decision_while_terminal_has_serial(self):
        step=dict(phase="finished",lessons=2,id="session-1",session="one",age_seconds=.4,
                  sample_age_seconds=.66,action=self.answer["choice"],row=self.row,decision=self.answer,counts=[6,3])
        with mock.patch("theater.read_event",return_value=step), mock.patch("theater.urlopen") as upstream, mock.patch("theater.model",return_value=(create_brain(),{})):
            result=theater.live_packet()
            self.assertEqual(result["frames"][0]["event"]["counts"],[6,3])
            upstream.assert_not_called()

    def test_stand_uses_separate_checkpoint_even_with_identical_counts_and_stamps(self):
        theater.model.cache_clear()
        self.addCleanup(theater.model.cache_clear)
        step=dict(lessons=0,id="session-2",row=self.row,decision=self.answer,stand=True)
        stand_dir=theater.DATA/"stand"
        with mock.patch("theater.read_event") as event, mock.patch("theater.urlopen") as upstream, \
             mock.patch.object(Path,"stat",autospec=True) as stat, mock.patch("theater.Pilot") as pilot, \
             mock.patch("theater.graph",side_effect=lambda brain: {"name":brain}), \
             mock.patch("theater.packet",return_value={}):
            stat.return_value.st_mtime_ns=100
            pilot.side_effect=[mock.Mock(examples=[],brain="floor"),mock.Mock(examples=[],brain="stand")]
            event.return_value=None
            for change,stand in [({},False),({"stand":True},True),({"stand":False},False)]:
                upstream.return_value=BytesIO(json.dumps(dict(self.recent,**change)).encode())
                result=theater.live_packet()
                self.assertIs(result["stand"],stand)
                self.assertEqual(result["graph"]["name"],"stand" if stand else "floor")
                stat.assert_called_with((stand_dir if stand else theater.DATA)/"lessons.json")
            event.return_value=step
            result=theater.live_packet()
            self.assertIs(result["stand"],True)
            self.assertEqual(result["graph"]["name"],"stand")
            stat.assert_called_with(stand_dir/"lessons.json")
            self.assertEqual(pilot.call_args_list,[mock.call(),mock.call(stand_dir)])
            self.assertEqual(upstream.call_count,3)

    def test_fixed_assets_and_film_endpoint(self):
        with TemporaryDirectory() as d, mock.patch.object(theater,"BASE",Path(d)),ThreadingHTTPServer(("127.0.0.1",0),theater.Handler) as server:
            worker=Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def check(method,path,status,origin=theater.URL,key=theater.film_key,body=b""):
                    conn=HTTPConnection("127.0.0.1",server.server_port,timeout=2)
                    try:
                        conn.request(method,path,body,{"Host":"127.0.0.1:8792","Origin":origin,"X-Film-Key":key,"Content-Type":"video/mp4"})
                        response=conn.getresponse()
                        self.assertEqual(response.status,status)
                        return json.loads(response.read())
                    finally:
                        conn.close()
                check("GET","/../supervised.py",404)
                check("GET","/live",403,origin="https://example.org")
                check("POST","/teach",403)
                check("POST","/drive",403)
                check("POST","/film",403,key="")
                check("POST","/film",400,body=b"  "*64)
                fake=b"0000ftyp"+b"1"*45
                reply=check("POST","/film",200,body=fake)
                self.assertEqual((Path(d)/"Films"/reply["file"]).read_bytes(),fake)
            finally:
                server.shutdown()
                worker.join()
