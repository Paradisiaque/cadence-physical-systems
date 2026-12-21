"""Offline checks of the operator-managed power transition."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase,mock
import supervised as trial


class ReconnectTests(TestCase):
    def setUp(self):
        ctx=ExitStack()
        self.addCleanup(ctx.close)
        def patched(name,**kwargs):
            return ctx.enter_context(mock.patch(name,**kwargs))
        patched("builtins.print")
        patched("supervised.time.sleep")
        self.sessions=patched("supervised.XRP")
        self.before,self.after=mock.MagicMock(),mock.MagicMock()
        self.sessions.side_effect=[self.before,self.after]
        self.off=self.before.__enter__.return_value
        self.on=self.after.__enter__.return_value
        self.row=dict(left=.3,right=.4,cm=42.,powered=True,button=False)
        self.pilot=SimpleNamespace(brain=None,counts=lambda:{"stop":1},
            examples=[dict(self.row,action="forward"),dict(self.row,action="stop",cm=17.)])
        self.on.sample.return_value=self.row
        self.identify=patched("supervised.controller_identity",side_effect=["XRP1","XRP1"])
        self.setup=patched("supervised.check_support")
        self.run_trial=patched("supervised.run")
        patched("supervised.evaluate",return_value=dict(choice="forward",qualified=True))
        def reply(prompt):
            self.before.__exit__.assert_called_once()
            self.after.__enter__.assert_not_called()
            return ""
        self.confirm=patched("builtins.input",side_effect=reply)

    def test_new_handle_verifies_same_device_before_approval(self):
        trial.attended_trial(self.pilot)
        self.setup.assert_called_once_with(self.pilot,self.off)
        self.assertEqual(self.on.sample.call_count,3)
        self.run_trial.assert_called_once_with(self.pilot,self.on,first_wheel=True)
        self.after.__exit__.assert_called_once()

    def test_changed_device_blocks(self):
        self.identify.side_effect=["XRP1","XRP2"]
        with self.assertRaisesRegex(RuntimeError,"Controller"):
            trial.attended_trial(self.pilot)
        self.run_trial.assert_not_called()
        self.on.sample.assert_not_called()

    def test_interrupted_or_unsafe_readings_block(self):
        self.on.sample.side_effect=[self.row,dict(self.row,powered=False)]
        with self.assertRaises(RuntimeError):
            trial.attended_trial(self.pilot)
        self.run_trial.assert_not_called()

    def test_cancel_does_not_reconnect(self):
        self.confirm.side_effect=None
        self.confirm.return_value="FORWARD"
        with self.assertRaisesRegex(RuntimeError,"empty Return"):
            trial.attended_trial(self.pilot)
        self.run_trial.assert_not_called()
        self.after.__enter__.assert_not_called()

    def test_no_retry_after_disconnect(self):
        self.run_trial.side_effect=OSError("Device not configured")
        with self.assertRaises(OSError):
            trial.attended_trial(self.pilot)
        self.assertEqual(self.sessions.call_count,2)
        self.run_trial.assert_called_once()
