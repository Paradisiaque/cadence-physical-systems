"""Command-line access. Only the explicit trial command can request motion."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .network import OUTPUTS, XRPBrain
from .offline import demo, replay


def _show(result):
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Cadence XRP on the host computer")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Lab data root with motion.lock")
    parser.add_argument("--transport", choices=("auto","usb","ble"), help="Default: Bluetooth first, USB backup")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bind", help="Identify this XRP via USB and verify the same controller via Bluetooth")
    synthetic = commands.add_parser("demo", help="Run a synthetic five-action test offline")
    check = commands.add_parser("replay", help="Refit and test existing power-off recordings offline")
    check.add_argument("profile", type=Path, help="Folder with lessons.json and motion-prep/")
    for offline in (synthetic, check):
        offline.add_argument("--export", type=Path, help="New folder for an offline checkpoint and report")
    sense = commands.add_parser("sense", help="Read sonar and reflectance only, including on battery")
    observe = commands.add_parser("observe", help="Read full telemetry with motor power OFF")
    for reader in (sense,observe):
        reader.add_argument("--frames", type=int, default=10)
        reader.add_argument("--checkpoint", type=Path, help="Preview a saved model, no physical outputs")
    label = commands.add_parser("teach", help="Capture a new power-off demonstration")
    label.add_argument("action", choices=OUTPUTS)
    commands.add_parser("trial", help="Attended raised bench only. May move wheels or arm once")
    args = parser.parse_args()
    if args.command in ("demo", "replay"):
        model, report = demo() if args.command == "demo" else replay(args.profile)
        _show(report)
        if args.export:
            args.export.mkdir(parents=True, exist_ok=False)
            model.save(args.export/"brain.npz")
            (args.export/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        if any(c["matched"] != c["frames"] for c in report.get("checks", {}).values()):
            raise SystemExit("Replay mismatch.")
        return

    from .connection import settings
    with settings(data=args.data, mode=args.transport):
        _hardware(args)


def _hardware(args):
    from .connection import bind
    from .hardware import power_off, sensors
    from .trial import _records, teach, trial
    if args.command != "sense":
        print("Motor power OFF. Leave the XRP level and still for setup.", flush=True)
    try:
        if args.command == "bind":
            _show(dict(transport="ble", reading=bind(args.data)))
        elif args.command == "teach":
            _show(teach(args.action, args.data))
        elif args.command in ("sense", "observe"):
            if args.frames < 1:
                raise ValueError("--frames must be positive")
            if args.checkpoint:
                brain = XRPBrain.load(args.checkpoint)
                brain.reset()
            else:
                examples = _records(args.data)
                brain = XRPBrain.fit(examples) if examples else None
            reader = sensors if args.command == "sense" else power_off
            with reader(args.data) as sample:
                for _ in range(args.frames):
                    row = sample()
                    proposal = asdict(brain.observe(row)) if brain else None
                    _show(dict(row, transport=sample.transport, transport_note=sample.transport_note, proposal=proposal))
        elif args.command == "trial":
            _show(trial(args.data))
    except (Exception, KeyboardInterrupt) as exc:
        raise SystemExit(f"Switch motor power OFF. Session ended. {exc}") from exc


if __name__ == "__main__":
    main()
