"""Collect a finite USB observation run, with no actuator commands."""

import csv
from datetime import UTC, datetime
from statistics import median
from time import sleep

from .pilot import DATA, Pilot, evaluate
from .xrp import XRP


def observe(n=60):
    pilot = Pilot()
    DATA.mkdir(exist_ok=True)
    path = DATA / datetime.now().strftime("usb-%Y%m%d-%H%M%S.csv")
    rows = []
    with XRP() as robot, path.open("x", newline="") as out:
        print(robot.machine, robot.name, "XRPLib", robot.library)
        for i in range(n):
            sample = robot.sample()
            if sample["powered"]:
                raise RuntimeError("Turn motor power off before capture.")
            row = {
                "time": datetime.now(UTC).isoformat(),
                **sample,
                **evaluate(pilot.brain, sample),
            }
            if not rows:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            sleep(0.105)
    qualified = [r for r in rows if r["qualified"]]
    print(
        f"{len(qualified)}/{len(rows)} qualified · {sum(r['powered'] for r in rows)} powered · outputs disabled"
    )
    for key in ("left", "right", "cm", "steps", "residual", "settle_ms"):
        seq = [r[key] for r in qualified]
        if seq:
            print(key, "min/median/max", min(seq), median(seq), max(seq))
    print(path)


if __name__ == "__main__":
    observe()
