"""Collect a finite observation run, with no actuator commands."""
import csv
from datetime import datetime, timezone
from statistics import median
from time import sleep
from pilot import Pilot, DATA, evaluate
from xrp import XRP
from cadence_xrp.hardware import reserve


def observe(n=60):
    pilot=Pilot()
    rows=[]
    with reserve(DATA), XRP() as robot:
        path=DATA/datetime.now().strftime(robot.transport+"-%Y%m%d-%H%M%S.csv")
        return record(robot,path,n,pilot,rows)


def record(robot,path,n,pilot,rows):
    with path.open("x",newline="") as out:
        print(robot.machine,robot.transport_note,"XRPLib",robot.library)
        for i in range(n):
            sample=robot.sample()
            row={"time":datetime.now(timezone.utc).isoformat(),**sample,**evaluate(pilot.brain,sample)}
            if not rows:
                writer=csv.DictWriter(out,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            sleep(.105)
    qualified=[r for r in rows if r["qualified"]]
    print(f"{len(qualified)}/{len(rows)} qualified · {sum(r['powered'] for r in rows)} powered · outputs disabled")
    for key in ("left","right","cm","steps","residual","settle_ms"):
        seq=[r[key] for r in qualified]
        if seq:print(key,"min/median/max",min(seq),median(seq),max(seq))
    print(path)


if __name__=="__main__":
    observe()
