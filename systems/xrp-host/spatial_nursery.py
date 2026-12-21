"""Offline Cadence spatial nursery. The teacher sees only the learner's sensor features."""
from collections import Counter
from dataclasses import replace
from math import hypot
from random import Random

import numpy as np
from cadence_xrp.spatial import ACTIONS, SpatialBrain, encode, weights
from spatial_room import Room

PULSES = 6
HORIZON = 144


def teacher(f):
    cm,valid,_,_,turn,*sectors = f
    if not valid or cm<=40:
        return "stop"
    left,right = max(sectors[:4]),max(sectors[4:])
    if cm>=58:
        if max(sectors[0],sectors[4])<.42:
            return "forward"
        left,right = sectors[0],sectors[4]
    if abs(left-right)<.08:
        return "left" if turn<-.35 else "right"
    return "left" if right>left else "right"


def packet(cm,heading=0,floor=(.55,.60)):
    return dict(cm=cm,yaw=-heading,counts=[0,0],left=floor[0],right=floor[1],
                powered=True,button=False)


def glance(p, side, angle, distance, front, floor, blank, forget=False):
    """Sensor-only bench. Identical start and end pose, controlled past sweep."""
    p.reset()
    p.observe(packet(None,0,floor))
    n = 1+int(angle/30)
    for step in range(1,n+1):
        p.observe(packet(distance if step==n else None,side*angle*step/n,floor))
    for step in range(n-1,-1,-1):
        p.observe(packet(None,side*angle*step/n,floor))
    for _ in range(blank):
        p.brain.space.moment()
    return p.observe(packet(front,0,floor),forget=forget)


def lessons(p):
    rng = Random(4317)
    core, turns = [], []
    for j in range(48):
        p.reset()
        cm = None if j%8==0 else (rng.uniform(18,37) if j%2==0 else rng.uniform(60,190))
        f = p.observe(packet(cm,0,(rng.uniform(.49,.59),rng.uniform(.54,.64))))
        core.append((f,teacher(f)))
    # Match each turn with its reflected history, holding the final observation fixed.
    for j in range(32):
        angle,distance = rng.uniform(29,125),rng.uniform(26,68)
        front = rng.uniform(40,56)
        floor = (rng.uniform(.49,.59),rng.uniform(.54,.64))
        for side in (-1,1):
            f = glance(p,side,angle,distance,front,floor,j%4)
            turns.append((f,teacher(f)))
    for j in range(12):
        p.reset()
        f = p.observe(packet(rng.uniform(41,55)))
        turns.append((f,teacher(f)))
    # A long echo beyond a recently observed corner can arrive before
    # the wheels have turned far enough to clear the corner.
    for j in range(16):
        angle,distance = rng.uniform(18,37),rng.uniform(27,53)
        front = rng.uniform(68,162)
        for side in (-1,1):
            f = glance(p,side,angle,distance,front,(.55,.60),1)
            turns.append((f,teacher(f)))
    # Dropouts near a known obstacle must still be labelled stop.
    for j in range(24):
        f = glance(p,(-1)**j,55,39,(None if j%4==0 else rng.uniform(26,37))
                   if j%2==0 else rng.uniform(64,144),(.55,.60),0)
        core.append((f,teacher(f)))
    # No view and close-range returns with multiple remembered side echoes.
    # Use an independent stream so the mirrored lessons stay unchanged.
    rng = Random(902)
    for i in range(34):
        p.reset()
        p.observe(packet(82))
        for heading in (-30,-60,-90,-60,-30,0,30,60,90,60,30):
            p.observe(packet(rng.uniform(22,110) if rng.random()<.6 else None,heading))
        f = p.observe(packet(None if i%3==0 else rng.uniform(19,40),0))
        core.append((f,teacher(f)))
    return core,turns


def instruct(p,pairs,epochs):
    x = encode([f for f,a in pairs])
    y = np.array([ACTIONS.index(a) for f,a in pairs])
    counts = np.bincount(y,minlength=4)
    weight = len(y)/(np.count_nonzero(counts)*counts[y])
    for _ in range(epochs):
        r = p.brain.lesson(x,y,weights=weight)
        if not r["qualified"] or not r["accepted"]:
            raise RuntimeError("Cadence refused a teacher update")
    return int(sum(p.brain.predict(x)==y))


def simulate(p,seed,*,forget=False,collect=None,record=False,horizon=HORIZON,rule=False,pulses=PULSES):
    p.reset()
    room = Room(seed)
    trace = dict(seed=seed,rectangles=room.rectangles,frames=[])
    travel = 0.
    smallest = room.clearance()
    counts = Counter()
    visited = set()
    pose_error = 0.
    faults = 0
    close_votes = 0
    for _ in range(horizon):
        polls = [room.sense() for __ in range(3)]
        row = polls[-1]
        row["cm"] = min((r["cm"] for r in polls if r["cm"] is not None),default=None)
        f = p.observe(row,forget=forget)
        if rule:
            a = ("stop" if f[0]<=40 else "right" if f[0]<58 else "forward")
        else:
            try:
                a = p.decide()
            except RuntimeError:
                faults += 1
                break
        # Annotation only. The teacher cannot replace any chosen action.
        if collect is not None:
            collect.append((f,teacher(f),a))
        counts[a] += 1
        close_votes += int((not f[1] or f[0]<=40) and a!="stop")
        visited.add((int(room.x//15),int(room.y//15)))
        pose_error = hypot(p.x-room.x,p.y-room.y)
        if record:
            trace["frames"].append(dict(x=room.x,y=room.y,heading=room.heading,
                    pose=p.pose,cm=row["cm"],action=a,hits=p.hits().tolist(),clearance=room.clearance()))
        if a=="stop":
            break
        for __ in range(pulses):
            x,y = room.x,room.y
            room.step(a)
            travel += hypot(room.x-x,room.y-y)
            smallest = min(smallest,room.clearance())
            if room.collision:
                break
        if room.collision:
            break
    stats = dict(seed=seed,actions=dict(counts),decisions=sum(counts.values()),
                 distance_cm=round(travel,2),visited=len(visited),min_gap_cm=round(smallest,2),
                 last_sensed_pose_error_cm=round(pose_error,2),collision=room.collision,refusals=faults,near_nonstop=close_votes,
                 outside=p.outside)
    return stats,trace


def train():
    p = SpatialBrain()
    core,turns = lessons(p)
    p.reset()
    score1 = instruct(p,core+turns,12)
    score2 = instruct(p,core+turns,108)
    data = []
    for seed in range(700,706):
        simulate(p,seed,collect=data,horizon=64)
    p.reset()
    # Replay both the original demonstrations and a bounded, deterministic
    # sample of the situations the policy actually reached in the nursery.
    rng = Random(931)
    rng.shuffle(data)
    extra = []
    for a in ACTIONS:
        group = sorted([(f,y,z) for f,y,z in data if y==a],key=lambda item:item[1]==item[2])
        extra.extend((f,y) for f,y,z in group[:20])
    p.brain.retune(learning=replace(p.brain.learner.config,eta=.0003,eta_bias=.00003))
    score3 = instruct(p,core+turns+extra,24)
    p.reset()
    return p,dict(first=[score1,len(core+turns)],mixed=[score2,len(core+turns)],
                  reached=len(data),disagreements=sum(y!=a for _,y,a in data),
                  replayed=len(extra),final=[score3,len(core+turns+extra)],
                  weights=weights(p.brain))


def recall(p,seed=718,tests=16):
    r = Random(seed)
    good,empty = 0,0
    for j in range(tests):
        params = (r.uniform(30,120),r.uniform(28,64),r.uniform(41,55),
                  (r.uniform(.49,.59),r.uniform(.54,.64)),20)
        for side in (-1,1):
            target = "left" if side>0 else "right"
            glance(p,side,*params)
            good += p.decide()==target
            glance(p,side,*params,forget=True)
            empty += p.decide()==target
    return dict(memorized=good,cleared=empty,tests=2*tests)


if __name__=="__main__":
    p,r = train()
    print(r,flush=True)
    print(recall(p),flush=True)
    for i in range(710,714):
        print(simulate(p,i)[0],flush=True)
