"""Cadence nursery and online learner. Offline, suitable for replay without a robot."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import math

import numpy as np
from cadence import Brain, PopulationCode

ACTIONS = ("forward", "left", "right", "stop")
CM_PER_COUNT = math.pi*6/585
TEMP = .32
NEAR = PopulationCode([(38,58)], per=14)
FLOOR = PopulationCode([(.45,.65),(.5,.7)], per=6)
YAW = PopulationCode([(-15,15)], per=8)


def digest(brain):
    return sha256(np.asarray(brain.brain.weights,dtype="<f8").tobytes()).hexdigest()


def encode(samples):
    # No target direction or world coordinates. One forward transducer plus
    # reflectance, relative yaw, spread and four local range predictions.
    a = np.asarray(samples, float)
    cm, predictions = a[:,2:3], a[:,5:]
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite observation")
    return dict(sonar=np.hstack((NEAR(cm),cm/100,a[:,4:5]/60)),
                floor=.15*FLOOR(a[:,:2]), pose=.25*YAW(a[:,3:4]),
                forecast=np.hstack((np.tanh((predictions-49)/6),
                                     1.2*np.tanh(predictions-cm))))


def nursery(seed, count):
    """Teacher demonstrations in synthetic front-only scenes. No action labels at deployment."""
    r = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(count):
        stage = i%4
        cm = r.uniform(*[(35,42),(53,95),(44,51),(44,51)][stage])
        yaw = r.uniform(-12,12)
        delta = r.uniform(.3,2.5)*(1 if stage in (0,2) else -1)
        forecast = [cm-.56,cm+delta-.25,cm-delta-.25,cm]
        # Stop near a barrier. In a narrow gap turn toward the more promising
        # bearing. When clear move ahead. Both turn directions are demonstrated.
        target = 3 if cm<=42 else (0 if cm>=53 else (1 if forecast[1]>forecast[2] else 2))
        rows.append([r.uniform(.51,.59),r.uniform(.56,.64),cm,yaw,
                     r.choice([.2,.4,32.]),*forecast])
        labels.append(target)
    return rows,np.array(labels)


class Policy:
    def __init__(self, brain):
        self.brain = brain
        self.effects = np.array([-.56,-.25,-.25,0.])
        self.bearings = {0}

    @classmethod
    def train(cls):
        b = Brain.compose(senses={"sonar":16,"floor":12,"pose":8,"forecast":8},
                          actions=4, modules=(32,24), observers=(8,), seed=12, backend="cpu",
                          teaching="normalized", learning_qualified=True, learning_surprise=False,
                          learning_nudged_steps=1024, learning_tolerance=.0003,
                          working_memory_amplitude=.03, history_amplitude=.03, recall_amplitude=.03)
        rows,y = nursery(431,64)
        # First stop and go. Then interleave turns with earlier lessons.
        turns = np.flatnonzero(np.isin(y,[1,2]))
        rows.extend([rows[i][:6]+[rows[i][7],rows[i][6],rows[i][8]] for i in turns])
        y = np.concatenate((y,3-y[turns]))
        for mask, epochs in ((y%3==0,24),(y>=0,96)):
            x = encode([v for v,m in zip(rows,mask) if m])
            for _ in range(epochs):
                report = b.lesson(x,y[mask])
                if not report["accepted"] or not report["qualified"]:
                    raise RuntimeError("Nursery lesson refused")
        b.reset()
        b = b.retune(learning=replace(b.learner.config,eta=.0001,eta_bias=.00001))
        evaluation,truth = nursery(729,160)
        out = b.predict(encode(evaluation))
        confusion = np.zeros((4,4),int)
        np.add.at(confusion,(truth,out),1)
        flip = [row[:6]+[row[7],row[6],row[8]] for row in evaluation]
        b.reset()
        swapped = b.predict(encode(flip))
        turns = np.isin(truth,[1,2])
        reversed_turns = int(np.sum(turns & (out==truth) & (swapped==(3-truth))))
        b.reset()
        return cls(b),dict(reversed_turns=reversed_turns,correct=int(np.sum(out==truth)), total=len(truth),
                           confusion=confusion.tolist(),lessons=len(y),updates=120,
                           weights=digest(b),neurons=b.describe()["layout"]["neurons"],
                           synapses=len(b.brain.weights))

    def features(self, rows, origin):
        r = rows[-1]
        yaw = r["yaw"]-origin
        near = min(s["cm"] for s in rows)
        spread = max(s["cm"] for s in rows)-near
        return [r["left"],r["right"],near,yaw,spread,*(near+self.effects).tolist()]

    def propose(self, rows, origin):
        if len(rows)!=3:
            raise ValueError("Need three readings")
        f = self.features(rows,origin)
        b = self.brain
        out = b.act(encode([f]),greedy=False,temperature=TEMP)
        s = b.last_settlement
        if (out.shape!=(1,) or not 0<=out[0]<4 or s["qualified"] is not True or
                not 0<=s["max_residual"]<=s["tolerance"]<=.0003):
            raise RuntimeError("Unqualified Cadence action")
        bg = b.basal_ganglia
        p = bg.probabilities(bg.state,temperature=TEMP)[0]
        if not np.isfinite(p).all() or not np.isclose(sum(p),1):
            raise ValueError("Invalid motor probabilities")
        return dict(choice=ACTIONS[int(out[0])],forecast=f[5:],near=f[2],
                    probabilities=p.tolist(),weights_before=digest(b),
                    residual=float(s["max_residual"]),steps=int(s["steps"]))

    def feedback(self, event, origin, done=False):
        if event["reason"] not in ("pulse","stop","hold"):
            raise ValueError("Unverified response")
        before = event["before"]
        end = event["after"] or before
        i = ACTIONS.index(event["choice"])
        near = min(before["cm"],end["cm"],event["near"])
        heading = round((end["yaw"]-origin)/1.5)
        new = heading not in self.bearings
        self.bearings.add(heading)
        progress = sum(event["counts"])*CM_PER_COUNT/2
        if event["reason"]=="hold":
            reward = -.65
        elif event["reason"]=="stop":
            reward = .3 if near<46 else -.12
        elif event["reason"]=="pulse":
            reward = min(.5,progress*.8)+.25*new-.16*max(0.,50-near)
            # A single far echo cannot rewrite a local distance estimate.
            effect = np.clip(end["cm"]-before["cm"],-2.5,2.5)
            self.effects[i] = .75*self.effects[i]+.25*effect
        else:
            raise ValueError("Unverified response")
        reward = float(np.clip(reward,-1,1))
        b = self.brain
        old = b.brain.weights.copy()
        x = encode([self.features([end],origin)])
        report = b.learn(np.array([reward]),np.array([done]),x)
        if not np.isfinite(b.brain.weights).all():
            raise ValueError("Nonfinite update")
        return dict(reward=reward, changed=int(np.count_nonzero(b.brain.weights!=old)),
                    weights_after=digest(b),td_error=float(report["td_error"]),
                    dopamine=float(report["dopamine"]),done=done,effects=self.effects.tolist())


def simulate(policy, seed, n=22):
    """Teacher-free evaluation on the calibrated two-reflector body from 004."""
    from sim_transfer import Body
    body = Body(seed)
    if seed%2:
        body.front = body.r.uniform(45,51)
    origin = body.sense()["yaw"]
    log = []
    for j in range(n):
        triple = [body.sense() for _ in range(3)]
        if min(r["cm"] for r in triple)<=40:
            break
        d = policy.propose(triple,origin)
        a = d["choice"]
        before = body.sense()
        yaw = before["yaw"]-origin
        counts,reason = [0,0],"pulse"
        if a=="stop":
            reason = "stop"
        elif ((a=="forward" and min(d["near"],before["cm"])<45) or before["cm"]<d["near"]-3
              or (yaw>12 and a!="right") or (yaw< -12 and a!="left")):
            reason = "hold"
        elif a=="forward":
            # A single observed [+12,+23] baseline. Randomize differential slip.
            counts = [12+body.r.randint(-2,5),23+body.r.randint(-5,2)]
            angle = math.radians(body.heading)
            arc = sum(counts)*CM_PER_COUNT/2
            body.x += arc*math.sin(angle)
            body.y += arc*math.cos(angle)
            body.heading += math.degrees((counts[0]-counts[1])*CM_PER_COUNT/15.5)
        else:
            counts = body.pulse(a)
        d.update(before=before,after=body.sense() if reason=="pulse" else None,
                 reason=reason,counts=counts)
        d.update(policy.feedback(d,origin,j==n-1))
        log.append(d)
    return log


if __name__=="__main__":
    from copy import deepcopy
    p,report = Policy.train()
    print(report)
    for seed in range(880,884):
        log = simulate(deepcopy(p),seed)
        print(seed,Counter(d['choice'] for d in log),log[0]['probabilities'],
              [d['changed'] for d in log[:3]],Counter(d['reason'] for d in log))
