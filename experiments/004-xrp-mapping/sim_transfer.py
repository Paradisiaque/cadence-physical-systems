"""Fit and evaluate a Cadence turning policy and yaw predictor in a pulse-scale XRP simulator.

All episodes here are synthetic. The five observed turns calibrate the body.
There is no radio, USB or actuator interface in this module.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from math import radians, degrees, sin, cos
from pathlib import Path
from random import Random
import sys

import numpy as np
from cadence import Brain

_EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_EXPERIMENTS / "002-xrp-steering"), str(_EXPERIMENTS / "003-xrp-learning")]

from steering import Steering, _encode, _lessons
from steering_study import study
from survey_map import SurveyMap, CM_PER_COUNT
from survey_plan import goal
from yaw_study import YawStudy, _digest

# (active encoder counts, absolute IMU yaw in degrees) from 002 and 003.
RESPONSES = {"left": [(16,1.26470),(18,1.2617547),(19,2.4307203)],
             "right": [(17,1.47438),(13,1.0684376)]}
SLOTS = {"left":[0,1,0], "right":[1,0,0]}
TRAIN = tuple(range(100,124))
TEST = tuple(range(950,962))


class Body:
    """Local forward fan. A short front segment and a farther wall can both reflect."""
    def __init__(self,seed):
        self.r = r = Random(seed)
        self.x = self.y = self.heading = self.bias = 0.
        self.front = r.uniform(55,72)
        self.back = r.uniform(81,96)
        self.offset = r.uniform(-11,11)
        self.half_width = r.uniform(4,14)
        self.floor = (r.uniform(.49,.57),r.uniform(.54,.62))
        self.drift = r.uniform(-.025,.025)

    def sense(self):
        # Approximate cone using rays at -9, -6, ... +9 degrees. The farther
        # return is possible when an outer ray misses the short segment.
        near, far = [], []
        for i in range(-9,10,3):
            a = radians(self.heading+i)
            hit = (self.front-self.y)/cos(a)
            if abs(self.x+hit*sin(a)-self.offset) <= self.half_width:
                near.append(hit)
            else:
                far.append((self.back-self.y)/cos(a))
        values = near if near and (not far or self.r.random() > .08) else far
        self.bias += self.drift*.35
        return dict(cm=min(values)+self.r.uniform(-.14,.14),yaw=-self.heading+self.bias,
                    left=self.floor[0]+self.r.uniform(-.004,.004),
                    right=self.floor[1]+self.r.uniform(-.004,.004),powered=True,button=False)

    def pulse(self, action):
        # One wheel is stationary. Draw a measured response, perturb counts
        # and vary the turn efficiency relative to ideal differential drive.
        count, measured = self.r.choice(RESPONSES[action])
        n = count+self.r.randint(-2,2)
        ratio = measured / degrees(count*CM_PER_COUNT/15.5)
        delta = degrees(n*CM_PER_COUNT/15.5)*ratio*self.r.uniform(.90,1.10)
        if action == "left":
            delta = -delta
        half = radians(delta/2)
        arc = n*CM_PER_COUNT*.5*self.r.uniform(.88,1.02)
        chord = arc*sin(half)/half
        self.x += chord*sin(radians(self.heading)+half)
        self.y += chord*cos(radians(self.heading)+half)
        self.heading += delta
        return [n*bit for bit in SLOTS[action][:2]]


def episode(seed, policy=None, yaw=None):
    body, survey = Body(seed), SurveyMap()
    events = []
    for step in range(12):
        readings = []
        for i in range(12):
            row = body.sense()
            readings.append(row["cm"])
            survey.observe(row["yaw"],row["cm"])
        error,why = goal(survey.packet(),row)
        if error is None or abs(error)<5:
            raise ValueError(why)
        expected = "left" if error < 0 else "right"
        choice = expected
        if policy:
            vote = policy.decide(row,error)
            if not vote["qualified"] or vote["choice"] != expected or vote["slots"] != SLOTS[expected]:
                raise ValueError("Incorrect held-out wheel vote.")
            choice = vote["choice"]
        event = dict(seed=seed,step=step,row=row,error_deg=error,choice=choice,
                     slots=SLOTS[choice],recent_cm=readings[-6:])
        events.append(event)
        before = body.sense()
        event["final_cm"] = before["cm"]
        window = readings[-6:]+[before["cm"]]
        if min(window)<50 or max(window)>100 or max(window)-min(window)>3:
            event["held"] = True
            continue
        if yaw:
            predicted = yaw.predict(row,error)
            yaw.discard()
            event["prediction"] = predicted["prediction"]
        counts = body.pulse(choice)
        after = body.sense()
        delta = after["yaw"]-before["yaw"]
        survey.observe(before["yaw"],before["cm"])
        survey.observe(after["yaw"],after["cm"],counts)
        event.update(held=False,counts=counts,delta_deg=delta,actual="left" if delta>=.25 else
                     "right" if delta<=-.25 else "still",true_pose=[body.x,body.y,body.heading])
    return events


def fit():
    # Imitation learning from closed-loop teacher demonstrations. Rehearse
    # Stop and Forward examples to detect forgetting in the frozen controller.
    model = Steering.fit()
    initial = _digest(model.brain)
    standard = model.brain.learner.config
    model.brain = model.brain.retune(learning=replace(standard,eta=.00003,eta_bias=.000003))
    traces = [episode(s) for s in TRAIN]
    original, labels, weights = _lessons()
    for run in traces:
        obs = _encode([(m["row"]["left"],m["row"]["right"],m["row"]["cm"],m["error_deg"]) for m in run])
        x = {k:np.concatenate([original[k],obs[k]]) for k in original}
        y = np.concatenate([labels,np.array([m["slots"] for m in run])])
        report = model.brain.lesson(x,y,weights=np.concatenate([weights,np.full(len(run),.5)]),record_demo=False)
        if not report["accepted"] or not report["qualified"]:
            raise ValueError("Refused steering lesson.")
    model.reset()
    if _digest(model.brain)==initial:
        raise ValueError("No updates from body training.")
    model.brain = model.brain.retune(learning=standard)
    yaw = YawStudy(model)
    count = 0
    for run in traces:
        for m in run:
            if m["held"]:
                continue
            yaw.predict(m["row"],m["error_deg"])
            lesson = yaw.observe(m["delta_deg"])
            if not lesson["accepted"]:
                raise ValueError("Refused simulated yaw update.")
            count += 1
    yaw._frozen = deepcopy(yaw._brain)
    yaw._previous = None
    return model,yaw,traces,count


def evaluate(model,yaw):
    trials = [m for s in TEST for m in episode(s,model,yaw)]
    moved = [m for m in trials if not m["held"]]
    baseline = study(model)[0]
    correct = sum(m["prediction"]==m["actual"] for m in moved)
    stats = dict(test_seeds=list(TEST),decisions=len(trials),turns=len(moved),holds=len(trials)-len(moved),
                 directions=dict(Counter(m["choice"] for m in moved)),yaw_correct=correct,
                 cue_rule_correct=sum(m["choice"]==m["actual"] for m in moved),
                 cold_still_correct=sum(m["actual"]=="still" for m in moved),
                 grid_correct=baseline["correct"],grid_total=baseline["total"])
    stats["passed"] = (set(stats["directions"])==set(SLOTS) and len(moved)>=40
                       and correct>=.95*len(moved) and stats["grid_correct"]==stats["grid_total"]==650)
    return stats,trials


def load_yaw(model,path):
    learner = YawStudy(model)
    brain = Brain.load(path,backend="cpu")
    if (tuple(brain.learner.slot_sizes)!=(2,2,2,3) or not brain.learner.config.qualified
            or not np.isfinite(brain.brain.weights).all()):
        raise ValueError("Invalid yaw checkpoint.")
    learner._brain = brain
    learner._frozen = deepcopy(brain)
    return learner


def build(folder):
    folder.mkdir(parents=True,exist_ok=False)
    model,yaw,traces,count = fit()
    model.save(folder/"steering.npz")
    yaw.save(folder/"yaw.npz")
    restored = Steering.load(folder/"steering.npz")
    forecast = load_yaw(restored,folder/"yaw.npz")
    if _digest(restored.brain)!=_digest(model.brain) or _digest(forecast._brain)!=_digest(yaw._brain):
        raise ValueError("Checkpoint did not transfer exactly.")
    stats, test = evaluate(restored,forecast)
    stats.update(training_seeds=list(TRAIN),demonstrations=sum(map(len,traces)),yaw_lessons=count,
                 steering_updates=model.brain.learner.updates,simulated=True,
                 files={name:sha256((folder/name).read_bytes()).hexdigest()
                        for name in ("steering.npz","yaw.npz")})
    for name,items in (("training",traces),("held-out",test),("report",stats)):
        (folder/(name+".json")).write_text(json.dumps(items,indent=2,allow_nan=False)+"\n")
    print(json.dumps(stats,indent=2))
    if not stats["passed"]:
        raise ValueError("Simulator transfer gate failed.")


if __name__=="__main__":
    build(Path(sys.argv[1]))
