"""Front-sonar policy using Cadence's native spatial sheet. No device access.

Positions are estimated from cumulative wheel counts and IMU yaw. A sheet cell
is a remembered echo, never a verified obstacle identity or clearance certificate.
"""
from hashlib import sha256
from math import cos, isfinite, pi, radians, sin
from pathlib import Path

import numpy as np
from cadence import Brain, PopulationCode
from cadence.space.map import Map

ACTIONS = ("forward", "left", "right", "stop")
CM_PER_COUNT = pi*6/585
CELLS = (65,65)
PLANE = (-2.6,2.6,-2.6,2.6)  # metres, centred on initial axle position
SENSES = {"range":16,"floor":2,"motion":2,"echo_memory":14}
RANGE = PopulationCode([(26,72)], per=12)


def native_map():
    # One static echo kind. Don't reassign an existing echo to the newest
    # location merely because it lies within the default moving-object stride.
    return Map(PLANE,cells=CELLS,units=1,read="sheet",step=0.,stride=0.,
               empty="keep",seed=12,backend="cpu")


def weights(brain):
    return sha256(np.asarray(brain.brain.weights,dtype="<f8").tobytes()).hexdigest()


def fresh_brain():
    b = Brain.compose(senses=SENSES,actions=4,modules=(32,24),observers=(8,),
                      seed=12,backend="cpu",apical=.25,teaching="normalized",learning_surprise=False,
                      learning_qualified=True,learning_nudged_steps=1024,
                      learning_tolerance=.0003,working_memory_amplitude=.03,
                      history_amplitude=.03,recall_amplitude=.03)
    # Cadence's explicit map attachment form lets us transform the world sheet
    # to a small body-relative sensor read instead of wiring in 4,225 raw cells.
    b.space = native_map()
    return b


def encode(rows):
    x = np.asarray(rows,dtype=float)
    if x.ndim!=2 or x.shape[1]!=13 or not np.isfinite(x).all():
        raise ValueError("Malformed spatial observations")
    r = x[:,:1]
    sides = np.max(x[:,5:].reshape((-1,2,4)),axis=2)
    return {"range":np.hstack((.65*RANGE(np.clip(r,26,72)),np.minimum(r/120,1),x[:,1:2],
                               1.4*np.tanh((r-40)/5),np.tanh((r-58)/6))),
            "floor":.15*x[:,2:4], "motion":.4*np.hstack((np.maximum(-x[:,4:5],0),
                                                         np.maximum(x[:,4:5],0))),
            "echo_memory":np.hstack((.30*x[:,5:],sides,np.tanh(3*sides),
                                     np.tanh(2*x[:,[5,9]])))}


class SpatialBrain:
    """One stationary room per episode. Call observe once per actual reading."""
    def __init__(self,brain=None):
        self.brain = fresh_brain() if brain is None else brain
        m = self.brain.space
        if (not isinstance(m,Map) or m.cells!=CELLS or tuple(m.plane)!=PLANE or
                m.read!="sheet" or m.step or m.stride or m.units!=1 or m.empty!="keep" or
                list(self.brain.senses)!=list(SENSES) or self.brain.inputs!=sum(SENSES.values()) or
                any(span.stop-span.start!=SENSES[k] for k,span in self.brain.senses.items()) or
                len(self.brain.motor_index)!=4 or not self.brain.learner.config.qualified or
                not np.isfinite(self.brain.brain.weights).all()):
            raise ValueError("Expected the spatial nursery layout and native static echo map")
        self.reset()

    def reset(self):
        self.brain.reset()
        self.brain.space.reset()
        self.x = self.y = self.heading = self.turn = 0.
        self.origin = self.previous = self.features = None
        self.outside = 0

    @property
    def pose(self):
        return [self.x,self.y,self.heading]

    def hits(self):
        # Read the neural sheet itself. Connected pixels of the same kind can
        # merge under where_is(), so use its spatial distribution instead.
        m = self.brain.space
        return m.centers[m.observation() > .32]*100.

    def sectors(self):
        xy = self.hits()-[self.x,self.y]
        distance = np.hypot(xy[:,0],xy[:,1])
        bearing = (np.degrees(np.arctan2(xy[:,0],xy[:,1]))-self.heading+180)%360-180
        # Four side sectors per side. A zero means no near evidence, not free.
        sector = np.searchsorted([12.,45.,70.,105.,145.],np.abs(bearing),side="right")-1
        visible = (sector>=0)&(sector<4)&(distance>0.)
        value = np.zeros(8)
        slots = sector+4*(bearing>=0)
        np.maximum.at(value,slots[visible],np.clip((90-distance[visible])/65,0,1))
        return value

    def observe(self,row,*,forget=False):
        self.features = None
        if not isinstance(row,dict) or not all(k in row for k in ("left","right","yaw","cm","counts")):
            raise ValueError("Incomplete observation")
        cm = row["cm"]
        left,right,yaw = (row[k] for k in ("left","right","yaw"))
        counts = row["counts"]
        if (not all(type(v) in (int,float) and isfinite(v) for v in (left,right,yaw)) or
                not (0<=left<=1 and 0<=right<=1) or not isinstance(counts,(tuple,list)) or len(counts)!=2 or
                not all(type(n) is int for n in counts) or
                (cm is not None and (type(cm) not in (int,float) or not isfinite(cm) or not 0<cm<=200))):
            raise ValueError("Invalid observation")
        if self.origin is None:
            self.origin = yaw
        heading = self.origin-yaw
        if self.previous is not None:
            dl,dr = [v-u for u,v in zip(self.previous,counts,strict=True)]
            if max(abs(dl),abs(dr))>600 or abs(heading-self.heading)>40:
                raise ValueError("Discontinuous pose, reset the episode")
            arc = (dl+dr)*CM_PER_COUNT/2
            half = radians(heading-self.heading)/2
            chord = arc*sin(half)/half if half else arc
            mid = radians(self.heading)+half
            self.x += chord*sin(mid)
            self.y += chord*cos(mid)
            self.turn = float(np.clip((heading-self.heading)/3,-1,1))
        self.heading = heading
        self.previous = list(counts)
        m = self.brain.space
        if forget:
            m.reset()
        reports = []
        if cm is not None:
            t = radians(heading)
            hit = np.array([(self.x+cm*sin(t))/100,(self.y+cm*cos(t))/100])
            if (np.abs(hit)<=2.56).all():
                # Coordinates exactly at a previous cell centre can trigger
                # a whole connected-component reassignment even at zero stride.
                reports.append((0,hit+1e-10))
            else:
                self.outside += 1
        m.moment(seen=reports)
        self.features = [cm or 0.,float(cm is not None),left,right,self.turn,*self.sectors().tolist()]
        return self.features.copy()

    def decide(self):
        if self.features is None:
            raise RuntimeError("A fresh sensor observation is required")
        # The map is the only persistent obstacle memory in the readout.
        out = self.brain.predict(encode([self.features]))
        s = self.brain.last_settlement
        if (out.shape!=(1,) or not 0<=out[0]<len(ACTIONS) or s["qualified"] is not True or
                not 0<=s["max_residual"]<=s["tolerance"]<=.0003):
            raise RuntimeError("Unqualified spatial decision")
        return ACTIONS[int(out[0])]

    def save_for_transfer(self,path):
        """Only export at an empty episode boundary. Never carry simulated obstacles."""
        if self.previous is not None or self.brain.space.observation().any():
            raise ValueError("Reset the completed episode before transfer")
        if self.brain.learner.updates<=0:
            raise ValueError("Untrained brain")
        return self.brain.save(Path(path))

    @classmethod
    def load(cls,path):
        b = Brain.load(Path(path),backend="cpu")
        if not isinstance(b.space,Map) or b.space.observation().any() or b.learner.updates<=0:
            raise ValueError("A trained checkpoint with a clean map is required")
        return cls(b)
