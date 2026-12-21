# Cadence in Physical Systems

**Cadence in Physical Systems is Project PAI’s active robotics research lab.** We test how Cadence learns from physical feedback. Our long-term goal is to embed Cadence in a humanoid robot that can learn from its own sensors, remember its surroundings and adapt its movements on board.

[Cadence](https://github.com/muellerberndt/cadence) is Bernhard Mueller’s Python library for neural networks that learn through local changes to their connections. We’re starting with a two-wheeled XRP. Each time it moves, it changes what its sensors will measure next.

## Current experiment · [007 — Can the XRP remember an obstacle after turning away?](experiments/007-xrp-spatial/)

https://github.com/user-attachments/assets/1aec3155-f129-4ea9-a717-5eafecc892f3

**[Watch the 44-second demonstration](https://github.com/user-attachments/assets/1aec3155-f129-4ea9-a717-5eafecc892f3)** · [Download the MP4](media/spatial-nursery.mp4) · [Replay each decision](experiments/007-xrp-spatial/replay.html) · [Train it yourself](REPLICATE.md)

The XRP’s sonar points forward. In one [simulated lesson](media/), it detects an obstacle **29 cm away on its left** before measuring **100 cm straight ahead**. Before training, Cadence chooses to move forward. After training, it turns right. Move the earlier echo to the other side and the trained network turns left, even though the front reading is identical.

At 10 seconds, the virtual XRP enters a room it has never seen. The 3D view shows us the whole room. Cadence gets only sensor readings and its own memory. Its map changes as it moves, while its learned connections stay fixed.

In a separate set of 96 memory tests, Cadence turned away from the remembered obstacle **96 times with its map intact and 48 times with its map cleared**.

The model made no contact in 16 simulated rooms, but missed two of 96 separate stop checks. Watch decision 115 at 34 seconds. With an obstacle just 37.7 cm ahead, Cadence chose to turn right. It stopped on the next reading. **This model remains in simulation.**

## How Cadence learns

When a sensor reading arrives, connected neurons influence one another until their activity settles. The network reads an action from that state. Teaching compares the network’s response with a response guided by the teacher. Each connection uses that difference to adjust its strength.

Our [nursery](experiments/007-xrp-spatial/spatial_nursery.py) is a collection of small practice tasks. A teacher uses the same observations as the robot to demonstrate when to move forward, turn left, turn right or stop. We then let Cadence drive in practice rooms and give it extra lessons drawn from situations it encountered.

The [spatial map](experiments/007-xrp-spatial/cadence_xrp/spatial.py) combines sonar with wheel rotation and heading changes to estimate where earlier echoes came from. The robot also reads floor reflectance. A blank area on its map means it has no evidence about that area.

## Why we test on hardware

A simulator lets us repeat an encounter and change one thing, such as whether Cadence keeps its map. A physical robot lets us check what happens when sonar echoes disagree, wheels slip or a motor barely moves. We publish the recordings, comparison runs and failures so others can check which conclusions hold up.

Today Cadence runs on a host computer. In [our latest physical trial](experiments/006-xrp-autonomy/), an earlier model chose 18 actions over Bluetooth in 30 seconds. It updated its connections after each decision. Replaying the readings with learning disabled produced the same choices. We’re still investigating when those updates improve navigation.

## Experiment log

We’ll link each new study here. The [experiment index](experiments/) tracks dates, methods and results.

| Study | Setting | Research question |
|---|---|---|
| [007 · Spatial memory](experiments/007-xrp-spatial/) | Simulation and recorded data | Can an earlier echo change a later turn? |
| [006 · Autonomous control](experiments/006-xrp-autonomy/) | XRP over Bluetooth | Did learning change the actions Cadence chose? |
| [005 · Room navigation](experiments/005-xrp-navigation/) | 3D simulation | Can a planner and a learned steering network explore a furnished room? |
| [004 · Mapping](experiments/004-xrp-mapping/) | Simulation and XRP | What can we infer from conflicting sonar returns? |
| [003 · Five minutes of learning](experiments/003-xrp-learning/) | XRP over Bluetooth | Can a learner predict the next reading better than a simple rule? |
| [002 · Steering](experiments/002-xrp-steering/) | Simulation and XRP | Do the wheels and heading respond to learned turn choices? |
| [001 · Distance sensing](experiments/001-xrp-distance/) | Stationary XRP over USB | Can Cadence distinguish near and far targets? |

## Follow along

No robot is needed. Download the repository and open the [spatial replay](experiments/007-xrp-spatial/replay.html) locally to step through the room test. To reproduce the current study, run these commands from the repository root in a fresh Python 3.12 environment.

```sh
python -m pip install ./vendor/cadence-net -r requirements.txt ./systems/xrp-host
python -B follow.py 007
```

- [Reproduce all seven studies or train a fresh model](REPLICATE.md)
- [Explore the complete Cadence 0.110.1 Python source](vendor/cadence-net/src/cadence/) and [the XRP host, sensors and viewers](systems/xrp-host/)
- [Contribute a study](CONTRIBUTING.md) or [report a replication](https://github.com/Paradisiaque/cadence-physical-systems/issues/new?template=replication.yml)

## Credits and reuse

An independent Project PAI research project by [Paradisiaque](https://github.com/Paradisiaque). Please credit the [experiment and commit](experiments/README.md#data-attribution) you used and cite [Cadence](https://github.com/muellerberndt/cadence/tree/v0.110.1) separately.

Code and documentation use [GPLv3](LICENSE). Published data, result tables, JSON reports and plots use [CC BY 4.0](experiments/DATA-LICENSE.txt). See the licenses and attribution for [Cadence](vendor/CADENCE.md), the [host viewer assets](systems/xrp-host/theater/ASSETS.md) and [Three.js](experiments/005-xrp-navigation/vendor/LICENSE).
