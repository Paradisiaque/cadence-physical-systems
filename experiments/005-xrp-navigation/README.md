# 005 · Autonomous room survey in simulation

**The virtual XRP traveled 9.14 m around a furnished room.** The planner chose eight bearings from its sonar sweeps. A frozen Cadence network chose the wheel patterns. The 420-decision budget ended the run. This is playback of a computed simulation. There is no Bluetooth connection or physical motion in this experiment.

## Watch the run

From this folder, start a local server with `python -m http.server 8000 --bind 127.0.0.1` and open [the viewer](http://127.0.0.1:8000/). The trajectory and rendering libraries are local. The browser needs no Python model or external service during playback.

- **Room** shows the simulated scene. Drag to orbit and scroll to zoom. **Follow XRP** tracks the robot, and **Overhead** looks straight down. A flat view is available when WebGL is unavailable.
- The room shows the simulated route and actual reflecting point for each sample. The side map projects measured ranges along the estimated heading. An off-center echo, slip or heading drift can shift those projections. Blank space is unknown.
- Use the timeline to pause and inspect any decision. One decision spans 200 ms at 1× for visualization. This timing and the deliberately enlarged movements have no physical calibration.

## How the robot chooses its path

1. [The simulator](navigate.py) refits and verifies [experiment 004’s version 2 steering model](../004-xrp-mapping/transfer/). The transferred yaw predictor remains unused. There are no new lessons in this run.
2. A desk-sized virtual robot begins at (86, 54) cm facing +y in a 340 × 300 cm irregular room. The synthetic sonar reports the nearest hit across 15 rays from −7° to +7°, with up to 0.15 cm of range noise. A simulated IMU drifts by 0.005° per decision with up to 0.1° jitter.
3. The planner collects 24 bearings while turning in place. For each candidate, it estimates a clear distance using its sonar samples, a 44 cm lateral margin and a forward buffer. It favors long runs ending far from prior estimated positions. It rescans when the range drops below 55 cm or the planned distance is exhausted. It receives no obstacle coordinates or true pose.
4. Cadence sees the heading error, two simulated reflectance values and sonar range. It produces binary left, right and arm slots. A separate guard stops on invalid or unqualified output, a range of 35 cm or less, or the frame limit. At the last frame the network requests Right, while the guard executes Stop.
5. Forward moves use 170 virtual encoder counts per wheel, about 5.48 cm. Left and Right use opposite wheel increments of 63 counts for an approximately 15° pivot. This simulator-only interpretation differs from the physical one-wheel pulses. Each wheel loses 0–1.5% of nominal travel to simulated slip.

## Results and limits

| Measure | Seed 12 |
|---|---:|
| Qualified proposals | 420/420 |
| Forward / left / right / stop actions | 168 / 109 / 142 / 1 |
| Completed scans | 8 |
| Simulated path length | 914.47 cm |
| Minimum sampled clearance beyond the 11 cm footprint radius | 32.08 cm |
| Final position estimate error | 5.63 cm |

This is one designed course. The room, planner margin and scoring weights were explored during development. The route is generated from observations without waypoints. The geometry, idealized reflectors, rigid circular footprint and slip model limit how far the results generalize. The clearance metric uses true geometry at sampled poses for evaluation only. It provides no physical collision guarantee.

## Reproduce the trajectory

Install the [project requirements](../../requirements.txt) with Python 3.12. From the repository root, run

```sh
python -B experiments/005-xrp-navigation/navigate.py
python -B -m unittest discover -s experiments/005-xrp-navigation -p test_navigate.py -v
```

The first command refits and compares the simulation with [trajectory.json](trajectory.json). Add `--generate` to replace that file. Frames describe pre-action poses in centimeters and unwrapped clockwise degrees from +y. `hit` and `clearance_cm` are simulator truth. `est_x`, `est_y` and `est_heading` come from odometry and IMU. `choice`, `slots`, `steps` and `residual` describe the Cadence proposal. `action` and `counts` describe what the simulator executed.

Project code and documentation use [GPLv3](../../LICENSE). Data use [CC BY 4.0](../DATA-LICENSE.txt). The bundled Three.js files retain their [upstream license](vendor/LICENSE).
