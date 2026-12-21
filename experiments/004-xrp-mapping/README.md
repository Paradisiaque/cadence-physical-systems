# 004 · What did the XRP map after training in simulation?

On December 21, 2026, a battery-powered SparkFun XRP RP2350 v1 completed one supervised minute on the floor over Bluetooth Low Energy. The robot made **three small turns**. The host withheld nine more because recent ranges varied by over 3 cm. The sonar returned two groups of distances around **57 cm and 92 cm**. Both groups appeared at similar headings. These measurements leave the number, identity and positions of the reflectors unresolved.

[Downloadable interactive replay](replay.html) · [Measured records](raw/) · [Results](summary.json) · [File hashes](manifest.json)

Open the downloaded `replay.html` in a browser. Scrub the timeline, choose a turn or hold, then switch between heading estimates. The page works offline and has no robot connection.

## What we tested

| Hypothesis | Evidence from this run |
| --- | --- |
| The simulation-trained forecast predicts the sign of a physical turn. | It matched all three turns. The frozen copy and a rule using the goal direction also matched all three. |
| A fresh stability window allows a later turn after inconsistent echoes. | The host held six consecutive turns, then allowed a turn at 41.28 s. Three subsequent windows failed the same check. |
| The two range groups separate by heading. | Both groups occurred in two of the three occupied 1° bins when yaw was accumulated only during wheel motion. Heading alone did not separate them. |

These are descriptive checks on a single run. Consecutive readings share a pose and a scene, so they are not independent replications.

## Physical observations

The host ran Cadence on CPU. The XRP ran XRPLib 2.0.0. The two floor reflectance readings, forward range and a goal relative to the current heading fed the steering network. A separate planner chose bearings from current map coverage. Steering weights stayed fixed. Separate yaw and next-range predictors learned from feedback without controlling the motors.

The first decision was due at 5 s. The host used the first poll at or after each subsequent 4.5 s interval. Each of the 12 decisions required six recent ranges spanning at most 3 cm. A fresh board reading also had to keep the combined span within 3 cm before a turn. Across the nine held decisions, the six-reading spans were 35.09–35.58 cm. All nine holds happened on the host before dispatch.

| Decision time | Turn | Drive time | Encoder change, left / right | Measured yaw | Range before → after |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 5.07 s | Right | 102 ms | 14 / 0 | −1.21° | 56.49 → 56.63 cm |
| 9.66 s | Left | 103 ms | 0 / 17 | +1.32° | 56.63 → 56.80 cm |
| 41.28 s | Left | 102 ms | 0 / 18 | +2.32° | 56.77 → 91.70 cm |

Positive IMU yaw is counterclockwise. Bearings and requested errors increase clockwise from the initial heading and current heading respectively. The drive intervals totaled 307 ms. At 585 encoder counts per nominal 6 cm wheel revolution, mean wheel displacement gives approximately **0.79 cm of axle travel**. Wheel slip and the effective diameter were not measured.

The recorded limits included a 50–100 cm forward echo, a ±12° survey fan, 28% effort, one active wheel, nominal 100 ms pulses, 160 ms coast and a budget of 360 absolute counts. The recorded count total was 49. The host received a shutdown acknowledgement. This was a local turning study. It did not test sustained forward driving, arm movement or obstacle avoidance.

## What the map can show

![Two equal-scale views of the same 181 sonar returns. The left uses all yaw readings. The right uses yaw changes only during encoder motion. Both show ranges near 57 and 92 cm.](projection.svg)

The [projection data](projection.json) include 175 regular polls and two extra readings for each completed turn. Sorting all 181 ranges and splitting at adjacent gaps of at least 5 cm gives two groups. This cutoff describes these measurements and does not establish object boundaries.

| Group | Returns | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Nearer | 131 | 56.32 cm | 56.65 cm | 56.80 cm |
| Farther | 50 | 91.31 cm | 91.68 cm | 91.94 cm |

The raw readings had a **34.50 cm gap** between groups. Each dot projects the measured distance along the estimated center of the sonar beam from the axle midpoint. The sensor offset, beam width, wheel slip and actual room geometry are unknown. A projected dot is one possible return position. Empty areas do not establish open floor.

The IMU measured −1.33° of yaw outside the three pulse windows. Including every IMU update gives a final bearing of −1.11°. Including only each measured turn and coast gives −2.44°. This second estimate can suppress drift and can miss real unmeasured motion. The same comparison on the [earlier five-minute recording](baseline-003.svg) is available as [baseline data](baseline-003.json). The recordings used different observation windows and steering conditions.

## Forecasts and baselines

| Target | Online Cadence | Frozen Cadence | Repeat last class | Goal rule |
| --- | ---: | ---: | ---: | ---: |
| Yaw direction | 3/3 | 3/3 | 1/2 | 3/3 |
| Next range class | 173/174 | 0/174 | 174/174 | — |

The yaw forecast preceded each pulse. A measured change of at least +0.25° meant left, at most −0.25° meant right, and smaller magnitudes meant still. The rule used goal errors of −5° or less for left, +5° or more for right and still otherwise. Repeat had no previous outcome for the first turn. The online predictor accepted three yaw lessons. The frozen comparator began with the same simulation-trained weights.

**The range target missed the main variation.** The 175 polls switched between nearer and farther groups 54 times. The predictor inherited the [earlier study's range classes](../003-xrp-learning/study_range.py), with thresholds 2 cm and 1 cm below the first reading. At 54.48 and 55.48 cm, both thresholds were below every observed range. The online predictor updated once. Repeating the highest class was sufficient for a perfect score. This run provides no evidence that the predictor anticipated a switch between the two measured distance groups.

An informative follow-up would fix a range threshold before collecting independent trials, measure target placements and the robot's heading externally, and vary reflector angles. That would permit a test of range transitions and projection error.

## Simulation and transfer

The [simulator](sim_transfer.py) used five measured turns from experiments 002 and 003 to vary wheel and yaw response. It generated synthetic ranges from a short front segment and a farther wall. That geometry is an assumption about the training task. The physical survey had no measured floor plan.

The accepted fit started with the [002 steering model](../002-xrp-steering/steering.py), rehearsed its original labels and added 24 batches of simulated steering demonstrations. The [training set](transfer/training.json) contains 288 decisions and 158 yaw lessons. An [earlier fit](transfer/rejected.json) reproduced only 640 of 650 steering-grid labels. The accepted fit used lower learning rates during the additional steering batches and reproduced all 650. That grid informed model selection.

Across [12 separate simulated test seeds](transfer/held-out.json), the accepted fit produced 75 turns and 69 holds. It forecast all 75 yaw directions correctly, as did the goal rule. The simulator assigns turn sign from the requested direction. This score verifies simulator consistency. Three physical turns are too few to establish improved transfer or a benefit from online updates.

The [irregular room example](irregular-room.svg) is a **separate simulation** using the original steering model. It sampled all 36 heading bins while covering approximately 40% of the simulated boundary by the example's proximity measure. Its path and dimensions do not describe the physical room.

## Reproduce offline

Use Python 3.12 with the [repository dependencies](../../requirements.txt) installed. Run these commands from the repository root. The replay imports shared software from experiments 002 and 003, so keep the experiment directories together.

```sh
python -B experiments/004-xrp-mapping/reproduce_mapping.py
python -B -m unittest discover -s experiments/004-xrp-mapping -v
```

The replay checks file hashes, refits both transferred networks, tests temporary checkpoint reloads, replays the decisions and learning, and checks the reported projections and interactive page. It compares recorded checkpoint identifiers and weight-hash continuity. Floating-point differences across CPUs need not yield identical checkpoint bytes. Matching records cannot authenticate the hardware or prove a physical cause.

The [timeline](raw/timeline.jsonl) has one JSON object per poll. Poll number `seq` links [prospective requests](raw/dispatch.json), [returned measurements](raw/feedback.json) and [holds](raw/holds.json). Host elapsed time and board ticks are relative milliseconds. The range forecast uses relative microseconds in `stamp_us`. Local connection details and binary checkpoints are excluded.

For maintainers, `--generate` rewrites the summary, physical projection, interactive replay and manifest from the archived inputs. Run verification first to check the existing hashes. [Data attribution and licensing](../README.md) apply to the measurements and derived results.
