# 007 · Can the XRP use sonar echoes it can no longer see?

**Yes, in these simulated rooms.** With its echo map intact, Cadence avoided contact in 16 of 16 unseen layouts. The same policy collided in four layouts when we cleared the map before each reading. It still missed two stop probes and turned once when a close echo called for a stop. **This policy has never driven the physical XRP.**

[Watch the 3D demonstration](https://github.com/user-attachments/assets/1aec3155-f129-4ea9-a717-5eafecc892f3) · [Video source and training records](../../media/) · [Interactive replay](replay.html) · [Room results](report.json) · [Replay frames](trajectory.json) · [Recorded sensor comparison](shadow.json)

Open the downloaded HTML file in a browser. It runs entirely offline. The left and right views let you compare the simulated room with the robot’s estimate. We chose the first held-out room, seed 8100, in advance. At decision **115** the policy turned right with a 37.66 cm return. At **116** it stopped at 35.86 cm. Those readings measure forward range. The smallest gap from the simulated body to any surface during this run was 24.88 cm.

## What changed with memory?

Each controller started in the same 16 layouts, seeds 8100–8115. At each decision we kept the nearest valid echo from three polls. Each movement repeated six simulated 100 ms pulses before sensing again. A stop, contact, refused decision or the 144-decision limit ended a run.

| Controller | Contacts by room | Smallest hull gap | Total travel | Cells visited | Rooms ending in Stop |
|---|---:|---:|---:|---:|---:|
| Cadence with remembered echoes | 0/16 | 9.49 cm | 40.922 m | 333 | 14 |
| Same weights, current echo only | 4/16 | −0.30 cm | 29.088 m | 246 | 9 |
| Distance rule | 5/16 | −0.30 cm | 26.555 m | 230 | 9 |

The current-only control keeps the same position estimate and clears the echo map before adding the latest return. The rule stops for missing echoes or ranges up to 40 cm, turns right below 58 cm and otherwise moves forward. Negative gaps mean overlap. Coverage sums the distinct 15 cm squares visited at decision times in each room, using simulated positions. Early endings limit travel and coverage.

We also tested **one pulse per decision** on eight other layouts, seeds 8200–8207, with up to 240 decisions per room. The policy traveled 8.531 m in total, with zero contacts, a minimum gap of 11.87 cm and one stop. Different layouts and movement budgets prevent a direct comparison with the six-pulse runs.

## What did the brain remember?

In 48 paired tests, we showed a side echo on the left or right, returned to the same heading, waited 20 blank map updates and gave both versions the same front reading. The policy turned away from the remembered obstacle **96/96** times. Clearing the map reduced that to **48/96**. This isolates the effect of a past observation on the choice.

A separate test presented 96 missing or close front echoes after a side observation. The model chose **94 stops and two right turns**. Across the 1,573 decisions in the main remembered runs, one decision violated the same stop condition, shown in the replay. The model favored right turns overall, 550 right versus 44 left. The teacher also favors right when the evidence is nearly tied.

## How it learns

[SpatialBrain](cadence_xrp/spatial.py) estimates position from wheel counts and IMU yaw. It projects each front echo into a [Cadence 0.110.1 spatial map](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/space.md#a-brain-that-holds-a-map) with 65 × 65 cells at 8 cm spacing. The default [moving-object matching](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/space.md#how-a-position-travels) overwrote nearby echoes during development. We set the matching stride and motion step to zero for fixed surfaces. Eight side sectors summarize nearby evidence relative to the robot. A blank sector gives no assurance of clearance.

The 228-neuron policy has 6,800 synapses. Its inputs describe range, echo validity, floor reflectance, recent turning and echo sectors. The [teacher](spatial_nursery.py) sees only those same sensor features. Room geometry and true position are reserved for simulation, scoring and display.

The [training curriculum](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/teach.md#a-nursery-before-life) starts with 214 examples including mirrored sweeps, corners and missing echoes. We then let the policy drive in development rooms 700–705. The teacher labeled 337 situations it reached, disagreeing on 79. We mixed 62 reached examples back into the original lessons, prioritizing disagreements and limiting each action to 20 additions. The final fit matched 269/276 training labels.

An early version scored 22/32 on the memory probe and collided in three of four development rooms. We adjusted the curriculum and [apical feedback](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/deep-brains.md) using development layouts 700–749 only. The final model uses an apical setting of 0.25. Multiple changes separate the early and final versions.

## What the physical recording can tell us

Before saving, the training run clears the map and resets the episode. Loading rejects a populated map. Evaluation starts each room and each replay with fresh spatial state and checks that the learned weights stay unchanged. Simulated obstacle locations never seed the recorded-data comparison.

We replayed [experiment 006’s Bluetooth trace](../006-xrp-autonomy/trace.json) through both policies, always following the recorded movement. Across 142 observations and 18 decision points, **the side-sector inputs and choices never differed** between the two copies at decision time. Both proposed 17 forward moves and one right turn. Neither sent commands. The 9.65 cm path estimate agreed with an independent calculation using the same encoders and yaw. This checks the reconstruction only. The trace provides no evidence of a physical benefit from memory.

## Limits and reproduction

The [simulator](spatial_room.py) approximates the robot as an 11 cm radius disk. It checks contact at pulse boundaries and can miss a grazing contact between them. The sonar cone, axle-centered sensor position, slip and drift are approximations. The motion model draws on five measured turns and a single forward example. All layouts share one generator and one trained initialization. Zero observed collisions in this sample cannot establish reliability in other rooms. The stopping errors remain unresolved.

Use the [pinned dependencies](../../requirements.txt) and keep the sibling experiment folders. From this directory run

```sh
python -B spatial_experiment.py
```

The [verification script](spatial_experiment.py) checks the archived files, retrains on CPU, reloads the model, compares the three JSON results with numerical tolerance and checks the replay. Add `--strict` to require a matching weight digest across runs.

To keep a local checkpoint and fresh reports, choose a new or empty directory and run

```sh
python -B spatial_experiment.py --output FRESH_DIR
```

The resulting `candidate.npz` contains trained weights and an empty map. Both commands run offline.
