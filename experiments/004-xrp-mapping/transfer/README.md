# Pulse-scale steering transfer · simulation only

**Version 1 failed ten Stop cases.** Version 2 met the simulator criteria after a smaller steering update. Its yaw predictor matched the sign of all 75 simulated turns. Simply predicting the requested direction did equally well because the simulator always turns the requested way.

[Training traces](training.json) · [Version 2 evaluation traces](held-out.json) · [Version 2 report](report.json) · [Rejected version 1 report](rejected.json) · [Simulator](../sim_transfer.py)

## Reproduce on CPU

Use Python 3.12 from the repository root, with the environment described in the [project instructions](../../../README.md).

```sh
python -B experiments/004-xrp-mapping/verify_transfer.py
python -B -m unittest discover -s experiments/004-xrp-mapping -p test_verify_transfer.py -v
```

[The verifier](../verify_transfer.py) refits version 2, saves and reloads both networks in a temporary directory, checks that evaluation leaves their weights and update counts unchanged, and compares every training and evaluation record. Counts and categories must match exactly. Floating-point values allow 1e−7 relative and 1e−8 absolute tolerance. The tests also reconstruct the rejected settings and check the ten failures.

The reports retain SHA-256 identifiers for the original private checkpoints. The public reproduction checks their format and uses newly fitted networks. No original weights or hardware are needed. Calling `fit_verified()` returns a steering model and a yaw predictor ready for a fresh offline session.

## How the simulation works

The [body model](../sim_transfer.py) uses five observed one-wheel responses from experiments [002](../../002-xrp-steering/) and [003](../../003-xrp-learning/). Each pulse samples a matching count and yaw pair, varies the count by up to two and multiplies turn efficiency by 0.90–1.10. It also varies travel distance, IMU drift and reflectance. This short-pulse model is separate from the [illustrative room](../irregular_room.py) with much larger 73–75 count movements.

Every trace here is synthetic. Seven sonar rays span ±9° around the current heading. A short front segment and farther wall can both produce echoes. The [survey planner](../../003-xrp-learning/survey_plan.py) uses projected observations to select a bearing. A teacher labels the direction from that cue. Each episode has 12 opportunities to turn. At each opportunity, the simulator checks the last six ranges and one final reading. It holds if any fall outside 50–100 cm or their spread exceeds 3 cm. A hold contributes a steering demonstration but produces no yaw measurement, prediction or lesson.

The [steering network](../../002-xrp-steering/steering.py) starts with 100 updates on the original 28 synthetic examples. Each of 24 further updates combines the original examples with 12 teacher-labeled decisions, each weighted 0.5. The training seeds 100–123 yield 288 steering demonstrations. The separate [yaw predictor](../../003-xrp-learning/yaw_study.py) adds a three-class output to a copy of the trained steering graph. It receives 158 simulated outcomes. Positive IMU yaw of at least 0.25° means left, negative yaw at or below −0.25° means right, and smaller changes mean still.

## What changed between batches

| Measure | Version 1 · rejected | Version 2 · accepted in simulation |
|---|---:|---:|
| Evaluation seeds | 800–811 | 950–961 |
| Steering learning rate during the 24 extra updates | 0.003 | 0.00003 |
| Bias learning rate during those updates | 0.0003 | 0.000003 |
| Decisions / holds | 144 / 66 | 144 / 69 |
| Left / right turns | 33 / 45 | 36 / 39 |
| Yaw direction correct | 78/78 | 75/75 |
| Requested-direction rule correct | 78/78 | 75/75 |
| Always-still baseline correct | 0/78 | 0/75 |
| Original steering grid correct | 640/650 | 650/650 |

The acceptance criteria require both turn directions, at least 40 simulated turns, at least 95% correct yaw forecasts and all 650 steering grid cases correct. Each steering choice must also qualify and match the expected wheel and arm slots.

Version 1 proposed Forward instead of Stop at zero heading error for both 2 cm and 19.6 cm across all five reflectance pairs. This regression disqualified the build. A brief exploratory trial reducing the demonstration weight alone to 0.1 was unstable and discarded without an archived build. Version 2 kept the original demonstration weight and training seeds. It reduced both learning rates by a factor of 100 only for the additional steering batches and restored the standard rates before yaw training.

## What the scores establish

Version 2 uses fresh simulation seeds, but the [650-case grid](../../002-xrp-steering/simulation/results.json) was reused to diagnose and retest the regression. The grid is a regression check. It cannot provide an independent estimate of generalization after tuning. Direction agreement measures imitation of the teacher. Changing evaluation seeds also changes the scenes and holds, so differences in turn counts cannot be attributed to training alone.

The simulator varies turn magnitude while fixing the expected sign. It contains no reversed wheels or stalls. Neither the yaw score nor passing the grid establishes physical transfer, mapping accuracy or reliable obstacle avoidance. The forecasts concern direction only. No learned yaw output controls a motor here.

Code and documentation use [GPLv3](../../../LICENSE). The public traces and reports use [CC BY 4.0](../../DATA-LICENSE.txt). Credit Paradisiaque / Project PAI and cite the Cadence version and repository commit used.
