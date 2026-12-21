# 003 · Can Cadence learn from the XRP during a Bluetooth run?

**The five-minute recording completed. The robot barely moved.** It made three small turns during the first minute, then held the remaining nine steering decisions. The host kept receiving measurements and scoring predictions. The operator reported seeing no activity during the later part of the run.

[Interactive replay](replay.html) · [Measurements](raw/) · [Scores](summary.json) · [Methods and field definitions](protocol.md) · [Checksums](manifest.json)

Download the repository and open `replay.html` locally to scrub through the observations. The replay works offline. Each turn marker links a prediction made before a pulse to feedback measured afterward. Each hold marks a decision that produced no motor command.

## What happened on December 21, 2026

The session lasted 300.005 seconds. It captured 630 stationary observations spanning 299.223 seconds, plus six immediate before/after measurements for the turns. The median Bluetooth poll round trip was 125 ms. A single local USER start covered all twelve decisions. The XRP acknowledged shutdown. Two earlier setup attempts ended before motion. The archive includes both interruptions.

A deterministic map planner supplied each goal. A 278-neuron Cadence network on the Mac read the floor sensors, sonar and goal error. Its slots selected left wheel, right wheel and arm. Physical movement required a matching, qualified output and separate host and board checks. The [dispatch record](raw/dispatch.json) precedes each [measured outcome](raw/feedback.json). The original steering weights stayed fixed. Two separate Cadence networks learned online.

| Elapsed | Cadence choice | Slots | Left / right counts | IMU change | Drive interval | Forecast before pulse |
|---|---|---|---|---|---|---|
| 10.05 s | Right | 1 / 0 / 0 | 13 / 0 | −1.068° | 101 ms | Still |
| 35.25 s | Left | 0 / 1 / 0 | 0 / 18 | +1.262° | 102 ms | Still |
| 60.00 s | Left | 0 / 1 / 0 | 0 / 19 | +2.431° | 102 ms | Left |

The three intervals totaled **305 ms**. Encoder geometry puts the estimated axle travel at **0.81 cm**. The arm received no commands. There was no external pose measurement. This run cannot establish reliable exploration, obstacle avoidance or 10–12 cm distance control.

## Why the robot stopped moving

Immediately before the third turn the sonar measured 56.63 cm. Immediately afterward it measured **92.61 cm**. The program used that single reading as the reference for every subsequent turn. The next seven readings had a median of 56.63 cm. Both clusters recur. In all, 51 of 630 stationary readings exceeded 80 cm. The recording cannot identify the reflecting surfaces or establish which distance was correct.

The controller required the latest six readings to agree within 3 cm and to lie within 3 cm of the reference. All nine later decisions failed the second condition. Seven windows had less than 0.06 cm of internal spread. Only two also failed the spread check. The logged message “Unstable range” combined two different causes. No additional pulse was sent.

A useful next experiment would compare a single post-turn echo with several stationary echoes against independently measured targets. Keep the robot stationary when returns disagree and evaluate the reference estimate before any new physical trial. These observations cannot predict the path the XRP would have followed after an additional turn.

## Did learning improve predictions?

| Prediction task | Online Cadence | Frozen copy | Repeat last | Requested direction rule |
|---|---|---|---|---|
| Measured turn direction | 1/3 | 0/3 | 1/2 | 3/3 |
| Next range band | 628/629 | 0/629 | 629/629 | — |
| Next band on a transition | No transitions | No transitions | No transitions | — |

The yaw learner accepted three measured lessons and changed 4,256 weight entries per lesson. The same weights can change more than once. The range learner changed 3,616 entries on one update. Every stationary echo fell into the same upper band (at least 55.6323 cm), including the distant returns. The high range score is therefore a poor measure of distance tracking. The simple repeat predictor got every scored band right. The frozen copies had untrained prediction slots.

The measured weight changes establish that training ran. With only three verified turns, one range class and one supervised observation window, **these results do not demonstrate better navigation or a predictive advantage over the simple baselines**.

![Projected echoes along the estimated XRP path](map.svg)

The map uses wheel counts and IMU yaw. Outside the three measured turn intervals the IMU accumulated −6.89° of yaw change while the encoder counts held steady between movements. Possible gyro drift is large compared with the individual turns. The two clusters of points are projections of sonar measurements, with unknown sensor offset and no independent location reference. Blank space remains unknown.

## Reproduce without a robot

From the repository root, with the [pinned dependencies](../../requirements.txt) installed, run

```sh
python -B experiments/003-xrp-learning/reproduce_study.py
python -B -m unittest discover -s experiments/003-xrp-learning -v
```

The verifier checks hashes, rebuilds the map and goals, refits the steering model from [experiment 002](../002-xrp-steering/), replays predictions in chronological order and checks the recorded weight digest chain. Initial checkpoints and radio identifiers stay private. Offline verification can establish internal consistency and reproduce predictions. It cannot prove a physical origin independently of the recorded evidence.
