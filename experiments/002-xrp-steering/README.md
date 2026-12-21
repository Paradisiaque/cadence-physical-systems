# 002 · XRP steering and Bluetooth replay

**Recorded December 21, 2026** · [Measurements](raw/) · [Results](summary.json) · [Setup and SHA-256 hashes](manifest.json) · [Replay code](reproduce_steering.py)

**One supervised session produced two very small turns.** A host computer ran a trained Cadence network and sent accepted actions over Bluetooth Low Energy (BLE) to a battery-powered XRP. The two active wheels registered 16 and 17 counts. The IMU reported turns in the expected directions. The operator found it easier to hear the motors than to see the chassis move. There was no independent measurement of angle or distance.

The goals and order were fixed in advance. Application code required a qualified network choice with the expected wheel and arm outputs for each phase. A disagreement would end the test. The network did not choose the route, and its weights stayed frozen during the physical session.

## What the XRP recorded

| Requested heading | Error at decision | Cadence choice | Slots, left / right / arm | Signed counts, left / right | IMU yaw change | Board interval |
|---|---:|---|---|---|---:|---:|
| −10° | −10.000° | Left | 0 / 1 / 0 | 0 / +16 | +1.26470° | 101 ms |
| +10° | +11.26689° | Right | 1 / 0 / 0 | +17 / 0 | −1.47438° | 102 ms |

Headings are clockwise from the initial direction. The IMU measures positive yaw counterclockwise. Each error equals the requested heading plus the change in yaw since the initial reading. The measured turn spans the immediate before and after samples, including coast. The two 10° goals were cues for single short pulses. Neither turn reached its requested angle.

The operator approved the session and pressed USER once. The controller allowed up to three pulses at 28% effort, with a nominal 100 ms request and a 160 ms coast interval. The board measured elapsed time through motor shutdown. Both intervals exceeded the nominal request by 1–2 ms and fell within the separate 120 ms acceptance limit. Arm output stayed off.

**Forward was withheld before a third vote.** The application required 40–49.039 cm and alignment within 2° of the starting heading. Alignment was 0.2047°, but the final range was 58.19588 cm. This explains the hold without attributing a Stop decision to Cadence.

### Which records count as evidence?

| File | Distinct observations | Use in replay |
|---|---:|---|
| [BLE preview](raw/ble-preview.csv) | 5 | Three hypothetical errors per frame, −10°, +10° and 0°. All 15 archived votes match. None was dispatched. |
| [Stationary preflight](raw/preflight.csv) | 20 | Reflectance, range, yaw, power, button and encoders. The replay recomputes 40 left/right checks. These rows contain no archived votes. |
| [Turns and outcome](raw/turns.json) | 5 | One initial sample plus two before/after pairs. The first after sample also supplied the next decision. Both recorded votes and signed responses pass the replay checks. |

These 30 observations represent one setup. The **17 matching archived votes** measure reproducibility of the model outputs. Only two received physical responses. Agreement cannot establish a success rate for future runs.

![Five measured echoes projected from a short estimated path. The final bearing is about 0.2 degrees clockwise.](physical-map.svg)

[SurveyMap](survey_map.py) estimates the axle midpoint from the mean wheel counts and changes in yaw. It assumes 585 counts per revolution, 6 cm wheels, constant curvature and no slip. The projected returns assume a single ray from the axle. The estimate ends about 0.53 cm ahead of the start. Sensor offset, beam width, slip and gyro drift can all affect this estimate. Unobserved space is unknown.

## What the steering network learned

[Steering](steering.py) uses a Cadence CPU network with 278 neurons, 8,176 directed synapses, two modules of 32 and 24 units, and an eight-unit observer. It encodes two reflectance values, front sonar and a relative heading error in 46 inputs. Three binary outputs represent left wheel, right wheel and arm. Each cue starts from a reset network state.

The seed-12 fit uses 100 supervised updates on [28 synthetic examples](simulation/lessons.json) weighted to balance classes. A qualified prediction reaches a numerical residual of at most 0.0003 and produces a recognized slot pattern. Qualification alone says nothing about whether travel is safe.

### Synthetic checks

The [shuffled grid](simulation/results.json) tests five reflectance pairs absent from training, ten distances and thirteen errors. Some distances and angles overlap the training values. The reference rule labels ranges at or below 35 cm Stop. For ranges of at least 40 cm, errors of −5° or less mean Left, +5° or more mean Right, and absolute errors up to 2° mean Forward. The intervening margins are unscored.

| Method | Agreement with reference labels | Mean recall across four classes |
|---|---:|---:|
| Cadence steering | 650/650 | 100% |
| Always Stop, the most frequent training label | 260/650 | 25% |
| Rule that generated the labels | 650/650 | 100% |

The grid measures agreement with a simple rule on selected inputs. A perfect score provides no evidence of an advantage over the rule or of reliable physical navigation.

In a separate [simulated room](simulation/course.json), the model chose 16 left, 16 right and 22 forward steps, then Stop at observation 55. Estimated travel in this simulation was 51.25 cm. In [another run](simulation/missed-echo.json), dropping the ninth echo triggered a stop before inference. The room model omits wheel slip, robot footprint, braking, communication delays and real sonar beam geometry.

![Simulation with 55 projected echoes and a curved estimated path.](simulation/course-map.svg)

### Companion simulations

[Companion replay](companion_replay.py) runs separate models. The five-action demonstration repeats five training poses with simulated feedback and matches all five choices. A virtual stripe follower ends with six stationary signal frames. Neither demonstration tests a physical servo.

For front-range forecasting, two measured, power-off floor examples initialize a separate model. Subsequent readings, turns, motion and lag are simulated. A hand-written controller uses the forecast, current range and recent closing rate to propose movement. A baseline repeats the previous range band.

| Simulated speed | Correct next-band forecasts | Repeat baseline | Correct forecasts at band changes | Final distances after coast |
|---|---:|---:|---:|---|
| 1.8 cm/s | 63/83 | 80/83 | 0/3 | 11.52, 11.28, 11.32 cm |
| 10 cm/s | 4/7 | 5/7 | 0/2 | 8.00 cm, run ended on first heading |

The baseline scored higher at both speeds. The model missed every band transition. At the higher speed the simulated robot overshot the 10–12 cm target by 2 cm. The physical session did not test sustained distance control or autonomous exploration.

## Verify without hardware

Use Python 3.12. From the repository root on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B experiments/002-xrp-steering/reproduce_steering.py
python -B -m unittest discover -s experiments/002-xrp-steering -v
```

The default command checks ten file hashes, refits the model and recomputes every JSON result. It compares counts, labels, slots and qualification exactly, allowing floating-point tolerances of 1e−7 relative and 1e−9 absolute. [Physical replay](replay_physical.py) checks the recorded and recomputed residuals against the same threshold and compares solver steps. Original host latencies are retained as observations. The public code has no actuator connection.

To regenerate the derived JSON, maps and manifest in a working copy, append `--generate` to the reproduction command. This replaces the reference hashes, so verify first. The three raw files stay unchanged.

### Data conventions and provenance

- `left` and `right` are normalized reflectance readings. `cm` is measured front range. `counts` are signed left/right encoder values. Inside each move, `counts` and `yaw_delta` describe the change between the before and after packets.
- `elapsed_ms` and `yaw_deg` are relative to the first sample in each series. The preview uses the host clock. Preflight and turns share a board-clock origin and encoder baseline. Preview cues are hypothetical errors applied independently to each frame.
- Public records omit device identifiers, absolute timestamps, board ticks, absolute IMU heading and unrelated digests. The recorded checkpoint SHA-256 identifies the model used in the survey. The replay retrains from published lessons. It cannot authenticate the original BLE exchange, verify the private checkpoint bytes or independently measure motion.

## Credit and reuse

Paradisiaque / Project PAI, *Cadence in Physical Systems*, experiment 002, version 1.0.0. Code and documentation use [GPLv3](../../LICENSE). Public measurements, tables, JSON results and maps use [CC BY 4.0](../DATA-LICENSE.txt). Credit the [experiment and commit](../README.md) and cite Bernhard Mueller’s [Cadence 0.110.1](https://pypi.org/project/cadence-net/0.110.1/) separately.
