# 001 · XRP distance and settling

**Recorded December 19, 2026** · [Machine-readable setup and SHA-256 hashes](manifest.json) · [Original fit report](original-fit.json) · [Recomputed statistics](summary.json)

## Recordings

Each link opens the original CSV. Row numbers below count samples starting at 1, excluding the header. All positions were stationary. The robot reported motor power off and the USER button released throughout.

| Position | Approximate placement | Measured median | Measured range | Distinct values | Distance task |
|---|---|---:|---:|---:|---|
| [A · Initial](raw/usb-20261219-153354.csv) | Unmeasured | 16.34 cm | 16.01–18.59 cm | 11 | Near, rows 1–30 teach and 31–60 check |
| [B · Farther](raw/target-20261219-153640.csv) | About 40 cm | 35.40 cm | 32.01–35.41 cm | 6 | Far, rows 1–30 teach and 31–60 check |
| [C · Newly positioned](raw/target-20261219-153818.csv) | About 18 cm | 17.94 cm | 17.94–17.96 cm | 2 | All 60 check the frozen model |

![Distance by capture order for each placement and the training-derived cutoff](recordings.svg)

## What happened

1. A Mac read two reflectance channels and one ultrasonic range through USB-C from a SparkFun XRP Controller with RP2350, MicroPython 1.25.0-preview and XRPLib 2.0.0. The first batch used a direct serial reader. Later batches sampled the local dashboard. Capture intervals differed, so the horizontal axis shows sample order.
2. A fresh, **untrained navigation network** settled once per observation. It encoded each of three scalars with ten population units, using ranges 0–1 for reflectance and 0–60 cm for distance. It had one module of 24 units and five possible labels. No label triggered a physical action.
3. After A and B, a **second network** encoded distance alone with ten units over 0–60 cm, one module of 16 units and two outputs. We assigned Near to A and Far to B. The first 30 rows from each formed a fixed 60-row teaching batch. The final 30 rows from each formed a separate check batch. Both networks used seed 12, CPU, recall disabled, qualified learning enabled and a nudged step budget of 1,024.
4. The classifier matched 30 of 60 checks initially. Training used repeated supervised lessons, checking training agreement every ten lessons with a cap of 300. It reached full training agreement after 70 lessons and matched all 60 checks. We saved and reloaded the model, verifying unchanged predictions.
5. The operator moved the target again. With no further teaching, the saved model classified all 60 readings at C as Near. The CSV for C contains those live predictions. A and B predate the model, so replayed labels for those rows are reconstructed locally.
6. For comparison after collection, we computed the midpoint between the medians of the two training groups. Calling values below **25.8677 cm** Near and all others Far matched all 60 checks at A and B and called all 60 at C Near. This comparison uses no check rows to set the cutoff.

## How to interpret the measurements

The navigation network met [Cadence’s numerical settling criterion](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/life.md#qualification-and-refusal) for all 180 frames. Each took 32 sweeps out of a budget of 1,024. Median time was 2.9075 ms on the original Mac, measured around encoding, prediction and checking the result. It excludes USB, sensor acquisition and browser rendering. Different processors can give different timings.

Only three physical placements were observed. At A and B, **54 of 60** check rows repeated a distance seen in training. The two distinct values at C were new to the classifier, but both were within A’s observed range. Placement distances were approximate, without calibrated ground truth. The gap between the intended 40 cm and the measured 35.40 cm remains unexplained. We did not measure independent trial accuracy, sensor calibration, line recognition, collision avoidance or motion.

## CSV dictionary

| Field | Meaning |
|---|---|
| `time` | Mac timestamp in UTC, ISO 8601. Filenames use the Mac's local clock. |
| `left`, `right` | Raw XRPLib reflectance readings between 0 and 1. No black/white calibration was performed. |
| `cm` | Ultrasonic distance in centimetres, before encoding. |
| `powered`, `button` | Motor power and USER button states. |
| `qualified` | Whether the navigation prediction passed the recorded settling check. |
| `choice` | Untrained navigation proposal. This value is neither a human label nor an executed command. |
| `steps`, `budget` | Navigation sweeps used and available. |
| `residual`, `tolerance` | Maximum numerical residual and acceptance threshold for the navigation network. |
| `settle_ms` | Host time for navigation evaluation in milliseconds. |
| `proximity` | Live distance model class. Present only at C. |

## Reproduction and next test

From the [repository root](../../README.md), run `python inspect_data.py` to check the files, `python reproduce.py` for the CPU refit and `python experiments/001-xrp-distance/plot.py` to rebuild the chart. The chart uses the Python standard library. The [replay code](../../systems/xrp/replay.py) rebuilds the local viewer data with the refit model. The raw CSVs stay unchanged.

For a stronger test, choose a Near/Far definition and an evaluation protocol before collection. Freeze the model and cutoff, then independently reposition measured targets on both sides of the boundary. Vary angle and material, record missing echoes, and report results per placement alongside the frame counts. Release any new trial under a new ID.
