# How the learning study was measured

One host computer ran three Cadence networks on CPU. One battery-powered XRP supplied measurements and executed single-wheel commands over the enrolled Bluetooth LE connection. The controller ran a temporary MicroPython program with XRPLib 2.0.0. No control code is needed to reproduce these data.

## Three different questions

| Component | Inputs | Output | Learning in this run |
|---|---|---|---|
| Steering | Two reflectances, sonar and clockwise bearing error | Binary left wheel, right wheel and arm slots | Frozen after 100 updates on the 28 synthetic examples in experiment 002 |
| Direction forecast | The same four inputs before an issued pulse | Still, left or right | An independent copy with a fourth slot receives the IMU category after each verified turn |
| Range forecast | Two reflectances and sonar | Next return in one of three bands | A separate network initialized from two measured floor examples scores the last forecast before teaching the newly observed band |

The new output slots in the direction learner and its frozen comparator start with zero incoming weights. The first index wins ties, giving Still. Yaw at least +0.25° counts as left and at most −0.25° counts as right. Positive yaw is counterclockwise. The rule baseline follows the requested direction beyond ±5°. The repeat baseline is unavailable until the first measured turn. The learner sees only verified responses, so a rule that predicts the commanded direction benefits from this selection. Future work should include stalls and wrong-direction outcomes as a separate evaluation set.

The range thresholds are 2 cm and 1 cm below the initial armed echo, with equality going to the higher band. The forecast at one frame is scored at the next, with a gap over 650 ms starting a new segment. The last pending forecast of each segment receives no label. The surprise-based learner can accept an observation without changing any weights. Both learning networks leave the three actuator targets open. No learned update changes the steering network.

## From an echo to a movement

The host polls the stationary XRP, estimates pose from yaw and signed encoder increments and projects the echo from the estimated axle center. Each fresh reading enters the map. The planner counts sampled one-degree sectors to the left and right in a ±12° fan, selects a goal and assigns an angular error. A fixed Cadence model has to settle and return a matching one-wheel vote. The host and board can veto it. This is a constrained, model-assisted steering task. The planner, motion limits and timing are written in ordinary code.

The first decision is due at ten seconds, followed by 25-second intervals. Each accepted pulse requests 28% for 100 ms on one wheel. The XRP cuts effort, observes a 160 ms coast and reports before and after samples. Measured drive time includes shutdown and must be at most 120 ms. No straight, reverse or arm action is available. One physical USER start opens a 300-second observation window, with a second press latching cancellation. Sequence numbers expire, a pulse consumes its poll, and movement cannot be repeated automatically after a lost acknowledgement. The final fraction of a second is spent stopped.

The preflight requires twenty consecutive readings with a spread of at most 3 cm. The host requires six consecutive stationary returns within 3 cm of the reference and with at most 3 cm of spread before each turn. The last on-board return following a turn becomes the next reference. Every reading still has to be inside the 50–100 cm envelope. The signed yaw, wheel counts, tilt, floor reflectance, link, USER and switch checks remain independent of Cadence. A single front sonar cannot establish clearance at the sides, behind the robot or at an edge.

## Reading the files

- [Session metadata](raw/session.json) lists limits, the steering checkpoint digest, on-board code digests and local source hashes. The first [rejected start](raw/rejected-start.json) and [interrupted preflight](raw/interrupted-preflight.json) are separate from the observation window. Both ended before any motion command. The exact cause of each interruption was unavailable.
- [Screening](raw/screening.json) retains every check from the final setup. [Preflight](raw/preflight.json) repeats its final twenty entries. These do not count toward the study duration.
- [Timeline](raw/timeline.jsonl) has one JSON object for each stationary observation. Sequence 0 is the initial post-start sample, with no separate poll round trip. Relative host elapsed time uses a monotonic clock. Relative wall time in microseconds supplies the interval used by the range learner. Board time in milliseconds is relative to the initial reading. Negative board times refer to preflight.
- [Dispatch](raw/dispatch.json) contains the prediction recorded before each command. [Feedback](raw/feedback.json) joins each decision to measured encoder deltas, IMU readings and a learning record using the poll number. Left and right count fields are ordered by physical side. [Holds](raw/holds.json) retain the votes that the host withheld. [Incomplete](raw/incomplete.json) is reserved for commands missing a verified outcome.
- The sum of changed weight counts across lessons includes repeated entries. The hashes link successive recorded weight states. Replay checks the chain, refits the models and compares the decisions and updates with the recording. The evidence supports reproducibility. It cannot independently authenticate the radio transport or physical motion.
- Absolute timestamps, radio identifiers, private paths and binary checkpoints are excluded. Code and documentation use GPLv3. Data and charts use CC BY 4.0 with credit to Paradisiaque / Project PAI.
