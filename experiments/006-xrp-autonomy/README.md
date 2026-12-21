# 006 · Can Cadence choose the XRP’s movements and learn from them?

**Yes, within a small supervised test.** A 268-neuron Cadence brain on the host selected 18 actions over Bluetooth Low Energy. Its weights changed after every decision. An offline control reproduced the same actions with actor updates disabled. This run demonstrates a working feedback loop. It provides no evidence yet that the updates improved navigation.

[Interactive replay](replay.html) · [Measured trace](trace.json) · [Results](summary.json) · [Nursery comparison](COMPARISON.md) · [Cadence repository review](UPSTREAM.md) · [Timing measurements](BENCHMARK.md)

Download the folder and open the HTML file in a browser. The replay needs no connection to a robot. The probability readouts come from the recorded decisions. The [activation display](activity.json) reconstructs the instant of each choice by replaying the observations, before applying that step’s feedback. Positions are schematic.

![Estimated wheel path, projected front echoes and individual polls over 30 seconds](projection.svg)

## The physical run

On December 21, 2026, one attended start opened a 30-second window. The operator supervised at the power switch. The XRP checked each request locally, zeroed its wheel drivers between movements and acknowledged shutdown. The host logged 30.005 seconds including the final stationary wait. The board permit lasted at most 30 seconds. There was no preset action order and no teacher during the physical session.

| Observation | Result |
|---|---|
| Front sensor polls | 106, plus initial and movement boundary readings |
| Cadence proposals | 14 forward, 3 right, 0 left, 1 stop |
| Executed | 17 pulses, 1 voluntary pause, 0 vetoes |
| Summed drive intervals | 1.724 s at a commanded 28% effort |
| Final wheel counts | Left +332, right +267 |
| Estimated axle travel | 9.65 cm using the mean wheel distance |
| Final heading | 8.41° clockwise relative to the start, including drift |
| Front echo | 91.29 cm initially and 81.29 cm on the last poll |
| Shortest poll | 56.48 cm, bracketed by 90.84 and 90.14 cm |

The [XRP wheel geometry](https://docs.wpilib.org/en/latest/docs/xrp-robot/getting-to-know-xrp.html) gives a nominal 6 cm wheel diameter and 585 counts per revolution. Movement estimates assume no slip. We did not independently measure the path or identify the reflectors. The sonar only observes the front. A single echo cannot establish side or rear clearance. The chart projects the returns along the beam center from the axle midpoint. Unknown space remains unknown.

The board required three recent polls, a fresh stationary check, an echo above 40 cm and at most 100 cm, and at least 45 cm for forward travel. It checked wheel counts, tilt, heading, button, power and link state. The limit of 930 summed absolute encoder counts corresponds to about 15 cm of estimated axle travel. The session used 599 counts. The observed echoes never reached either near limit. This did not test avoidance near an obstacle, a 10–12 cm following distance, left steering in this session, or unrestricted room exploration. The servo stayed out of the action set.

## What chose the action?

1. [The nursery](autonomy.py) built a new Cadence network with 44 sensory inputs, two modules, one observer group, four categorical actions, 268 neurons and 7,840 synapses. Its weights were trained on 96 synthetic examples over 120 batch updates. Stop and forward lessons came first, followed by interleaved turns and mirrored examples. A saved checkpoint was reloaded before use. Four separate copies interacted with the simulated body from [004](../004-xrp-mapping/) as validation. Their updates did not enter the physical run.
2. The live policy received the minimum and spread of the last three front echoes, the two reflectance readings, yaw relative to the start, and four forecasts. Each forecast adds a running action-specific distance change to the nearest echo. These estimates are ordinary arithmetic outside the network. They update from observed pulses with a clipped change and a 25% weight on the latest observation. They cannot directly sense an object to either side.
3. Cadence 0.110.1 `Brain.act` sampled the settled motor probabilities at temperature 0.32. The action order is forward, left, right and stop. Each choice was sent over the enrolled Bluetooth link. A board veto can withhold action but cannot choose another direction. Stop is a one-decision pause. The map did not steer the policy.
4. The host measured each returned outcome. For a pulse the reward was 0.8 times estimated progress in cm capped at 0.5, plus 0.25 for a newly visited 1.5° heading bin, minus 0.16 per cm below 50 cm. A voluntary stop earned 0.3 below 46 cm or −0.12 otherwise. A veto would have earned −0.65. Rewards were clipped to ±1. This design favors forward movement in an open scene. It cannot directly measure room coverage.
5. `Brain.learn` received the reward, an episode-end flag and the immediate resulting observation. A pause used the refreshed stationary reading. The host saved a checkpoint after every update. The foreground viewer showed the host brain’s activation, its latest probabilities and the measured response.

## How strong is the evidence?

The [public trace](trace.json) contains relative poll times, inputs, sampled choices, probabilities, solver residuals, raw before and after readings, signed encoder changes, measured drive times, reward, temporal-difference error and hashes of the network’s weight arrays. The hashes cover the weight array only. Device identities, local clock times, executable board programs and checkpoints stay private. We matched the trace to all 18 private dispatches, 18 board responses, 18 feedback records and 19 checkpoints. This is an auditable experiment record, without independent radio capture or external pose tracking.

On the recording host, refitting from the published seed reproduced every sampled decision and all 18 weight transitions bit for bit. The final model retained 160/160 greedy matches on the same synthetic evaluation set. The [comparison](COMPARISON.md) shows why that figure overstates deployment readiness. The teacher’s turn examples already identify the more promising direction. Initial robot forecasts tie. With those forecasts substituted, greedy agreement fell to 124/160.

The paired control disabled only actor weight and bias learning. Memory, critic updates, random draws and the external distance estimates remained active. With the same observations it made the same 18 choices. The largest absolute probability change was **0.0993 percentage point**. A causal benefit to decision quality remains unproven. We would have stopped the comparison at the first differing action, since later observations would no longer describe that alternate choice.

On 17 pulses the action-specific forecast’s mean absolute error was 2.12 cm against 2.47 cm for repeating the recent minimum. Median errors were 0.11 and 0.60 cm. The single low echo strongly affects both means. This tiny correlated sample cannot establish general accuracy.

## Reproduce offline

Install the [repository requirements](../../requirements.txt) and run these commands from this folder.

```sh
python -B reproduce.py
python -B compare.py
python -B -m unittest discover -v
```

Use `python -B reproduce.py --strict` for bit-identical weight digests on the original CPU stack. Ordinary replay checks measured responses, the recorded hash chain, actions and numerical agreement within tolerance. Hardware and numerical libraries can change floating-point digests. Run `python -B benchmark.py` separately for local timings. The optional `project.py` and `replay.py` rebuild the SVG and HTML. The tests check the [file manifest](manifest.json). Keep the sibling experiments when extracting the package.
