# Experiment index

| ID | Date | Hardware | Question | Status |
|---|---|---|---|---|
| [001](001-xrp-distance/) | 2026-12-19 | SparkFun XRP RP2350 | Can a network settle on three sensor inputs and a separate network distinguish two distance groups? | Stationary pilot, three placements |
| [002](002-xrp-steering/) | 2026-12-21 | Battery-powered XRP over BLE | Do two learned steering proposals correspond to signed encoder and IMU responses? | One supervised session, two small turns, forward withheld. Separate simulations. |
| [003](003-xrp-learning/) | 2026-12-21 | Battery-powered XRP over BLE | Did online predictors outperform simple baselines? | One five-minute window, 630 observations, 3 turns and 9 holds |
| [004](004-xrp-mapping/) | 2026-12-21 | Battery-powered XRP over BLE | What do the echoes show after simulation training? | One minute, 175 polls, 3 turns, 9 holds and two distance bands |
| [005](005-xrp-navigation/) | 2026-12-21 | Simulation only | How does the virtual XRP choose a route through a furnished room? | Eight sonar sweeps, 420 decisions and a 9.14 m virtual route with a 3D replay |
| [006](006-xrp-autonomy/) | 2026-12-21 | Battery-powered XRP over BLE | Does a nursery-trained Cadence brain select and update its own actions? | 18 decisions in 30 seconds, 9.65 cm estimated, same choices with actor weights frozen |
| [007](007-xrp-spatial/) | 2026-12-21 | Simulation and offline replay | Does Cadence retain obstacle locations after turning away? | 96/96 directional probes with memory, 48/96 with it cleared. Two missed stops. No deployment. |

## Data attribution

The sensor recordings, experiment metadata, JSON results, result tables and generated plots in this repository are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The [full license](DATA-LICENSE.txt) is included. Credit the source, link the license and indicate any changes. Code and documentation use the [repository’s GPLv3 license](../LICENSE).

Suggested credit for the first experiment

> Paradisiaque / Project PAI (2026). [Cadence in Physical Systems, experiment 001 — XRP distance and settling](https://github.com/Paradisiaque/cadence-physical-systems/tree/main/experiments/001-xrp-distance). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Suggested credit for the steering experiment

> Paradisiaque / Project PAI (2026). [Cadence in Physical Systems, experiment 002 — XRP steering and Bluetooth replay](https://github.com/Paradisiaque/cadence-physical-systems/tree/main/experiments/002-xrp-steering). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Suggested credit for the learning study

> Paradisiaque / Project PAI (2026). Cadence in Physical Systems, experiment 003 — XRP Bluetooth learning study. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Suggested credit for the mapping study

> Paradisiaque / Project PAI (2026). Cadence in Physical Systems, [experiment 004 — XRP sonar mapping after simulation training](https://github.com/Paradisiaque/cadence-physical-systems/tree/main/experiments/004-xrp-mapping). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Suggested credit for the navigation simulation

> Paradisiaque / Project PAI (2026). Cadence in Physical Systems, [experiment 005 — Virtual XRP room navigation](https://github.com/Paradisiaque/cadence-physical-systems/tree/main/experiments/005-xrp-navigation). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Suggested credit for the autonomous control study

> Paradisiaque / Project PAI (2026). Cadence in Physical Systems, experiment 006 — XRP nursery and Bluetooth control. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Suggested credit for the spatial study

> Paradisiaque / Project PAI (2026). Cadence in Physical Systems, experiment 007 — Cadence spatial memory nursery. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The Three.js files distributed with the viewer retain their [upstream license](005-xrp-navigation/vendor/LICENSE).

When reporting a replication, include the commit hash you used and cite the [Cadence version](https://pypi.org/project/cadence-net/0.110.1/) separately. See the [contribution guide](../CONTRIBUTING.md).
