# Cadence in Physical Systems

An open lab notebook for testing [Cadence](https://github.com/muellerberndt/cadence) with physical sensors. We publish the recordings, the procedure and the code needed to check each result. The first system is an **XRP robot** connected over USB to a Mac.

[Read experiment 001](experiments/001-xrp-distance/) · [Browse all 180 readings](experiments/001-xrp-distance/raw/) · [Report a replication](https://github.com/Paradisiaque/cadence-physical-systems/issues/new?template=replication.yml)

## 001 · Can Cadence settle on physical sensor input?

On December 19, 2026, we held an XRP stationary with motor power off and recorded three positions of a target. A Cadence network took both reflectance values and the ultrasonic distance as inputs. **All 180 readings settled** in 32 sweeps each. The median prediction time on the Mac was **2.91 ms**. Settling means the network reached its numerical tolerance. Its navigation outputs were untrained.

![Three groups of 60 distance measurements with medians of 16.34, 35.40 and 17.94 cm. A cutoff at 25.87 cm separates the middle group from the other two.](experiments/001-xrp-distance/recordings.svg)

A **separate distance classifier** learned Near and Far from the first 30 readings at each of the first two positions. We saved it before moving the target again.

| Method | Correct on remaining readings at the original positions | Near calls at the new position |
| --- | ---: | ---: |
| Cadence before teaching | 30/60 | Unmeasured |
| Cadence after teaching | 60/60 | 60/60 |
| Cutoff at 25.87 cm, calculated from training readings | 60/60 | 60/60 |

**What limits this result?** There were three physical placements. Among the 60 checks at the original positions, 54 repeated a training distance exactly. The fresh placement produced just two distinct readings, both within the first position’s range. A simple cutoff did as well as Cadence. The next test should use independently positioned targets near the decision boundary. We have yet to test learned steering or navigation in motion.

## Check the results without a robot

Clone this repository, or download the source and open a terminal in its root directory. Use Python 3.12. The first command after entering the folder checks the CSV hashes, readings and baseline using only the standard library.

```sh
git clone https://github.com/Paradisiaque/cadence-physical-systems.git
cd cadence-physical-systems
python3.12 inspect_data.py
```

For the complete CPU replay, create a local environment and run the following commands on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

The replay rebuilds both networks, verifies the original fit report and checks the new placement against the classifications recorded live. It never opens a serial connection. [See the automated checks](https://github.com/Paradisiaque/cadence-physical-systems/actions/workflows/reproduce.yml).

## Run an experiment

- [Set up an XRP and record a new trial](systems/xrp/). This version reads sensors and accepts teaching labels. It has no motor or servo commands.
- [Review the protocol and column definitions](experiments/001-xrp-distance/README.md). The navigation choice and the distance classification come from different networks.
- [Contribute a replication, a failed trial or a different physical system](CONTRIBUTING.md). New local recordings stay out of Git by default.

## Credits and reuse

This is an independent Project PAI experiment by [Paradisiaque](https://github.com/Paradisiaque). Bernhard Mueller created [Cadence](https://pypi.org/project/cadence-net/0.110.1/). The first run used `cadence-net==0.110.1` on CPU.

Code and documentation are under [GPLv3](LICENSE). The published sensor data, result tables, JSON reports and plot are under [CC BY 4.0](experiments/DATA-LICENSE.txt). [Attribution and citation instructions](experiments/README.md) include a credit line you can copy.
