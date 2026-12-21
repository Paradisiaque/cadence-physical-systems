# Follow the XRP experiments

Start in the repository root. Training and replays require no XRP, Bluetooth, hardware permissions, private logs or credentials. Downloading dependencies and build tools uses the network. The recorded replays and simulations then run locally.

## Watch first

- Play the [3D nursery video](media/spatial-nursery.mp4) after downloading the repository. The [rendering notes](media/) explain how the video connects the training records and the simulation. The [training trace](media/training.json) records decisions on the same 214 examples at 35 points during learning. Those scores describe training, while the memory and stopping tests use separate observations.
- Open [the 30-second Bluetooth recording](experiments/006-xrp-autonomy/replay.html) from a downloaded checkout. Scrub the timeline to see recorded sonar, yaw, action probabilities and feedback. The 268 activations are reconstructed by replaying the observations through the original model.
- Open [the spatial nursery replay](experiments/007-xrp-spatial/replay.html) to compare true simulator geometry with the separate locations remembered by Cadence. The first held-out room is shown, including a missed stop.
- To watch the [3D room simulation](experiments/005-xrp-navigation/), run `python -m http.server 8000 --bind 127.0.0.1 --directory experiments/005-xrp-navigation` and open [localhost](http://127.0.0.1:8000/). This earlier virtual robot uses a steering network and a bearing planner.

GitHub displays HTML source. Open the downloaded files locally to interact with them.

## Rebuild from the included source

Use CPython 3.12. On macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ./vendor/cadence-net -r requirements.txt ./systems/xrp-host
python -B vendor/verify.py --installed
python -m cadence_xrp demo
python -B follow.py 007
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. The remaining Python commands are the same. The original measurements used macOS on Apple silicon. CPU and library differences can affect convergence and exact hashes.

The [bundled Cadence source](vendor/CADENCE.md) builds the full Python distribution used here. [The XRP host](systems/xrp-host/) includes the brain integration, simulated devices, viewers and historical board code. The [verification script](vendor/verify.py) compares every installed library file with the published manifest.

## Train a new local copy

```sh
python -B experiments/007-xrp-spatial/spatial_experiment.py --output outputs/spatial
```

Choose a fresh output directory. The script trains on teacher examples, gathers policy-selected observations in synthetic rooms and gives corrective lessons. It saves and reloads a candidate with an empty map before evaluating it. The run writes the checkpoint, per-room results, a recorded-data comparison, trajectory and a standalone replay to that directory. The output directory is ignored by Git.

Inspect [the model](experiments/007-xrp-spatial/cadence_xrp/spatial.py), [teacher](experiments/007-xrp-spatial/spatial_nursery.py), [room physics](experiments/007-xrp-spatial/spatial_room.py) and [controls](experiments/007-xrp-spatial/spatial_experiment.py). Keep the original seeds for replication. For a new study, use separate training and evaluation seeds and disclose any changes in the teacher or sensors. Avoid selecting the best performing room for evaluation.

### Check the video’s training record

On the original CPU setup, the following command repeats the lessons, checks all recorded predictions and requires the same final weight digest. It reads the local Cadence source. A different CPU can produce rounding differences.

```sh
python -B media/record_training.py
```

## Check the complete series

```sh
python -B follow.py all --host-tests
```

The runner stops on the first failing command. For just one study, replace `all` with its three-digit ID. The individual [experiments](experiments/) include methods, limitations and the corresponding data. Experiment 001 writes generated files under ignored local data. The other standard replays verify their results against the archive. A set of optional host tests needs the original laboratory checkpoints and will report skips on a new machine.

The recorded physical trials and virtual runs test different things. In 006 the same sampled choices occurred with actor learning disabled. In 007 spatial memory reduced simulated contact on these seeds, with two missed stop probes. No hardware command is part of this guide.
