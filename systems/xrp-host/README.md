# Cadence XRP host

This is the Python host used for the XRP experiments. It runs Cadence on a computer, reads the robot over Bluetooth Low Energy or USB, and contains the source for the supervised motion experiments. An XRP is unnecessary for training and replay.

## Start without hardware

From the repository root, activate a Python 3.12 virtual environment and run

```sh
python -m pip install ./vendor/cadence-net ./systems/xrp-host
python -B vendor/verify.py --installed
python -m cadence_xrp demo
python -B systems/xrp-host/bench/check.py
python -B -m unittest discover -s systems/xrp-host -q
```

The demo fits a five-action brain on synthetic inputs. The [bench evidence](bench/) summarizes 15 returned pulses, wiring changes and the limits of the servo evidence. Tests use simulated devices. Tests requiring private stand, floor or checkpoint records skip when those records are absent. The public experiment commands in the [replication guide](../../REPLICATE.md) use the included data.

## Follow the signal

| Question | Source |
| --- | --- |
| How do reflectance, sonar, IMU, encoders and command history become wheel and servo proposals? | [XRPBrain](cadence_xrp/network.py) and [synthetic examples](cadence_xrp/offline.py) |
| How does the host select the device? | [Connection logic](cadence_xrp/connection.py), [Bluetooth](cadence_xrp/bluetooth.py), [USB](cadence_xrp/usb.py) |
| How does a five-outcome window inform the next adjustment? | [Memory](memory_learning.py) and [wheel learning](wheel_learning.py) |
| What does a forecast do during a teaching session? | [Range](study_range.py), [yaw](yaw_study.py) and [viewer](study_view.py) |
| Which model drove experiment 006? | [Nursery and reward learner](autonomy.py), [host](roam_run.py), [on-board checks](roam_board.py), [live 3D view](roam_view.py) |
| Which model remembers echoes? | [SpatialBrain](cadence_xrp/spatial.py) and the [offline nursery](../../experiments/007-xrp-spatial/) |
| Where are the other environments? | [Virtual course](course.py), [range rehearsal](range_rehearsal.py), [exploration](explore_sim.py), [pulse simulator](sim_transfer.py) and [spatial room](spatial_room.py) |
| What powers the 3D viewer? | [Viewer](theater.py) and [asset sources and licenses](theater/ASSETS.md) |

Use the experiment folders for reproducible studies. Some earlier utilities depend on lab-specific calibration files. Recorded-run launchers and local archive exporters retain explicit unavailable markers for private bindings, timestamps and evidence checks. They cannot replay the original authorization. The publishable recordings and independent refits are in [experiments](../../experiments/).

## Inspect the spatial model

After running the nursery with `--output outputs/spatial` from the repository root, use this offline example. The observation is synthetic. This example has no actuator calls.

```python
from cadence_xrp.spatial import SpatialBrain

agent = SpatialBrain.load("outputs/spatial/candidate.npz")
agent.observe(dict(cm=72.0, left=.53, right=.58, yaw=0.0, counts=[0, 0]))
print(agent.decide(), agent.hits())
```

The learner receives eight body-relative sectors from the brain's native Cadence map. Reloading a trained checkpoint starts from a blank map. The four-action spatial policy has **no servo output**. Its stop decisions failed two of 96 controlled tests. It has no deployment authorization and the physical study launcher still uses the earlier 006 policy.

## Device boundaries

The hardware modules are included for inspection and replication planning. They can move physical hardware. Importing the package and running the offline commands above does not open a connection. The lab used XRP MicroPython with XRPLib 2.0.0, Motor 3 on the left, Motor R on the right and Servo 1. An existing controller can be enrolled by the owner over USB with motor power off. The host stores the local binding under ignored data. Bluetooth is preferred after enrollment. USB fallback applies at initial connection. An interrupted motion never fails over or retries on another link.

Keep bindings, approvals, private logs and checkpoints out of Git. The front sensor cannot verify side, rear or floor-edge clearance. No simulation or archived permit authorizes physical movement.
