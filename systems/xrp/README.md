# XRP sensor lab

This adapter records real XRP sensors and lets you teach navigation labels on a computer. It sends no commands to wheels or servos. The first trial used a **SparkFun XRP v1 RP2350** with XRPLib 2.0.0, connected by USB-C to a Mac. Other controllers and operating systems have not been tested with the physical device.

## Inspect the first trial offline

Follow the [root setup](../../README.md) from the repository root. Run `python reproduce.py` first to rebuild the Near/Far classifier and replay files. Anyone can run that command without an XRP. Only the optional live tools below use USB.

## Record a stationary trial

1. Keep motor power **off**. Connect one XRP by USB data cable. Use an idle MicroPython prompt with XRPCode and other serial clients closed. Check the [controller guide](https://docs.sparkfun.com/SparkFun_XRP_Controller/hardware_overview/) and [XRPLib installation check](https://open-stem.github.io/XRP_MicroPython/installation_check.html) for setup.
2. From the repository root, activate the environment and run `python -m systems.xrp.app --open`. The dashboard listens on this computer at `http://127.0.0.1:8791/`. Use only one dashboard server. Close an earlier lab before switching copies.
3. Face the two silver transducers toward a broad, flat object. Note the actual distance from the sensor face using a ruler, the angle and material. Keep the scene fixed. Record a trial **before** adding navigation lessons if you want to compare against the untrained network.
4. In a second terminal at the repository root with the environment active, run `python -m systems.xrp.capture`. It requests 60 distinct frames from that server. A capture may be partial after a USB error or timeout. Log the interruption and keep the raw file. Move the target between trials, then repeat.
5. Stop the server with Ctrl-C when finished. Review the local files under `systems/xrp/data/`. They are ignored by Git. Follow the [contribution guide](../../CONTRIBUTING.md) before sharing.

For direct serial acquisition without the dashboard, stop the server first and run `python -m systems.xrp.observe`. This is the acquisition path used for the first recording. It omits the distance prediction column. Both paths load any local teaching examples for navigation. Use a fresh checkout when an untrained state is essential.

## Optional label exercise

Slide wide black tape on light paper under the two reflectance sensors. Look for a change on each side. Teach Stop with no tape, Left or Right with tape on that side only, and Forward with both sensors on tape and more than 30 cm clear. With both on tape and a target 15–25 cm ahead, Signal labels a possible future arm gesture. Test new poses before teaching more.

The dashboard stores your examples and navigation checkpoints locally. The distance model from experiment 001 stays fixed. An untrained navigation proposal is arbitrary, even when it settles. The recorded experiment included no navigation lessons.

## Files

- [xrp.py](xrp.py) opens the idle controller and evaluates temporary sensor code in RAM.
- [pilot.py](pilot.py) implements the navigation network and supervised examples.
- [learn_distance.py](learn_distance.py) fits the two-class network on the published A and B recordings only. New captures do not silently enter that training set.
- [app.py](app.py) serves the [dashboard](dashboard.html). [capture.py](capture.py) samples its sensor stream. [observe.py](observe.py) uses serial directly.

If the lab goes offline, close other serial programs, verify motor power is off and reconnect the USB data cable. The original session needed one USB reconnection after all three recordings were saved.
