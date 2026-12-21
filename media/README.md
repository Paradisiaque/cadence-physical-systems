# Teaching the XRP to remember

[![A simulated XRP with one front sensor and a map of past echoes](spatial-nursery.png)](https://github.com/user-attachments/assets/1aec3155-f129-4ea9-a717-5eafecc892f3)

[Watch the 44-second film](https://github.com/user-attachments/assets/1aec3155-f129-4ea9-a717-5eafecc892f3) · [MP4 file](spatial-nursery.mp4) · [Read experiment 007](../experiments/007-xrp-spatial/) · [Download the interactive replay](../experiments/007-xrp-spatial/replay.html)

The front sonar reads **99.91 cm** in both lessons. What should the robot do if it previously saw a nearby surface on its left? What if it saw that surface on its right? The film follows Cadence as it learns this distinction, then replays its decisions in a room it has never seen. Everything shown is simulated.

| Time | What to watch |
|---|---|
| 0–10 s | A mirrored pair from the [training record](training.json). The score tracks agreement with the same 214 teacher labels at 35 checkpoints over 144 updates. It rises from 71 to 213 matches. The final training set also includes 62 examples from development runs, giving 269 matches out of 276 in total. |
| 10–34 s | [Room 8100](../experiments/007-xrp-spatial/trajectory.json), selected in advance. The learned weights stay frozen. The map starts empty and changes as new echoes arrive. |
| 34–40 s | At decision 115 Cadence turns right at 37.66 cm despite a 40 cm stop threshold. It stops at decision 116 with a 35.86 cm reading. These are front ranges, distinct from clearance around the robot. |
| 40–44 s | Across [16 unseen rooms](../experiments/007-xrp-spatial/report.json), contact occurred in zero rooms with memory and four when the map was cleared before every reading. Two of 96 separate stop probes failed. |

### Reading the scene

The 3D view uses the simulator's room boundaries, obstacles and true poses. The teal trail follows the simulated robot. The policy has no access to that floor plan or true position. On the right, the arrow follows the robot's estimate from yaw and wheel counts. Green squares mark the recorded centers of active 8 cm echo cells. Blank space is unknown. The orange line shows the nearest valid front return from three polls.

The replay compresses time and slows down at the missed stop. Each moving decision covers six simulated 100 ms pulses. The renderer replays all 690 movement pulses in the [seeded simulator](../experiments/007-xrp-spatial/spatial_room.py) and checks the position and heading at every decision against the archived trace. It converts the reconstructed encoder counts to wheel angles using 585 counts per revolution. The model moves smoothly between pulse poses while the sensor readout, map and choice stay at the preceding decision. The animated beam illustrates range and direction. Its glow, the cutaway wall heights and the studio backdrop are visual aids. This experiment provides no evidence of safe physical operation.

### Rebuild the film

Keep the repository layout intact. Run the following commands from this directory using Python 3.12, Node.js 24 on the command path and a desktop OpenGL 3.3 driver that supports standalone contexts and 4× multisampling.

```sh
python3.12 -m venv "$HOME/.venvs/cadence-media"
source "$HOME/.venvs/cadence-media/bin/activate"
python -m pip install -r requirements.txt
python -B render.py
```

The last command replaces the poster and silent MP4 in this directory. To inspect selected frames without replacing either file, run `python -B render.py --preview "$HOME/cadence-preview"` instead. Rendering uses local files only and requires no browser or robot.

* [scene.mjs](scene.mjs) prepares the [XRP geometry](../experiments/005-xrp-navigation/xrp-model.js) and room meshes with the repository's copy of Three.js. No npm installation is needed.
* [stage.py](stage.py) renders perspective views, shadows, the trail and sonar beam in OpenGL. [render.py](render.py) overlays the map and captions, then pipes 1,056 frames to FFmpeg through imageio-ffmpeg. The output is H.264, 1280 × 720 at 24 fps, 4:2:0, with fast start enabled.
* [record_training.py](record_training.py) reruns the instrumented nursery with the vendored Cadence source. Run `python -B record_training.py` to compare the result with the included training record. Use `python -B record_training.py --generate` to replace that record. This step is optional for rendering.

The published render was tested on macOS with Avenir Next and Menlo. The fallback uses DejaVu Sans and DejaVu Sans Mono where Pillow can find them. Fonts, graphics drivers and encoders can change output pixels and file size on other machines.
