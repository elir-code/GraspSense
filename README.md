# GraspSense

Forearm EMG + camera object detection predict a prosthetic grasp **before
contact**. The camera keeps track of what's in front of the hand and scores
every grip type (power, pinch) from what it saw in the last 0.3 s. When the
EMG shows a contraction onset, the best-scoring grip is chosen and held until
the muscle relaxes. While it's held, **how far the hand closes follows how
hard you contract**.

- **camera → which grip** (vision score per grip type, 0–1, weighted by
  where on the object the hand is pointed)
- **EMG → when** (onset / release) **and how much** (closure 0–100 %)

Every hardware piece has a simulated twin, so the whole pipeline runs on a
laptop:

| piece  | simulated                          | real (Jetson)                         |
|--------|------------------------------------|---------------------------------------|
| EMG    | `--emg sim` slider, `--emg replay` CSV | `--emg real` MCP3008 on SPI       |
| camera | `--camera webcam`, `--camera video`    | `--camera csi` (GStreamer)        |
| model  | `yolo26n.pt` (PyTorch)             | `yolo26n.engine` (TensorRT FP16)      |
| hand   | `--hand sim` drawn hand            | `--hand real` PCA9685 servos          |

```
camera ─► YOLO ─► detections (t, cls, conf, box) ──────────┐
                                                           ▼
EMG 500 Hz ─► onset detector ─► onset / release ─► fusion state machine ─► hand
              (calib, MA, hysteresis)              IDLE → WAIT → HOLD
```

## Files

| file | what it does |
|------|--------------|
| `config.py` | **every tunable number**: grasp map, poses, onset params, fusion window, hardware addresses |
| `main.py` | CLI flags, builds the pieces, runs one loop per camera frame |
| `emg/base.py` | `EMGSource` interface: `samples()` generator in a thread, `drain()` per frame |
| `emg/sim.py` | `SimEMG`: OpenCV slider + noise + 40 ms lag; SPACE toggles contraction |
| `emg/replay.py` | `ReplayEMG`: plays a `(t, env)` CSV at its original speed |
| `emg/mcp3008.py` | `MCP3008EMG`: SPI ADC read in a separate process, `multiprocessing.Queue`; `python -m emg.mcp3008` checks the wiring |
| `emg/onset.py` | `OnsetDetector`: rest calibration (+ squeeze calibration with real EMG), 50 ms MA, hold times, hysteresis, refractory |
| `vision/source.py` | `FrameSource`: webcam / video file / CSI GStreamer pipeline |
| `vision/detector.py` | `Detector`: ultralytics YOLO (`.pt` or `.engine`) → plain `Detection` tuples |
| `fusion/state_machine.py` | `GraspFSM`: IDLE / WAIT / HOLD, aim-weighted vision score per grip type, picks the best |
| `hand/base.py` | `HandOutput`: grip + closure → 5 finger angles → servo pulses (`servo_pulses_us()`); `closure_from_emg()` maps effort → closure |
| `hand/sim.py` | `SimHand`: draws a 2D hand in its own window, with grip, % closed and the servo pulse each finger would get |
| `hand/pca9685.py` | `PCA9685Hand`: minimal PCA9685 driver over `smbus2`, I2C bus 7, 0x40, ch 0–4 |
| `ui.py` | live overlay: boxes, grip table, EMG bar + trace with thresholds, state, grasp |
| `session_log.py` | per-session folder with `emg.csv`, `frames.csv`, `events.csv`, `hand.csv`, `session.json` |
| `stream.py` | `OutputStream`: with `--stream`, live outputs as JSON over HTTP for a simulation to read |
| `analyze_session.py` | turns a session folder into `summary.txt`, `grasps.csv` (one row per onset) and `session.png` |
| `tests/test_offline.py` | logic checks with synthetic timestamps (no camera, no GUI) |

## Run on a Mac (everything simulated)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-mac.txt
.venv/bin/python -m tests.test_offline      # logic checks, ~1 s
.venv/bin/python main.py                    # webcam 0, sim EMG, sim hand, yolo26n.pt
```

`yolo26n.pt` downloads automatically on first run. macOS asks for camera
permission for your terminal the first time.

What you'll see: three windows. **GraspSense** (camera + overlay),
**SimEMG** (the effort slider) and **SimHand**.

1. For the first 10 s the banner says *CALIBRATING – relax*: leave the slider
   alone (use `--calib-s 3` to shorten it while testing).
2. Hold a bottle in front of the webcam so it crosses the dashed
   **grasp height** line. Its box turns green when conf ≥ 0.5 and shows its
   aim weight (e.g. `x0.96`); the **grip table** (bottom-left) shows the
   `power` vision score rising, marked *best now*. A box far above or below
   the line gets `x0.00` and doesn't count.
3. Press **SPACE** (or drag the slider up). ~50–100 ms later the state goes
   to **HOLD / POWER** and the sim hand closes.
4. **Drag the slider** while holding: the hand closes more or less with it.
   Just above the onset threshold it's 20 % closed (the grip shape is
   visible), at 350 about 60 %, at 600 (where SPACE jumps) 100 %.
5. Press SPACE again (or drag the slider down) to relax → release → **IDLE**, hand opens.
   For 1 s after a release a new onset is ignored (refractory).
6. Contract with no bottle in view → **WAIT**; show the bottle within 1 s to
   get HOLD, otherwise it times out back to IDLE.

The **effort slider is in ADC counts (0–1023)**, the same units the real
MCP3008 reports for the EMG envelope voltage (1 count ≈ 3.2 mV with a 3.3 V
reference). The numbers only mean something relative to your own rest
calibration.

Keys (with any OpenCV window focused): `q`/`Esc` quit, `c` recalibrate,
`SPACE` toggle contraction (sim EMG only).

Other simulated inputs:

```bash
.venv/bin/python main.py --camera video --video clip.mp4         # video file, paced at its FPS, loops
.venv/bin/python main.py --emg replay --replay logs/<session>/emg.csv   # replay a recorded session
.venv/bin/python main.py --device mps                            # Apple GPU for YOLO
.venv/bin/python main.py --mvc-s 5                               # try the squeeze calibration (SPACE during it)
```

## Run on the Jetson Orin Nano (JetPack 7.2)

Bring it up in this order; each step only adds one piece, and everything not
yet added stays simulated.

### 1. Get the code

```bash
git clone https://github.com/elir-code/graspsense.git
cd graspsense
```

Later, `git pull` in that folder picks up changes pushed from the Mac.

### 2. Python environment: never touch OpenCV or numpy

JetPack's system OpenCV (built with GStreamer), numpy 1.26.4 and TensorRT are
used through a venv made with `--system-site-packages`. **Never** `pip install
opencv-python` (it has no GStreamer and shadows the system cv2) and never
upgrade numpy. `constraints-jetson.txt` enforces both: always pass it with `-c`.

If `~/yolo-env` already exists (torch, ultralytics and the numpy pin
installed), just add this repo's hardware packages and stop ultralytics from
pip-installing things on its own (it tries to during `yolo export`):

```bash
echo 'export YOLO_AUTOINSTALL=false' >> ~/.bashrc && source ~/.bashrc
pip install -c constraints-jetson.txt -r requirements-jetson.txt
```

Setting up from scratch instead:

```bash
python3 -m venv --system-site-packages ~/yolo-env
source ~/yolo-env/bin/activate
echo 'source ~/yolo-env/bin/activate' >> ~/.bashrc
echo 'export YOLO_AUTOINSTALL=false' >> ~/.bashrc
pip install -c constraints-jetson.txt torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -c constraints-jetson.txt -r requirements-jetson.txt
pip install --no-deps -c constraints-jetson.txt ultralytics ultralytics-thop
```

`ultralytics` and `ultralytics-thop` go in with `--no-deps`: ultralytics
lists `opencv-python` as a dependency and thop lists `torch`. Then check:

```bash
python -c "import numpy, cv2, tensorrt; print(numpy.__version__, cv2.__file__, tensorrt.__version__)"
python -c "import cv2; print([l for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l])"
python -c "import torch; print((torch.ones(2, device='cuda') * 2).sum().item())"
```

Expect `1.26.4`, a cv2 path under `/usr/lib/python3/dist-packages`,
`GStreamer: YES` and `4.0` (a real GPU computation; `torch.cuda.is_available()`
alone can say True on a broken install). A warning about compute capability
8.7 is harmless.

### 3. TensorRT engine (build it on the Jetson; engines are device-specific)

```bash
yolo export model=yolo26n.pt format=engine half=True imgsz=640 simplify=False
python -c "import numpy; print(numpy.__version__)"     # must still be 1.26.4
```

`yolo26n.pt` downloads on first use, so the Jetson needs internet once. The
export takes a few minutes and writes `yolo26n.engine`. `simplify=False` skips
ONNX simplification, which would otherwise make ultralytics want `onnxslim`.

### 4. Camera + YOLO (EMG and hand still simulated)

Run from a terminal on the Jetson's desktop (the windows need it; over SSH
prefix the command with `DISPLAY=:0`):

```bash
python main.py --camera csi --model yolo26n.engine
```

The same three windows as on the Mac appear; the camera window shows the FPS
and the inference time. If the camera won't open:
`sudo systemctl restart nvargus-daemon` (only one program can hold it).

### 5. Wire the MyoWare through the MCP3008

The Jetson has **no analog inputs**, so the MyoWare's ENV output goes into an
MCP3008 ADC, which the Jetson reads over SPI. Everything runs on **3.3 V**:
never use the 5 V pins (2, 4), or ENV can rise above what the MCP3008 and the
header take.

| from | to (Jetson 40-pin header) |
|------|---------------------------|
| MyoWare `+` | pin 17 (3.3 V) |
| MyoWare `-` | pin 9 (GND) |
| MyoWare `ENV` | MCP3008 pin 1 (CH0) |
| MCP3008 pin 16 (VDD) and pin 15 (VREF) | pin 1 (3.3 V) |
| MCP3008 pin 14 (AGND) and pin 9 (DGND) | pin 6 (GND) |
| MCP3008 pin 13 (CLK) | pin 23 (SPI SCK) |
| MCP3008 pin 12 (DOUT) | pin 21 (SPI MISO) |
| MCP3008 pin 11 (DIN) | pin 19 (SPI MOSI) |
| MCP3008 pin 10 (CS) | pin 24 (SPI CS0) |

MCP3008 pin 1 is the one next to the notch/dot. SPI must be enabled once with
`sudo /opt/nvidia/jetson-io/jetson-io.py` (`spi1 (19,21,23,24,26)`), then a
reboot; if `/dev/spidev0.0` is missing, `sudo modprobe spidev`.

Check the wiring before running the pipeline:

```bash
sudo ~/yolo-env/bin/python -m emg.mcp3008
```

Relaxed it should sit low (roughly 0–100); squeezing should push it up. Stuck
at 1023 means the MyoWare gain screw is too high; jumping randomly over the
whole range means an SPI wire is wrong or CH0 is floating.

### 6. Real EMG + camera, simulated hand (no arm needed)

This is the full pipeline with only the hand simulated: the MyoWare and the
camera drive the 2D **SimHand** window, which also shows the servo pulse
each finger would get from the PCA9685 (the same numbers `--hand real` sends,
logged in `hand.csv`).

```bash
sudo -E ~/yolo-env/bin/python main.py --camera csi --model yolo26n.engine --emg real --stream
```

1. **Relax** for 10 s (*CALIBRATING - relax your arm*).
2. **Squeeze as hard as you can** and hold for 5 s (*SQUEEZE HARD*), then
   relax. This sets how hard you need to squeeze for a fully closed hand
   (70 % of that squeeze) and keeps the onset/release lines clear of rest, so
   muscle tone doesn't start a grasp. The EMG panel then shows `mvc` and the
   level; `no squeeze: c redo` means the squeeze was too weak to use (press
   `c` to redo both steps), `mvc 1023: lower gain` means the MyoWare gain
   screw is too high.
3. Hold a bottle in view and contract: **HOLD / POWER**, and the hand closes
   as far as you squeeze. Relax to release.

Add `--no-aim` if the camera isn't mounted on the wrist today (on a stand, or
in your hand): the grip then comes from detection confidence alone instead
of the object's height in the image.

`/dev/spidev0.0` and `/dev/i2c-7` need root, so this runs the venv's Python
with `sudo` (plain `sudo python3` would miss the venv's packages); `-E` keeps
the display settings so the windows still open. Over SSH, first run
`export DISPLAY=:0 && xhost +SI:localuser:root` so root may draw on the
Jetson's screen. Session logs made under sudo belong to root:
`sudo chown -R $USER logs` tidies that up.

For demos: use the top power mode (MAXN SUPER, `sudo nvpmodel -q` shows the
current one), `sudo jetson_clocks` for full clocks, and close the browser:
CPU and GPU share the 8 GB of memory.

### 7. Servos

- **I2C (PCA9685):** pins 3/5 are bus 7. `sudo i2cdetect -y -r 7` should show
  `40` (it also answers on `70`; ignore that). Power the servos from their own
  6 V supply into the PCA9685's V+ terminal, never from the Jetson, and join
  that supply's ground to the Jetson's.
- **Calibration:** set each finger's `open_us` / `closed_us` in `config.py`
  (pulse width at 0° and 90° flexion; swap them to mirror a servo). Commands
  never go outside that range. On exit the hand opens and all outputs switch off.

```bash
sudo -E ~/yolo-env/bin/python main.py --camera csi --model yolo26n.engine --emg real --hand real
```

Add `--stream` to any of these to watch the outputs live from another
computer (see below).

## Logs

Each run writes `logs/YYYYmmdd-HHMMSS/`:

| file | columns | notes |
|------|---------|-------|
| `emg.csv` | `t, value` | every sample; replayable with `--emg replay` |
| `frames.csv` | `t, cls, conf, x1, y1, x2, y2` | one row per detection; frames with no detection get one row with empty `cls` |
| `events.csv` | `t, event, detail` | `start, camera, squeeze, calibrated, onset, release, predict, state, wait_timeout, recalibrate, camera_end, stop`; `camera` gives the frame size, `calibrated` the thresholds (and `mvc` after a squeeze), each `predict` lists the vision score of every grip type and the rule (`aim` / `class`) |
| `hand.csv` | `t, grasp, closure, thumb, index, middle, ring, pinky, thumb_us … pinky_us` | one row each time the hand moves (≥ 1° change): flexion angles, then the servo pulse widths (sent, or with the simulated hand, the ones that would be sent) |
| `session.json` | — | command line, config snapshot, wall-clock time matching `t_monotonic_start` |

All `t` are `time.monotonic()` seconds, so the three CSVs line up directly.
The useful number for "before contact" is in `events.csv`: the `predict` row
comes at the same `t` as its `onset` (or later, after a WAIT).

### Reading a session

```bash
python analyze_session.py                        # newest session in logs/
python analyze_session.py logs/20261204-153012   # a given one
```

This writes three files into the session folder and prints the summary:

- `summary.txt`: EMG sample rate and largest gap, calibration (rest, squeeze,
  thresholds), camera FPS, detections per class, and one line per onset.
- `grasps.csv`: one row per EMG onset, with the result (`grasp`, `no object
  seen`, `released before an object was seen`), grip, object, vision score,
  onset → grip latency, hold time and how far the hand closed. The `intended`
  column is left empty: write in what you actually reached for, then count
  the matches to get the prediction accuracy.
- `session.png`: EMG with its thresholds, onsets and releases; detection
  confidence per class; hand closure. Each held grip is shaded in its own
  colour in all three panels.

Times are in seconds since the session started. The figure needs matplotlib,
which ultralytics already installs. The figure is only saved, never shown, so
it also works over SSH.

**Copying logs from the Jetson to the Mac.** `logs/` isn't in git. Put both
machines on the same Wi-Fi (for example the phone hotspot), run `hostname -I`
on the Jetson to get its address, then on the Mac:

```bash
scp -r 'USER@JETSON_IP:graspsense/logs/*' ~/Desktop/GraspSense/graspsense-jetson/logs/
```

Keep the quotes: without them zsh tries to expand the `*` on the Mac. You can
also copy `~/graspsense/logs` to a USB stick from the Jetson's file manager.

## Live outputs for a simulation (`--stream`)

`--stream` serves the pipeline's outputs over the network while it runs, so a
simulation (or anything else) can follow along live. Works the same on the Mac
and the Jetson, with any backends:

```bash
python main.py --stream                 # port 8765; --stream 9000 for another
curl -N http://<jetson-ip>:8765/        # from another computer on the same network
```

`hostname -I` on the Jetson prints its IP. Every camera frame (~30 per
second) each reader gets one line, `data: {...}` with a JSON object, then a
blank line (Server-Sent Events, plain HTTP, standard library only):

| field | meaning |
|-------|---------|
| `t` | `time.monotonic()` of the frame, same clock as the logs |
| `state` | `IDLE` / `WAIT` / `HOLD` |
| `grasp`, `object` | grip sent to the hand (`open` when not holding) and the class that chose it |
| `closure` | 0–1, how far the hand is closed toward that grip |
| `pulses_us` | `{"thumb": us, ...}`, the servo pulse widths for those angles |
| `angles` | `{"thumb": deg, "index": ..., "middle", "ring", "pinky"}`, 0 = straight, 90 = fully bent |
| `emg` | `value` (newest raw sample), `ma`, `rest`, `on_thr`, `off_thr`, `calibrated`, `phase` (`rest` / `squeeze` / `done`), `mvc`, `active` |
| `vision` | `scores` per grip type (0–1) and the `best` one |
| `detections`, `frame` | boxes `{cls, conf, box: [x1, y1, x2, y2]}` in pixels of a `[w, h]` frame |
| `events` | `[t, name, detail]` rows logged since the last message (onset, release, predict, ...) |

Reading it:

```python
import json, urllib.request
for line in urllib.request.urlopen("http://<jetson-ip>:8765/"):
    if line.startswith(b"data: "):
        msg = json.loads(line[6:])          # msg["angles"], msg["state"], ...
```

```js
new EventSource("http://<jetson-ip>:8765/").onmessage = (e) => {
  const msg = JSON.parse(e.data);
};
```

Several readers can connect at once. A reader that can't keep up loses old
messages rather than slowing the hand. Anyone on the same network can read
the stream (it only sends, never accepts commands).

## Tuning (all in `config.py`)

- **False onsets at rest** → raise `onset.k_on` or `onset.on_hold_s`. The 50 ms
  moving average stretches short spikes, so a large ~10 ms artifact can still
  pass the 50 ms hold.
- **Release chatters** → lower `onset.k_off` (wider hysteresis gap).
- **Wrong object picked** → raise `fusion.min_conf` or shorten `fusion.window_s`.
- **Aim weighting** (`fusion.aim_weighting`, on by default) decides the grip by
  *where* the hand is pointed: the camera is assumed to sit on the back of the
  wrist at the height the hand closes, so one image row (`aim_row`, 0.5 =
  middle) is the grasp height. Each detection counts `conf × weight`, where the
  weight is 1 for a box centred on that row and falls off with the distance in
  box half-heights (`aim_sigma`); below `aim_floor` it counts 0. A small box
  (the cap) is measured as if it were at least `aim_min_half` × frame height
  tall in half-height (0.06), so a slightly-off aim still counts for it. If
  your camera sits above or below the grasp line, move `aim_row` until the
  dashed line crosses the spot the fingers close on. `False` gives the
  original rule: class confidence only, position ignored.
- **Closes on a guess / waits too often** → `fusion.min_score` (0.1): the
  winning grip's vision score must reach it, otherwise the state goes to WAIT
  and keeps looking. The grip table draws a tick at this score. In simulated
  reaches (Realistic conditions) 0.1 together with `aim_min_half` 0.06 cut
  wrong grips on the cap from 28 % to 1 %, at the cost of more "no decision"
  on the bottle's shoulder. Lower it if the hand waits too often; 0 restores
  "any score > 0 wins".
- **Hand closes too much / too little for your effort** → with real EMG,
  `hand.mvc_full_close` (fraction of your calibration squeeze that closes the
  hand fully, 0.7); without a squeeze calibration (sim, replay) or after a
  weak one, `hand.full_close_above_rest` (counts above rest). `hand.min_closure`
  is the closure right at onset.
- **Grasps start from muscle tone / never release on the real MyoWare** →
  `onset.mvc_on_frac` / `mvc_off_frac` (onset and release lines as a fraction
  of the squeeze above rest), and redo the calibration with `c` if your arm
  wasn't fully relaxed. `onset.mvc_s` sets the squeeze length; `--mvc-s 0`
  skips it.
- **Grip poses** (`poses`) are the *fully closed* shapes; closure scales
  between `open` and them.
- **Custom 2-class model:** train with class names `bottle` and `bottle_cap`
  (the keys of `grasp_map`), then `--model best.pt` or its `.engine`. Nothing
  else changes.
