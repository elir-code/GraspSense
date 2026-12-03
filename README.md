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
| `emg/mcp3008.py` | `MCP3008EMG`: SPI ADC read in a separate process, `multiprocessing.Queue` |
| `emg/onset.py` | `OnsetDetector`: rest calibration, 50 ms MA, hold times, hysteresis, refractory |
| `vision/source.py` | `FrameSource`: webcam / video file / CSI GStreamer pipeline |
| `vision/detector.py` | `Detector`: ultralytics YOLO (`.pt` or `.engine`) → plain `Detection` tuples |
| `fusion/state_machine.py` | `GraspFSM`: IDLE / WAIT / HOLD, aim-weighted vision score per grip type, picks the best |
| `hand/base.py` | `HandOutput`: grip + closure → 5 finger angles; `closure_from_emg()` maps effort → closure |
| `hand/sim.py` | `SimHand`: draws a 2D hand in its own window, with grip and % closed |
| `hand/pca9685.py` | `PCA9685Hand`: minimal PCA9685 driver over `smbus2`, I2C bus 7, 0x40, ch 0–4 |
| `ui.py` | live overlay: boxes, grip table, EMG bar + trace with thresholds, state, grasp |
| `session_log.py` | per-session folder with `emg.csv`, `frames.csv`, `events.csv`, `hand.csv`, `session.json` |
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
```

## Run on the Jetson Orin Nano (JetPack 7.2)

Clone this repo on the Jetson and run everything from its folder:

```bash
git clone https://github.com/<you>/graspsense-jetson.git
cd graspsense-jetson
```

### 1. Python environment: never touch OpenCV or numpy

JetPack's system OpenCV (built with GStreamer + CUDA), numpy 1.26.4 and
TensorRT are used through `--system-site-packages`. **Never** `pip install
opencv-python` (it has no GStreamer and shadows the system cv2) and never
upgrade numpy. `constraints-jetson.txt` enforces both: always pass it with `-c`.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
export YOLO_AUTOINSTALL=false        # stop ultralytics pip-installing things (main.py also sets this)
```

Install **NVIDIA's** Jetson torch + torchvision wheels for JetPack 7.2 (from
NVIDIA's *PyTorch for Jetson* page or the jetson-ai-lab pip index), not PyPI's.
Then the rest:

```bash
pip install -c constraints-jetson.txt -r requirements-jetson.txt
pip install --no-deps -c constraints-jetson.txt ultralytics ultralytics-thop
```

`ultralytics` and `ultralytics-thop` go in with `--no-deps`: ultralytics
lists `opencv-python` as a dependency and thop lists `torch`. Then check:

```bash
python -c "import numpy, cv2, torch, tensorrt; print(numpy.__version__, cv2.__file__, torch.cuda.is_available(), tensorrt.__version__)"
python -c "import cv2; print([l for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l])"
```

Expect `1.26.4`, a cv2 path under `/usr/lib/python3/dist-packages`, `True`,
and `GStreamer: YES`.

### 2. TensorRT engine (build it on the Jetson; engines are device-specific)

```bash
yolo export model=yolo26n.pt format=engine half=True imgsz=640 simplify=False
```

`simplify=False` skips ONNX simplification, which would otherwise make
ultralytics want `onnxslim` and `onnxruntime-gpu`; only `onnx` (in
requirements) and the system TensorRT are needed.

### 3. Hardware bring-up

- **SPI (MCP3008):** enable SPI1 on the 40-pin header with
  `sudo /opt/nvidia/jetson-io/jetson-io.py`, reboot. If `/dev/spidev0.0`
  doesn't appear, `sudo modprobe spidev`. Envelope → MCP3008 CH0.
- **I2C (PCA9685):** pins 3/5 are bus 7. `sudo i2cdetect -y -r 7` should show
  `40`. Add yourself to the `i2c` group (`sudo usermod -aG i2c $USER`, log out/in).
  Power the servos from their own 5–6 V supply, never from the Jetson.
- **Servo calibration:** set each finger's `open_us` / `closed_us` in
  `config.py` (pulse width at 0° and 90° flexion; swap them to mirror a servo).
- **CSI camera:** `gst-launch-1.0 nvarguscamerasrc ! fakesink` should run;
  if not, `sudo systemctl restart nvargus-daemon`.

Bring hardware in one piece at a time; everything else stays simulated:

```bash
python main.py --camera csi --model yolo26n.engine                 # camera + TensorRT only
python main.py --camera csi --model yolo26n.engine --emg real      # + real EMG
python main.py --camera csi --model yolo26n.engine --emg real --hand real   # everything
```

Over SSH, the windows need a display: run from the Jetson's desktop, or
`export DISPLAY=:0` with a monitor attached.

## Logs

Each run writes `logs/YYYYmmdd-HHMMSS/`:

| file | columns | notes |
|------|---------|-------|
| `emg.csv` | `t, value` | every sample; replayable with `--emg replay` |
| `frames.csv` | `t, cls, conf, x1, y1, x2, y2` | one row per detection; frames with no detection get one row with empty `cls` |
| `events.csv` | `t, event, detail` | `start, camera, calibrated, onset, release, predict, state, wait_timeout, recalibrate, camera_end, stop`; `camera` gives the frame size, each `predict` lists the vision score of every grip type and the rule (`aim` / `class`) |
| `hand.csv` | `t, grasp, closure, thumb, index, middle, ring, pinky` | one row each time the hand moves (≥ 1° change) |
| `session.json` | — | command line, config snapshot, wall-clock time matching `t_monotonic_start` |

All `t` are `time.monotonic()` seconds, so the three CSVs line up directly.
The useful number for "before contact" is in `events.csv`: the `predict` row
comes at the same `t` as its `onset` (or later, after a WAIT).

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
- **Hand closes too much / too little for your effort** → `hand.full_close_above_rest`
  (counts above rest for 100 % closed) and `hand.min_closure` (closure right at
  onset). These are set for the sim; retune them on the real MyoWare.
- **Grip poses** (`poses`) are the *fully closed* shapes; closure scales
  between `open` and them.
- **Custom 2-class model:** train with class names `bottle` and `bottle_cap`
  (the keys of `grasp_map`), then `--model best.pt` or its `.engine`. Nothing
  else changes.
