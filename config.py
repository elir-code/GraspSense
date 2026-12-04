"""
GraspSense configuration.

Every tunable number lives here so the rest of the code has no magic numbers.
Edit this file (not the modules) to retune the system.
"""

CONFIG = {
    # ------------------------------------------------------------------
    # Object class name (as the YOLO model reports it) -> grasp name.
    # Until the custom 2-class model exists, COCO "bottle" from yolo26n.pt
    # drives "power"; "bottle_cap" will start working once the custom
    # model (which has that class) is passed with --model.
    # ------------------------------------------------------------------
    "grasp_map": {
        "bottle": "power",
        "bottle_cap": "pinch",
    },

    # Grasp name -> 5 finger flexion angles in degrees when FULLY closed
    # (thumb, index, middle, ring, pinky). 0 = straight, 90 = fully bent.
    # How far the hand actually closes follows EMG effort (see "hand" below).
    "poses": {
        "open":  [0, 0, 0, 0, 0],
        "power": [60, 85, 85, 85, 85],
        "pinch": [55, 60, 0, 0, 0],
    },

    # ------------------------------------------------------------------
    # EMG
    # ------------------------------------------------------------------
    "emg": {
        "rate_hz": 500,             # sample rate every source aims for
        # SimEMG (OpenCV slider)
        "sim_rest_level": 100,      # slider start position (resting muscle)
        "sim_contract_level": 600,  # level the SPACE key jumps to
        "sim_noise_sd": 8.0,        # gaussian noise added to every sample
        "sim_tau_s": 0.04,          # envelope follows the slider with this time constant
        # ReplayEMG
        "replay_loop": True,        # restart the CSV when it ends
        # MCP3008EMG
        "spi_bus": 0,               # /dev/spidev0.0 -> bus 0, device 0
        "spi_device": 0,
        "spi_speed_hz": 1_000_000,
        "spi_mode": 0,
        "adc_channel": 0,
    },

    # Onset detection (emg/onset.py)
    # Note: the 50 ms MA stretches a short spike, so a large artifact
    # (e.g. a cable tap reaching ~600) lasting only ~10 ms can still stay above
    # on_thr for the 50 ms hold. Raise on_hold_s or k_on if that happens.
    "onset": {
        "calib_s": 10.0,       # rest recording used for mean / SD
        "ma_window_s": 0.050,  # moving-average window
        "k_on": 3.0,           # onset threshold  = mean + k_on  * SD
        "k_off": 1.5,          # release threshold = mean + k_off * SD (lower -> hysteresis)
        "on_hold_s": 0.050,    # MA must stay above onset threshold this long
        "off_hold_s": 0.050,   # MA must stay below release threshold this long
        "refractory_s": 1.0,   # after a release, no new onset for this long
        "min_sd": 2.0,         # floor for SD so a very quiet calibration can't make thresholds ~= mean
        # Squeeze calibration right after the rest one: squeeze as hard as you
        # can for mvc_s seconds. main.py uses it with --emg real only (sim and
        # replay skip it unless --mvc-s is given). See emg/onset.py.
        "mvc_s": 5.0,
        "mvc_min_above_rest": 50,  # a squeeze must reach this many counts above rest to count
        "mvc_on_frac": 0.10,   # onset threshold  >= rest + 10 % of (squeeze - rest)
        "mvc_off_frac": 0.05,  # release threshold >= rest +  5 % of (squeeze - rest)
    },

    # ------------------------------------------------------------------
    # Vision
    # ------------------------------------------------------------------
    "vision": {
        "model": "yolo26n.pt",   # .pt or TensorRT .engine
        "imgsz": 640,
        "device": None,          # None = let ultralytics choose; e.g. "cpu", "mps", 0
        "min_conf": 0.25,        # detector threshold (fusion applies its own, stricter one)
        "only_grasp_classes": True,  # ask YOLO only for classes in grasp_map
        # CSI camera (Jetson)
        "csi_sensor_id": 0,
        "csi_capture_w": 1920, "csi_capture_h": 1080, "csi_fps": 30,
        "csi_out_w": 1280, "csi_out_h": 720,
        # Video file
        "video_loop": True,
        "video_realtime": True,  # pace a video file at its own FPS
    },

    # ------------------------------------------------------------------
    # Fusion state machine
    # ------------------------------------------------------------------
    "fusion": {
        "window_s": 0.3,   # look back this far for detections at onset
        "min_conf": 0.5,   # only detections at or above this count (raw YOLO conf)
        "wait_s": 1.0,     # if nothing qualifies at onset, keep looking this long
        "min_score": 0.1,  # the winning grip's vision score must reach this, or
                           # the FSM waits (WAIT) for a clearer view instead of
                           # guessing from a near-zero score
        # Aim weighting: where on the object the hand is pointed picks the grip.
        # Assumes the camera rides on the back of the wrist at the height the
        # hand closes, so one image row (aim_row x frame height; 0.5 = middle)
        # is the grasp height. Each detection counts conf x weight, weight = 1
        # for a box centred on that row, exp(-(dy/aim_sigma)^2) otherwise, with
        # dy = row-to-box-centre distance in box half-heights. Move aim_row if
        # your camera is mounted above/below the grasp line.
        # False = the original rule: class confidence only, position ignored.
        "aim_weighting": True,
        "aim_row": 0.5,
        "aim_sigma": 1.0,
        "aim_floor": 0.1,      # weights below this count as 0
        "aim_min_half": 0.06,  # box half-height used for dy is at least this
                               # fraction of the frame height, so a small cap
                               # gets some slack when the aim is a little off
    },

    # ------------------------------------------------------------------
    # Hand output
    # ------------------------------------------------------------------
    "hand": {
        # Proportional closing while a grasp is held:
        # closure 0 at the release threshold, 1 (full pose) at
        # rest mean + full_close_above_rest ADC counts, linear in between,
        # then scaled onto [min_closure, 1] so a light contraction still
        # visibly shapes the hand. 500 above a sim rest of 100 = 600, the
        # level SimEMG's SPACE key jumps to. Used when there was no squeeze
        # calibration (sim / replay, or a squeeze too weak to count).
        "full_close_above_rest": 500,
        # With a squeeze calibration: fully closed at this fraction of your
        # squeeze (0.7 = a firm squeeze, not your hardest, closes the hand).
        "mvc_full_close": 0.7,
        "min_closure": 0.2,
        # PCA9685 servo driver
        "i2c_bus": 7,           # Orin Nano 40-pin header pins 3/5
        "i2c_address": 0x40,
        "channels": [0, 1, 2, 3, 4],  # thumb, index, middle, ring, pinky
        "pwm_hz": 50,
        # Pulse width (microseconds) at flexion 0 deg and at flexion 90 deg,
        # per finger. Swap the two numbers for a finger whose servo is mirrored.
        "open_us":   [1000, 1000, 1000, 1000, 1000],
        "closed_us": [2000, 2000, 2000, 2000, 2000],
    },

    # ------------------------------------------------------------------
    # Live output stream (stream.py), only when main.py runs with --stream
    # ------------------------------------------------------------------
    "stream": {
        "host": "0.0.0.0",   # all network interfaces, so another computer can read it
        "port": 8765,        # --stream PORT overrides this
        "queue_len": 30,     # messages kept per reader (~1 s); a slower reader loses the oldest
    },

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    "log_dir": "logs",
}
