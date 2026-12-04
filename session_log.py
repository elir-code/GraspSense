"""
SessionLog: one folder per run, logs/YYYYmmdd-HHMMSS/, containing

  emg.csv     t, value                         every EMG sample (~500 rows/s)
  frames.csv  t, cls, conf, x1, y1, x2, y2     one row per detection; a frame
                                               with no detections gets one row
                                               with empty cls, so frame timing
                                               is always recoverable
  events.csv  t, event, detail                 start, camera (frame w/h),
                                               calibrated, onset, release,
                                               predict, state, wait_timeout,
                                               recalibrate, stop
  hand.csv    t, grasp, closure, thumb, index, middle, ring, pinky,
              thumb_us, index_us, middle_us, ring_us, pinky_us
                                               every time the hand moves
                                               (angles in degrees of flexion,
                                               then the servo pulse widths the
                                               PCA9685 sends, or would send
                                               with the simulated hand)
  session.json  command line, config snapshot, and the wall-clock time that
                matches t_monotonic_start (to convert t to real time later)

All t columns are raw time.monotonic() seconds, the same clock every part of
the pipeline uses, so the three files line up exactly.

emg.csv can be fed straight back in with --emg replay --replay .../emg.csv.
"""
import csv
import json
import os
import time
from datetime import datetime


class SessionLog:
    def __init__(self, root, config, argv):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(root, stamp)
        os.makedirs(self.dir, exist_ok=True)

        with open(os.path.join(self.dir, "session.json"), "w") as f:
            json.dump({
                "argv": argv,
                "wall_clock_start": datetime.now().isoformat(),
                "t_monotonic_start": time.monotonic(),
                "config": config,
            }, f, indent=2, default=str)

        self._files = []
        self._emg = self._open("emg.csv", ["t", "value"])
        self._frames = self._open("frames.csv", ["t", "cls", "conf", "x1", "y1", "x2", "y2"])
        self._events = self._open("events.csv", ["t", "event", "detail"])
        self._hand = self._open("hand.csv", ["t", "grasp", "closure",
                                             "thumb", "index", "middle", "ring", "pinky",
                                             "thumb_us", "index_us", "middle_us", "ring_us",
                                             "pinky_us"])
        self._last_flush = time.monotonic()
        print(f"[SessionLog] writing to {self.dir}")

    def _open(self, name, header):
        f = open(os.path.join(self.dir, name), "w", newline="")
        self._files.append(f)
        w = csv.writer(f)
        w.writerow(header)
        return w

    def emg(self, samples):
        self._emg.writerows((f"{t:.6f}", v) for t, v in samples)

    def frame(self, t, detections):
        if not detections:
            self._frames.writerow([f"{t:.6f}", "", "", "", "", "", ""])
        for d in detections:
            self._frames.writerow([f"{t:.6f}", d.cls, f"{d.conf:.3f}", *d.box])

    def hand(self, t, grasp, closure, angles, pulses=None):
        self._hand.writerow([f"{t:.6f}", grasp, f"{closure:.3f}", *angles,
                             *(pulses or [""] * len(angles))])

    def event(self, t, name, detail=""):
        if isinstance(detail, dict):
            detail = " ".join(f"{k}={v}" for k, v in detail.items())
        self._events.writerow([f"{t:.6f}", name, detail])
        print(f"[{t:10.3f}] {name:13s} {detail}")
        self.flush()   # events are rare and important: flush now

    def flush(self, every_s=0.0):
        now = time.monotonic()
        if now - self._last_flush >= every_s:
            for f in self._files:
                f.flush()
            self._last_flush = now

    def close(self):
        for f in self._files:
            f.close()
