"""
OnsetDetector: turns the raw EMG envelope into "onset" / "release" events.

Pipeline, one sample at a time via update(t, value):

1. Calibration: the first `calib_s` seconds (the user is told to relax) are
   collected; mean and SD of those raw samples set the thresholds:
       on_thr  = mean + k_on  * SD     (onset)
       off_thr = mean + k_off * SD     (release, lower -> hysteresis)
   SD of the raw samples is used (not of the moving average), which is the
   conservative, conventional choice; `min_sd` stops a near-silent
   calibration from putting the thresholds right on top of the mean.

2. A moving average over the last `ma_window_s` (50 ms ~ 25 samples).

3. Onset: MA stays above on_thr continuously for `on_hold_s` (50 ms).
   Release: MA stays below off_thr continuously for `off_hold_s`.
   Because off_thr < on_thr, noise hovering around one threshold can't
   make the output chatter.

4. Refractory: after a release, no new onset can fire for `refractory_s`.

Event times are the time of the sample that completed the hold, i.e. the
moment the detector became sure, which is what a real-time system can act on.
"""
from collections import deque

import numpy as np


class OnsetDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.recalibrate()
        self._ma_buf = deque()   # (t, value) inside the MA window
        self._ma_sum = 0.0
        self.ma = 0.0

    # ------------------------------------------------------------------
    def recalibrate(self):
        """Throw away thresholds and record a fresh rest baseline."""
        self.calibrated = False
        self._calib_vals = []
        self._calib_t0 = None
        self.mean = self.sd = None
        self.on_thr = self.off_thr = None
        self.active = False              # True between onset and release
        self._above_since = None
        self._below_since = None
        self._refractory_until = -1.0
        self.calib_progress = 0.0        # 0..1, for the UI

    # ------------------------------------------------------------------
    def _update_ma(self, t, v):
        self._ma_buf.append((t, v))
        self._ma_sum += v
        while self._ma_buf and self._ma_buf[0][0] <= t - self.cfg["ma_window_s"]:
            _, old = self._ma_buf.popleft()
            self._ma_sum -= old
        self.ma = self._ma_sum / len(self._ma_buf)

    def update(self, t, v):
        """
        Feed one sample. Returns None, or one of:
          ("calibrated", {"mean":..., "sd":..., "on_thr":..., "off_thr":...})
          ("onset", {"ma":...})
          ("release", {"ma":...})
        """
        self._update_ma(t, v)
        c = self.cfg

        # --- 1. calibration ------------------------------------------
        if not self.calibrated:
            if self._calib_t0 is None:
                self._calib_t0 = t
            self._calib_vals.append(v)
            elapsed = t - self._calib_t0
            self.calib_progress = min(1.0, elapsed / c["calib_s"])
            if elapsed < c["calib_s"]:
                return None
            vals = np.asarray(self._calib_vals, dtype=float)
            self.mean = float(vals.mean())
            self.sd = max(float(vals.std()), c["min_sd"])
            self.on_thr = self.mean + c["k_on"] * self.sd
            self.off_thr = self.mean + c["k_off"] * self.sd
            self.calibrated = True
            self._calib_vals = []
            return ("calibrated", {"mean": round(self.mean, 2), "sd": round(self.sd, 2),
                                   "on_thr": round(self.on_thr, 2), "off_thr": round(self.off_thr, 2)})

        # --- 3/4. onset (with refractory) -----------------------------
        if not self.active:
            if t < self._refractory_until or self.ma <= self.on_thr:
                self._above_since = None
                return None
            if self._above_since is None:
                self._above_since = t
            if t - self._above_since >= c["on_hold_s"]:
                self.active = True
                self._above_since = None
                self._below_since = None
                return ("onset", {"ma": round(self.ma, 1)})
            return None

        # --- 3. release ------------------------------------------------
        if self.ma >= self.off_thr:
            self._below_since = None
            return None
        if self._below_since is None:
            self._below_since = t
        if t - self._below_since >= c["off_hold_s"]:
            self.active = False
            self._below_since = None
            self._refractory_until = t + c["refractory_s"]
            return ("release", {"ma": round(self.ma, 1)})
        return None
