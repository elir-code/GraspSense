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

1b. Squeeze calibration (only if `mvc_s` > 0; main.py turns it on for
   --emg real): for the next `mvc_s` seconds the user squeezes as hard as
   they can. The highest moving average seen is the MVC (maximum voluntary
   contraction), and range = MVC - mean is "how big this person's signal
   gets with this gain setting". It raises the thresholds to at least
       on_thr  >= mean + mvc_on_frac  * range
       off_thr >= mean + mvc_off_frac * range
   so a quiet MyoWare (tiny SD) can't put them a few counts above rest,
   where any muscle tone starts a grasp or slow relaxing never releases it.
   It also sets how hard you squeeze for a fully closed hand (hand/base.py).
   A squeeze that doesn't rise `mvc_min_above_rest` above rest is ignored
   (mvc stays None, the SD thresholds and config numbers are used).
   After the squeeze, onsets are armed only once the signal has dropped
   below the release threshold, so the end of the squeeze isn't a grasp.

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
        """Throw away thresholds and record a fresh rest baseline (and squeeze)."""
        self.calibrated = False
        self.phase = "rest"              # "rest" -> "squeeze" (if mvc_s > 0) -> "done"
        self.mvc = None                  # squeeze level used for scaling, or None
        self.mvc_status = "off"          # off / ok / saturated / weak (for the UI)
        self._mvc_t0 = None
        self._mvc_max = 0.0
        self.squeeze_progress = 0.0      # 0..1, for the UI
        self.wait_relax = False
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
          ("squeeze", {"mean":..., "sd":...})       rest done, squeeze phase starts
          ("calibrated", {"mean":..., "sd":..., "on_thr":..., "off_thr":...,
                          and with a squeeze: "mvc":..., "mvc_status":...})
          ("onset", {"ma":...})
          ("release", {"ma":...})
        """
        self._update_ma(t, v)
        c = self.cfg

        # --- 1. rest calibration ------------------------------------
        if self.phase == "rest":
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
            self._calib_vals = []
            if c.get("mvc_s", 0) > 0:
                self.phase = "squeeze"
                self._mvc_t0, self._mvc_max = t, self.ma
                return ("squeeze", {"mean": round(self.mean, 2), "sd": round(self.sd, 2)})
            return self._finish(t)

        # --- 1b. squeeze calibration ---------------------------------
        if self.phase == "squeeze":
            self._mvc_max = max(self._mvc_max, self.ma)
            elapsed = t - self._mvc_t0
            self.squeeze_progress = min(1.0, elapsed / c["mvc_s"])
            if elapsed < c["mvc_s"]:
                return None
            return self._finish(t)

        # --- 3/4. onset (with refractory) -----------------------------
        if self.wait_relax:                 # just after the squeeze: wait for the arm to relax
            if self.ma < self.off_thr:
                self.wait_relax = False
            return None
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

    def _finish(self, t):
        """Set the thresholds from rest (and squeeze, if one was recorded)."""
        c = self.cfg
        on, off = c["k_on"] * self.sd, c["k_off"] * self.sd
        info = {}
        if self.phase == "squeeze":
            rng = self._mvc_max - self.mean
            if rng >= c["mvc_min_above_rest"]:
                self.mvc = self._mvc_max
                on = max(on, c["mvc_on_frac"] * rng)
                off = max(off, c["mvc_off_frac"] * rng)
                # pinned near full scale: the MyoWare gain screw is too high
                self.mvc_status = "saturated" if self._mvc_max >= 1015 else "ok"
            else:
                self.mvc_status = "weak"
            self.wait_relax = True
            info = {"mvc": round(self._mvc_max, 1), "mvc_status": self.mvc_status}
        self.on_thr = self.mean + on
        self.off_thr = self.mean + off
        self.phase = "done"
        self.calibrated = True
        return ("calibrated", {"mean": round(self.mean, 2), "sd": round(self.sd, 2),
                               "on_thr": round(self.on_thr, 2), "off_thr": round(self.off_thr, 2),
                               **info})
