"""
SimEMG: fake muscle envelope driven by an OpenCV trackbar slider.

- Drag the slider (0-1023) to set how hard the "muscle" is contracting.
- Press SPACE in any OpenCV window to toggle between rest and contraction.
- The output follows the slider with a first-order lag (tau ~40 ms, like a
  real envelope rising) and has gaussian noise added, so calibration gets a
  realistic non-zero SD and the onset detector has something to filter.

Threading note: OpenCV GUI calls must happen on the main thread on macOS.
The window and trackbar are created in __init__ (called from main), and the
trackbar callback fires inside cv2.waitKey() on the main thread. The sampling
thread only reads self._target, a plain number.
"""
import cv2
import numpy as np

from .base import EMGSource, paced

WINDOW = "SimEMG"


class SimEMG(EMGSource):
    def __init__(self, cfg):
        super().__init__(cfg["rate_hz"])
        self.rest = cfg["sim_rest_level"]
        self.contract = cfg["sim_contract_level"]
        self.noise_sd = cfg["sim_noise_sd"]
        self.tau = cfg["sim_tau_s"]
        self._target = float(self.rest)

        # Small window holding the slider and a hint.
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        hint = np.zeros((60, 420, 3), np.uint8)
        cv2.putText(hint, "drag = muscle effort   SPACE = toggle contract",
                    (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WINDOW, hint)
        cv2.createTrackbar("effort", WINDOW, int(self.rest), 1023, self._on_slider)

    def _on_slider(self, pos):
        self._target = float(pos)

    def handle_key(self, key):
        """SPACE toggles rest <-> contract. Called from the main loop."""
        if key == ord(" "):
            new = self.rest if self._target > (self.rest + self.contract) / 2 else self.contract
            self._target = float(new)
            cv2.setTrackbarPos("effort", WINDOW, int(new))
            return True
        return False

    def samples(self):
        rng = np.random.default_rng()
        level = float(self._target)
        dt = 1.0 / self.rate_hz
        alpha = dt / (self.tau + dt)          # first-order low-pass step
        for t in paced(self.rate_hz, self._stop):
            level += alpha * (self._target - level)
            value = level + rng.normal(0.0, self.noise_sd)
            yield t, int(np.clip(round(value), 0, 1023))
