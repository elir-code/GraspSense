"""
HandOutput: grasp name + closure -> 5 finger angles -> a backend (sim window or servos).

Angles come from CONFIG["poses"], in degrees of flexion per finger
(thumb, index, middle, ring, pinky): 0 = straight, 90 = fully bent.
The grip pose is the *fully closed* shape; `closure` (0..1) says how far
along the way from "open" to that pose the fingers go:
    angles = open + closure * (pose - open)
The camera chooses the pose, the EMG effort chooses the closure
(closure_from_emg below). Each backend turns angles into pixels or pulses.
"""

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def closure_from_emg(onset, cfg):
    """
    How far to close (0..1) from the current EMG moving average.

    Linear in effort: 0 at the release threshold, 1 at
    rest mean + full_close_above_rest; then mapped onto [min_closure, 1] so
    even a light contraction visibly pre-shapes the hand into the grip.
    Only meaningful while a grasp is held (main.py uses 0 otherwise).
    """
    if not onset.calibrated:
        return 0.0
    full = onset.mean + cfg["full_close_above_rest"]
    span = max(full - onset.off_thr, 1.0)
    frac = min(max((onset.ma - onset.off_thr) / span, 0.0), 1.0)
    return cfg["min_closure"] + (1.0 - cfg["min_closure"]) * frac


class HandOutput:
    def __init__(self, poses):
        self.poses = poses
        self.grasp = None
        self.closure = None
        self.angles = None

    def set(self, name, closure=1.0):
        """
        Move `closure` (0..1) of the way from open to pose `name`.
        Angles are rounded to whole degrees, and nothing is sent if they
        didn't change, so EMG noise doesn't make servos twitch.
        Returns True if the hand moved.
        """
        if name not in self.poses:
            raise KeyError(f"no pose {name!r} in CONFIG['poses']")
        closure = min(max(float(closure), 0.0), 1.0)
        open_pose = self.poses["open"]
        angles = [round(o + closure * (p - o)) for o, p in zip(open_pose, self.poses[name])]
        if name == self.grasp and angles == self.angles:
            return False
        self.grasp, self.closure, self.angles = name, closure, angles
        self._apply(angles, name, closure)
        return True

    def set_grasp(self, name):
        """Fully closed pose (or fully open for "open")."""
        return self.set(name, 1.0)

    # --- to implement in subclasses -----------------------------------
    def _apply(self, angles, name, closure):
        raise NotImplementedError

    def close(self):
        pass
