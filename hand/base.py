"""
HandOutput: grasp name + closure -> 5 finger angles -> a backend (sim window or servos).

Angles come from CONFIG["poses"], in degrees of flexion per finger
(thumb, index, middle, ring, pinky): 0 = straight, 90 = fully bent.
The grip pose is the *fully closed* shape; `closure` (0..1) says how far
along the way from "open" to that pose the fingers go:
    angles = open + closure * (pose - open)
The camera chooses the pose, the EMG effort chooses the closure
(closure_from_emg below). Each backend turns angles into pixels or pulses.

Given CONFIG["hand"], every backend also works out the servo pulse widths
(servo_pulses_us), so the simulated hand shows and logs exactly what the
PCA9685 would send to the real one.
"""

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def closure_from_emg(onset, cfg):
    """
    How far to close (0..1) from the current EMG moving average.

    Linear in effort: 0 at the release threshold, 1 at the "full" level;
    then mapped onto [min_closure, 1] so even a light contraction visibly
    pre-shapes the hand into the grip. The full level is
        rest + mvc_full_close * (squeeze - rest)   after a squeeze calibration
        rest + full_close_above_rest               otherwise
    Only meaningful while a grasp is held (main.py uses 0 otherwise).
    """
    if not onset.calibrated:
        return 0.0
    if getattr(onset, "mvc", None) is not None:
        full = onset.mean + cfg["mvc_full_close"] * (onset.mvc - onset.mean)
    else:
        full = onset.mean + cfg["full_close_above_rest"]
    span = max(full - onset.off_thr, 1.0)
    frac = min(max((onset.ma - onset.off_thr) / span, 0.0), 1.0)
    return cfg["min_closure"] + (1.0 - cfg["min_closure"]) * frac


def servo_pulses_us(angles, cfg):
    """
    Servo pulse width (microseconds) per finger for these flexion angles:
    0..90 deg maps linearly onto that finger's open_us..closed_us, and is
    clamped to that range, so no command can go past a calibrated limit.
    """
    out = []
    for flex, us0, us90 in zip(angles, cfg["open_us"], cfg["closed_us"]):
        k = min(max(flex / 90.0, 0.0), 1.0)
        out.append(round(us0 + k * (us90 - us0)))
    return out


class HandOutput:
    def __init__(self, poses, hand_cfg=None):
        self.poses = poses
        self.hand_cfg = hand_cfg         # CONFIG["hand"]: needed for servo pulses
        self.grasp = None
        self.closure = None
        self.angles = None
        self.pulses = None               # servo pulse widths (us), if hand_cfg is given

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
        if self.hand_cfg:
            self.pulses = servo_pulses_us(angles, self.hand_cfg)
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
