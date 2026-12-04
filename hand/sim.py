"""
SimHand: draws a simple 2D hand in its own OpenCV window.

View: looking at the palm. Each finger is 3 segments; flexing a finger by
F degrees bends each of its 3 joints by F, which tilts the segments toward
the camera. In this view a segment at cumulative angle theta appears with
length L*cos(theta) upward, so a straight finger points up, a half-bent one
looks short, and a fully bent one folds back down over the palm (a fist).
The thumb instead swings in the image plane across the palm.
Colour also darkens with flexion so small bends are visible.
Under each finger: its flexion angle and, given CONFIG["hand"], the servo
pulse (us) the real hand's PCA9685 would send for it.
"""
import math

import cv2
import numpy as np

from .base import FINGERS, HandOutput

WINDOW = "SimHand"
W, H = 360, 420

# (base x, base y, segment lengths) for index..pinky, palm top at y=230
FINGER_GEOM = [
    (125, 230, (48, 32, 26)),   # index
    (170, 226, (54, 35, 28)),   # middle
    (215, 230, (48, 32, 26)),   # ring
    (255, 240, (38, 26, 22)),   # pinky
]
THUMB_BASE = (112, 330)
THUMB_SEGS = (42, 34)


def _color(flex):
    # light skin (straight) -> darker (fully bent), BGR
    k = min(max(flex / 90.0, 0.0), 1.0)
    return (int(180 - 80 * k), int(200 - 90 * k), int(240 - 60 * k))


class SimHand(HandOutput):
    def __init__(self, poses, hand_cfg=None):
        super().__init__(poses, hand_cfg)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        self.set_grasp("open")

    def _apply(self, angles, name, closure):
        cv2.imshow(WINDOW, self.render(angles, name, closure, self.pulses))

    @staticmethod
    def render(angles, name, closure=None, pulses=None):
        img = np.full((H, W, 3), 40, np.uint8)
        # palm
        cv2.rectangle(img, (105, 225), (275, 380), (150, 170, 210), -1)
        cv2.rectangle(img, (105, 225), (275, 380), (90, 100, 130), 2)

        # index..pinky: tilt toward the camera
        for (bx, by, segs), flex in zip(FINGER_GEOM, angles[1:]):
            x, y, theta = float(bx), float(by), 0.0
            for L in segs:
                theta += math.radians(flex)
                nx, ny = x, y - L * math.cos(theta)
                cv2.line(img, (int(x), int(y)), (int(nx), int(ny)), _color(flex), 18, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), 5, (60, 60, 60), -1)
                x, y = nx, ny
            cv2.circle(img, (int(x), int(y)), 4, (255, 255, 255), -1)  # fingertip

        # thumb: rotate in the image plane, toward the palm (clockwise)
        x, y = map(float, THUMB_BASE)
        a = math.radians(130)                       # straight thumb points up-left
        for L in THUMB_SEGS:
            a -= math.radians(angles[0]) * 0.9
            nx, ny = x + L * math.cos(a), y - L * math.sin(a)
            cv2.line(img, (int(x), int(y)), (int(nx), int(ny)), _color(angles[0]), 18, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 5, (60, 60, 60), -1)
            x, y = nx, ny
        cv2.circle(img, (int(x), int(y)), 4, (255, 255, 255), -1)

        # labels
        title = name.upper()
        if name != "open" and closure is not None:
            title += f"  {closure:.0%} closed"
        cv2.putText(img, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 80), 2)
        for i, (f, ang) in enumerate(zip(FINGERS, angles)):
            cv2.putText(img, f"{f[:2]} {ang:>3.0f}", (8 + i * 70, H - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
            if pulses:
                cv2.putText(img, f"{pulses[i]}us", (8 + i * 70, H - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 200, 255), 1)
        if pulses:
            cv2.putText(img, "simulated: servo pulses the real hand would get",
                        (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 200, 255), 1)
        return img

    def close(self):
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass
