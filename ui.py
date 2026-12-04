"""
Overlay: draws the live view.

  - detection boxes (green = counts for fusion: class in grasp_map and
    conf >= fusion min_conf; grey = shown but ignored)
  - right-hand panel: vertical EMG bar (50 ms moving average, 0-1023) with
    the onset threshold (red) and release threshold (orange), plus a 3 s
    trace of the same signal underneath
  - top banner: state, predicted grasp + how far it's closed / object, fps
    and inference time, or a progress bar while calibrating (relax, then
    SQUEEZE HARD when a squeeze calibration is on)
  - grip table under the banner: every grip type with its live vision score
    (0..1), the object behind it, and HOLDING xx% / "best now"
  - with aim weighting on: a dashed "grasp height" line across the image
    (the row the hand closes at) and each counted box's weight, e.g. x0.92
"""
from collections import deque

import cv2
import numpy as np

from fusion.state_machine import aim_weight

PANEL_W = 220
STATE_COLORS = {"IDLE": (200, 200, 200), "WAIT": (0, 200, 255), "HOLD": (0, 255, 0)}
RED, ORANGE, WHITE = (60, 60, 255), (0, 165, 255), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Overlay:
    def __init__(self, grasp_map, fusion_cfg, trace_len=90):
        self.grasp_map = grasp_map
        self.fusion_cfg = fusion_cfg
        self.min_conf = fusion_cfg["min_conf"]
        self.aim = fusion_cfg["aim_weighting"]
        self.trace = deque(maxlen=trace_len)   # one MA value per frame (~3 s at 30 fps)

    def draw(self, frame, detections, onset, fsm, scores, top, closure, fps, infer_ms, help_text):
        """
        scores / top: fsm.scores(now) -> vision score and best class per grip type
        closure: 0..1 how far the hand is closed (only meaningful in HOLD)
        """
        img = frame.copy()
        h = img.shape[0]

        # --- grasp line (aim weighting) ---------------------------------
        if self.aim:
            y = int(self.fusion_cfg["aim_row"] * h)
            for x in range(0, img.shape[1], 24):          # dashed
                cv2.line(img, (x, y), (x + 12, y), WHITE, 1)
            cv2.putText(img, "grasp height", (10, y - 6), FONT, 0.45, WHITE, 1)

        # --- boxes -----------------------------------------------------
        for d in detections:
            label = f"{d.cls} {d.conf:.2f}"
            good = d.cls in self.grasp_map and d.conf >= self.min_conf
            if good and self.aim:
                w = aim_weight(d.box, h, self.fusion_cfg)
                good = w > 0
                label += f" x{w:.2f}"
            col = (0, 220, 0) if good else (150, 150, 150)
            x1, y1, x2, y2 = d.box
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, label, (x1, max(15, y1 - 6)), FONT, 0.6, col, 2)

        # --- banner ----------------------------------------------------
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
        if not onset.calibrated and onset.phase == "squeeze":
            remaining = (1 - onset.squeeze_progress) * onset.cfg["mvc_s"]
            cv2.putText(img, f"SQUEEZE HARD and hold, then relax  {remaining:4.1f}s",
                        (10, 30), FONT, 0.8, RED, 2)
            w = int(onset.squeeze_progress * (img.shape[1] - 20))
            cv2.rectangle(img, (10, 36), (10 + w, 41), RED, -1)
        elif not onset.calibrated:
            remaining = (1 - onset.calib_progress) * onset.cfg["calib_s"]
            cv2.putText(img, f"CALIBRATING - relax your arm  {remaining:4.1f}s",
                        (10, 30), FONT, 0.8, ORANGE, 2)
            w = int(onset.calib_progress * (img.shape[1] - 20))
            cv2.rectangle(img, (10, 36), (10 + w, 41), ORANGE, -1)
        else:
            col = STATE_COLORS.get(fsm.state, WHITE)
            text = f"{fsm.state}   grasp: {fsm.grasp.upper()}"
            if fsm.state == "HOLD":
                text += f" {closure:.0%}"
            if fsm.obj:
                text += f"  ({fsm.obj})"
            cv2.putText(img, text, (10, 30), FONT, 0.9, col, 2)
        cv2.putText(img, f"{fps:4.1f} fps  {infer_ms:4.0f} ms", (img.shape[1] - 170, h - 10),
                    FONT, 0.5, WHITE, 1)
        cv2.putText(img, help_text, (10, h - 10), FONT, 0.5, WHITE, 1)
        self._grip_table(img, fsm, scores, top, closure)

        return np.hstack([img, self._panel(h, onset)])

    # ------------------------------------------------------------------
    def _grip_table(self, img, fsm, scores, top, closure):
        """One row per grip type: vision score bar, object, status. Bottom-left."""
        row_h, bar_w, w = 26, 90, 440
        x0 = 10
        y0 = img.shape[0] - 30 - (24 + row_h * len(scores))   # sits just above the help line
        box = img[y0:y0 + 24 + row_h * len(scores), x0:x0 + w]
        box[:] = (box * 0.35).astype(np.uint8)           # darken behind the table
        head = "GRIP      VISION x AIM (last 0.3 s)" if self.aim else "GRIP      VISION (last 0.3 s)"
        cv2.putText(img, head, (x0 + 6, y0 + 17), FONT, 0.5, (180, 180, 180), 1)
        best = max(scores, key=scores.get) if scores else None
        for i, (g, s) in enumerate(scores.items()):
            y = y0 + 24 + i * row_h + 18
            held = fsm.state == "HOLD" and fsm.grasp == g
            col = (0, 255, 0) if held else WHITE
            cv2.putText(img, g, (x0 + 6, y), FONT, 0.6, col, 1)
            # score bar
            bx = x0 + 80
            cv2.rectangle(img, (bx, y - 12), (bx + bar_w, y + 2), (90, 90, 90), 1)
            enough = s > 0 and s >= self.fusion_cfg["min_score"]
            cv2.rectangle(img, (bx, y - 12), (bx + int(bar_w * s), y + 2),
                          (0, 200, 0) if enough else (90, 90, 90), -1)
            mx = bx + int(bar_w * self.fusion_cfg["min_score"])   # tick: score needed to pick
            cv2.line(img, (mx, y - 15), (mx, y + 5), (200, 200, 200), 1)
            cv2.putText(img, f"{s:.2f}", (bx + bar_w + 8, y), FONT, 0.55, col, 1)
            if top.get(g):
                cv2.putText(img, top[g], (bx + bar_w + 52, y), FONT, 0.5, (200, 200, 200), 1)
            if held:
                status, scol = f"HOLDING {closure:.0%}", (0, 255, 0)
            elif g == best and enough and fsm.state != "HOLD":
                status, scol = "best now", (0, 200, 255)
            else:
                status, scol = "", WHITE
            cv2.putText(img, status, (x0 + w - 122, y), FONT, 0.5, scol, 2 if held else 1)

    # ------------------------------------------------------------------
    def _panel(self, h, onset):
        p = np.full((h, PANEL_W, 3), 25, np.uint8)
        self.trace.append(onset.ma)

        def y_of(v, top, bottom):           # value 0..1023 -> pixel row
            return int(bottom - (min(max(v, 0), 1023) / 1023.0) * (bottom - top))

        # vertical bar
        top, bottom = 50, int(h * 0.62)
        bx0, bx1 = 30, 80
        cv2.rectangle(p, (bx0, top), (bx1, bottom), (80, 80, 80), 1)
        fill_col = (0, 255, 0) if onset.active else (200, 200, 200)
        cv2.rectangle(p, (bx0 + 1, y_of(onset.ma, top, bottom)), (bx1 - 1, bottom - 1), fill_col, -1)
        cv2.putText(p, "EMG", (bx0, top - 12), FONT, 0.6, WHITE, 1)
        cv2.putText(p, f"MA {onset.ma:5.0f}", (95, top + 15), FONT, 0.5, WHITE, 1)

        if onset.calibrated:
            # onset label above its line, release label below, so they never overlap
            for thr, col, label, dy in ((onset.on_thr, RED, "on", -6),
                                        (onset.off_thr, ORANGE, "off", 16)):
                y = y_of(thr, top, bottom)
                cv2.line(p, (bx0 - 10, y), (bx1 + 10, y), col, 2)
                cv2.putText(p, f"{label} {thr:4.0f}", (95, y + dy), FONT, 0.5, col, 1)
            cv2.putText(p, f"mean {onset.mean:4.0f}", (95, top + 40), FONT, 0.45, (180, 180, 180), 1)
            cv2.putText(p, f"sd   {onset.sd:4.1f}", (95, top + 60), FONT, 0.45, (180, 180, 180), 1)
            # squeeze calibration result: level used, or why it wasn't
            mvc_text = {"ok": (f"mvc  {onset.mvc or 0:4.0f}", (180, 180, 180)),
                        "saturated": ("mvc 1023: lower gain", ORANGE),
                        "weak": ("no squeeze: c redo", ORANGE)}.get(onset.mvc_status)
            if mvc_text:
                cv2.putText(p, mvc_text[0], (95, top + 80), FONT, 0.45, mvc_text[1], 1)
            label = "ACTIVE" if onset.active else ("relax..." if onset.wait_relax else "rest")
            cv2.putText(p, label, (95, top - 12), FONT, 0.6, fill_col, 2)

        # 3 s trace, auto-scaled so small rest signals are still visible
        t_top, t_bot = bottom + 25, h - 30
        if t_bot - t_top > 30 and len(self.trace) > 1:
            vals = list(self.trace)
            hi = max(max(vals), onset.on_thr or 0) * 1.1 + 1
            cv2.rectangle(p, (8, t_top), (PANEL_W - 8, t_bot), (80, 80, 80), 1)

            def ty(v):
                return int(t_bot - v / hi * (t_bot - t_top))

            if onset.calibrated:
                cv2.line(p, (8, ty(onset.on_thr)), (PANEL_W - 8, ty(onset.on_thr)), RED, 1)
                cv2.line(p, (8, ty(onset.off_thr)), (PANEL_W - 8, ty(onset.off_thr)), ORANGE, 1)
            xs = np.linspace(8, PANEL_W - 8, self.trace.maxlen)[-len(vals):]
            pts = np.array([[int(x), ty(v)] for x, v in zip(xs, vals)], np.int32)
            cv2.polylines(p, [pts], False, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(p, "last 3 s", (10, t_top - 6), FONT, 0.45, (180, 180, 180), 1)
        return p
