"""
GraspFSM: fuses EMG onset/release with recent detections into a grasp decision.

States
    IDLE  - hand open, waiting for an EMG onset
    WAIT  - onset happened but no object qualified; keep looking for up to wait_s
    HOLD  - grasp chosen and held until EMG release

Transitions
    IDLE --onset, object found--> HOLD
    IDLE --onset, nothing found--> WAIT
    WAIT --object found (checked every frame)--> HOLD
    WAIT --wait_s elapsed--> IDLE            (user must release and contract again)
    WAIT/HOLD --release--> IDLE

Vision score per grip type (0..1)
    Detections only count if conf >= min_conf and their class is in
    grasp_map. Each class maps to a grip type (bottle -> power,
    bottle_cap -> pinch). For every frame in the last window_s (0.3 s) we
    take that grip's best qualifying value (0 if the frame has none), and
    the score is the average over those frames:
        1.0  = seen with value 1.0 in every frame of the window
        0.4  = e.g. 0.8 in half of the frames
    It is a summed value divided by the frame count, so an object seen
    consistently beats a one-frame flicker, and the number stays in 0..1
    whatever the frame rate. At onset the grip with the highest score wins
    if that score is at least min_score (0.1); below it the FSM goes to
    WAIT and keeps looking, rather than closing on a near-zero score.

Aim weighting (cfg "aim_weighting", on by default)
    The value per detection is conf x aim_weight(box): how close the box
    sits to the image row at which the hand will close (see aim_weight()).
    This is what makes *where* on the object you reach decide the grip:
    with the hand at cap height the cap is on that row and wins, with the
    hand at the label the bottle does, even if YOLO is more confident in
    the other one. With aim_weighting False the value is plain conf (the
    original class-only rule; position in the image is ignored).

All methods take explicit timestamps (time.monotonic()), never read the clock
themselves, so the logic can be unit-tested with made-up times.
on_onset / on_release / tick return a list of (t, event, detail) tuples for
the event log.
"""
import math
from collections import defaultdict, deque

IDLE, WAIT, HOLD = "IDLE", "WAIT", "HOLD"


def aim_weight(box, img_h, cfg):
    """
    How much one detection counts under aim weighting, 0..1.

    The camera rides on the back of the wrist at the height the hand
    closes, so one image row is the grasp height:
        grasp_row = cfg["aim_row"] * img_h          (0.5 = middle row)
    The distance from that row to the box centre is measured in the box's
    own half-heights (so 1 = the row runs along the box's top or bottom edge):
        dy = |box centre y - grasp_row| / (box height / 2)
        w  = exp(-(dy / aim_sigma)^2)               dy 0 -> 1.0, dy 1 -> 0.37
    Measuring in box heights is what lets a small cap on the line beat the
    tall bottle box whose centre is lower down. A small box would get almost
    no slack that way (a cap a few pixels off the row drops to 0), so the
    half-height is never taken below aim_min_half x img_h. Weights below
    aim_floor count as 0, so an object well off the line can't win on a sliver.
    box = (x1, y1, x2, y2) in pixels, img_h = frame height in pixels.
    """
    y1, y2 = box[1], box[3]
    half = max((y2 - y1) / 2.0, cfg["aim_min_half"] * img_h, 1.0)
    dy = abs((y1 + y2) / 2.0 - cfg["aim_row"] * img_h) / half
    w = math.exp(-((dy / cfg["aim_sigma"]) ** 2))
    return w if w >= cfg["aim_floor"] else 0.0


class GraspFSM:
    def __init__(self, cfg, grasp_map):
        self.cfg = cfg
        self.grasp_map = grasp_map
        self.grasps = list(dict.fromkeys(grasp_map.values()))  # grip types, config order
        self.state = IDLE
        self.grasp = "open"
        self.obj = None            # class name that produced the current grasp
        self.score = 0.0           # vision score of the current grasp when it was chosen
        self._frames = deque()     # (t, {grasp: (best_conf, cls)}) one entry per frame
        self._wait_until = None

    # ------------------------------------------------------------------
    def add_detections(self, t, detections, img_h=None):
        """
        Record this frame (time t): best qualifying value per grip type.
        img_h = frame height in pixels, needed when aim_weighting is on.
        """
        aim = self.cfg["aim_weighting"]
        if aim and img_h is None:
            raise ValueError("aim_weighting is on: pass the frame height as img_h")
        best = {}
        for d in detections:
            if d.conf >= self.cfg["min_conf"] and d.cls in self.grasp_map:
                v = d.conf * aim_weight(d.box, img_h, self.cfg) if aim else d.conf
                if v <= 0:
                    continue             # qualified, but too far off the grasp row
                g = self.grasp_map[d.cls]
                if g not in best or v > best[g][0]:
                    best[g] = (v, d.cls)
        self._frames.append((t, best))   # empty frames count too (they lower the score)
        # Keep a little more than one window; onset times can lag frames slightly.
        while self._frames and self._frames[0][0] < t - 2.0:
            self._frames.popleft()

    def scores(self, t_end):
        """
        Vision score per grip type over [t_end - window_s, t_end].
        Returns ({grasp: score 0..1}, {grasp: class that contributed most or None}, n_frames).
        """
        t_start = t_end - self.cfg["window_s"]
        totals = {g: 0.0 for g in self.grasps}
        by_cls = {g: defaultdict(float) for g in self.grasps}
        n = 0
        for t, best in self._frames:
            if t_start <= t <= t_end:
                n += 1
                for g, (conf, cls) in best.items():
                    totals[g] += conf
                    by_cls[g][cls] += conf
        scores = {g: totals[g] / max(n, 1) for g in self.grasps}
        top = {g: (max(by_cls[g], key=by_cls[g].get) if by_cls[g] else None) for g in self.grasps}
        return scores, top, n

    def pick(self, t_end):
        """
        Best (grasp, cls, score, all_scores, n_frames) at t_end, or None if
        nothing qualifies: the best score must be > 0 and >= min_score.
        """
        scores, top, n = self.scores(t_end)
        if not scores:
            return None
        g = max(scores, key=scores.get)
        if scores[g] <= 0 or scores[g] < self.cfg["min_score"]:
            return None
        return g, top[g], scores[g], scores, n

    # ------------------------------------------------------------------
    def _set_state(self, t, new, events):
        if new != self.state:
            events.append((t, "state", f"{self.state}->{new}"))
            self.state = new

    def _try_grasp(self, t, events):
        found = self.pick(t)
        if found is None:
            return False
        g, cls, score, scores, n = found
        self.grasp, self.obj, self.score = g, cls, score
        all_scores = ",".join(f"{k}:{v:.2f}" for k, v in scores.items())
        rule = "aim" if self.cfg["aim_weighting"] else "class"
        events.append((t, "predict",
                       f"{g} via {cls} vision={score:.2f} frames={n} scores={all_scores} rule={rule}"))
        self._set_state(t, HOLD, events)
        return True

    def _go_idle(self, t, events):
        self.grasp, self.obj, self.score, self._wait_until = "open", None, 0.0, None
        self._set_state(t, IDLE, events)

    # ------------------------------------------------------------------
    def on_onset(self, t):
        events = []
        if self.state != IDLE:
            return events
        if not self._try_grasp(t, events):
            self._wait_until = t + self.cfg["wait_s"]
            self._set_state(t, WAIT, events)
        return events

    def on_release(self, t):
        events = []
        if self.state in (WAIT, HOLD):
            self._go_idle(t, events)
        return events

    def tick(self, now):
        """Call once per frame, after add_detections(), to service WAIT."""
        events = []
        if self.state == WAIT:
            if not self._try_grasp(now, events) and now >= self._wait_until:
                events.append((now, "wait_timeout", ""))
                self._go_idle(now, events)
        return events
