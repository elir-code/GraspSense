"""
Offline checks for the logic that has no hardware or GUI: onset detector,
fusion state machine (class-only and aim-weighted), closure, session log,
SimHand drawing, live output stream.

    python -m tests.test_offline

Uses synthetic timestamps, so it runs in about a second.
"""
import copy
import csv
import os
import tempfile
import time

import numpy as np

from config import CONFIG
from emg.onset import OnsetDetector
from fusion.state_machine import GraspFSM, HOLD, IDLE, WAIT
from session_log import SessionLog
from vision.detector import Detection

RATE = 500
DT = 1.0 / RATE


def feed(det, t0, seconds, level, rng, sd=8.0):
    """Feed `seconds` of noisy constant `level`; return (end time, events)."""
    events, t = [], t0
    for _ in range(int(seconds * RATE)):
        ev = det.update(t, level + rng.normal(0, sd))
        if ev:
            events.append((t, ev[0]))
        t += DT
    return t, events


def test_onset():
    rng = np.random.default_rng(0)
    cfg = copy.deepcopy(CONFIG["onset"])
    cfg["mvc_s"] = 0.0                 # rest calibration only, as with sim / replay EMG
    det = OnsetDetector(cfg)

    t, ev = feed(det, 0.0, cfg["calib_s"] + 0.01, 100, rng)
    assert [e[1] for e in ev] == ["calibrated"], ev
    assert abs(det.mean - 100) < 1 and 6 < det.sd < 10, (det.mean, det.sd)
    assert det.off_thr < det.on_thr

    # 2 s of rest: no false onsets
    t, ev = feed(det, t, 2.0, 100, rng)
    assert ev == [], ev

    # 20 ms burst at twice the threshold margin: the 50 ms MA never reaches
    # on_thr, so no onset. (A much taller burst would: the MA stretches a
    # 600-level spike of >~10 ms past the 50 ms hold - see config "onset".)
    t, ev = feed(det, t, 0.020, det.mean + 2 * (det.on_thr - det.mean), rng, sd=0.5)
    t, ev2 = feed(det, t, 0.5, 100, rng)
    assert ev == [] and ev2 == [], (ev, ev2)

    # real contraction: onset within MA fill (~50 ms worst) + 50 ms hold
    t_start = t
    t, ev = feed(det, t, 0.5, 600, rng)
    assert [e[1] for e in ev] == ["onset"], ev
    latency = ev[0][0] - t_start
    assert 0.05 <= latency <= 0.11, latency

    # hysteresis: level between off_thr and on_thr keeps it active
    between = (det.on_thr + det.off_thr) / 2
    t, ev = feed(det, t, 0.5, between, rng, sd=0.5)
    assert ev == [] and det.active

    # release
    t, ev = feed(det, t, 0.3, 100, rng)
    assert [e[1] for e in ev] == ["release"], ev
    t_release = ev[0][0]

    # refractory: contraction 0.3 s after release is ignored...
    t, _ = feed(det, t, max(0.0, t_release + 0.3 - t), 100, rng)
    t, ev = feed(det, t, 0.4, 600, rng)
    assert ev == [], ev
    # ...but holding it past the refractory end does trigger
    t, ev = feed(det, t, 0.6, 600, rng)
    assert [e[1] for e in ev] == ["onset"], ev
    assert ev[0][0] >= t_release + cfg["refractory_s"]
    print(f"onset ok (latency {latency * 1000:.0f} ms, mean {det.mean:.1f}, sd {det.sd:.1f})")


def test_fusion():
    """State machine and scoring with the class-only rule (aim weighting off)."""
    gm = CONFIG["grasp_map"]
    cfg = dict(CONFIG["fusion"], aim_weighting=False)
    bottle = Detection("bottle", 0.8, (0, 0, 10, 10))
    cap = Detection("bottle_cap", 0.6, (0, 0, 5, 5))
    weak = Detection("bottle", 0.3, (0, 0, 10, 10))
    person = Detection("person", 0.99, (0, 0, 10, 10))

    # 1. object seen just before onset -> HOLD power, release -> IDLE open
    f = GraspFSM(cfg, gm)
    f.add_detections(10.0, [bottle, person])
    f.add_detections(10.1, [bottle])
    ev = f.on_onset(10.2)
    assert f.state == HOLD and f.grasp == "power" and f.obj == "bottle", ev
    f.on_release(11.0)
    assert f.state == IDLE and f.grasp == "open"

    # 2. summed confidence: 3x cap (1.8) beats 2x bottle (1.6)
    f = GraspFSM(cfg, gm)
    for t in (5.0, 5.05, 5.1):
        f.add_detections(t, [cap])
    for t in (5.15, 5.2):
        f.add_detections(t, [bottle])
    f.on_onset(5.25)
    assert f.grasp == "pinch", f.grasp

    # 3. detections older than 0.3 s, weak, or unmapped don't count -> WAIT
    f = GraspFSM(cfg, gm)
    f.add_detections(1.0, [bottle])
    f.add_detections(1.5, [weak, person])
    f.on_onset(1.6)
    assert f.state == WAIT
    # object appears 0.5 s later -> HOLD
    f.add_detections(2.1, [bottle])
    f.tick(2.1)
    assert f.state == HOLD and f.grasp == "power"

    # 4. WAIT times out after 1 s
    f = GraspFSM(cfg, gm)
    f.on_onset(3.0)
    f.tick(3.5)
    assert f.state == WAIT
    ev = f.tick(4.01)
    assert f.state == IDLE and any(e[1] == "wait_timeout" for e in ev), ev

    # 5. release during WAIT -> IDLE
    f = GraspFSM(cfg, gm)
    f.on_onset(3.0)
    f.on_release(3.2)
    assert f.state == IDLE

    # 6. vision scores per grip type stay in 0..1
    f = GraspFSM(cfg, gm)
    f.add_detections(7.0, [bottle, Detection("bottle", 0.9, (20, 0, 30, 10))])  # 2 bottles: best=0.9
    f.add_detections(7.1, [])                                                    # empty frame counts
    scores, top, n = f.scores(7.1)
    assert n == 2 and abs(scores["power"] - 0.45) < 1e-9 and scores["pinch"] == 0, scores
    assert top == {"power": "bottle", "pinch": None}, top
    ev = f.on_onset(7.1)
    assert any(e[1] == "predict" and "vision=0.45" in e[2] and "rule=class" in e[2] for e in ev), ev
    print("fusion ok")


def test_aim():
    """Aim weighting: the part of the bottle on the grasp row picks the grip."""
    from fusion.state_machine import aim_weight
    gm = CONFIG["grasp_map"]
    cfg = CONFIG["fusion"]
    assert cfg["aim_weighting"] and cfg["aim_row"] == 0.5
    H = 480                                                           # grasp row = 240

    # hand at label height: whole bottle across the row, cap far above it
    bottle = Detection("bottle", 0.70, (100, 40, 200, 470))           # centre 255
    cap_above = Detection("bottle_cap", 0.90, (130, 30, 170, 60))     # centre 45
    assert aim_weight(bottle.box, H, cfg) > 0.99
    assert aim_weight(cap_above.box, H, cfg) == 0.0                   # under aim_floor
    # hand at cap height: cap on the row, bottle cut off by the frame below
    bottle_low = Detection("bottle", 0.95, (100, 225, 200, 480))      # centre 352
    cap_on = Detection("bottle_cap", 0.80, (130, 225, 170, 255))      # centre 240
    assert abs(aim_weight(bottle_low.box, H, cfg) - 0.459) < 0.01     # dy = 0.88 box half-heights
    assert aim_weight(cap_on.box, H, cfg) == 1.0

    # aim_min_half: a 30 px cap 25 px below the row. Measured in its own
    # half-height (15 px) it is 1.67 off -> 0.06 -> under the floor -> 0;
    # with the half-height floored at 0.06 x 480 = 28.8 px it is 0.87 off -> 0.47.
    cap_low = (130, 250, 170, 280)                                    # centre 265
    assert aim_weight(cap_low, H, dict(cfg, aim_min_half=0.0)) == 0.0
    assert abs(aim_weight(cap_low, H, cfg) - 0.471) < 0.01

    # class-only follows YOLO confidence; aim weighting follows the hand's height
    for dets, class_pick, aim_pick in (([bottle, cap_above], "pinch", "power"),
                                       ([bottle_low, cap_on], "power", "pinch")):
        for aim, want in ((False, class_pick), (True, aim_pick)):
            f = GraspFSM(dict(cfg, aim_weighting=aim), gm)
            f.add_detections(1.0, dets, H)
            ev = f.on_onset(1.0)
            assert f.state == HOLD and f.grasp == want, (aim, f.grasp, ev)
    assert any("rule=aim" in e[2] for e in ev), ev
    scores, top, _ = f.scores(1.0)
    assert abs(scores["pinch"] - 0.80) < 1e-9 and abs(scores["power"] - 0.95 * 0.459) < 0.01, scores

    # nothing near the row -> score 0 -> WAIT, like seeing nothing
    f = GraspFSM(cfg, gm)
    f.add_detections(2.0, [cap_above], H)
    f.on_onset(2.0)
    assert f.state == WAIT

    # min_score: the cap in 1 of 10 frames scores 0.08 < 0.1 -> WAIT, not a guess
    for ms, want in ((cfg["min_score"], WAIT), (0.0, HOLD)):
        f = GraspFSM(dict(cfg, min_score=ms), gm)
        for i in range(10):
            f.add_detections(4.0 + i * 0.03, [cap_on] if i == 9 else [], H)
        f.on_onset(4.27)
        assert f.state == want, (ms, f.state, f.scores(4.27)[0])

    # with weighting on, the frame height is required
    try:
        GraspFSM(cfg, gm).add_detections(3.0, [cap_on])
        raise AssertionError("expected ValueError without img_h")
    except ValueError:
        pass
    print("aim ok")


def test_squeeze():
    """Squeeze (MVC) calibration as used with --emg real: a quiet MyoWare-like signal."""
    from hand.base import closure_from_emg
    rng = np.random.default_rng(1)
    cfg = copy.deepcopy(CONFIG["onset"])
    hcfg = CONFIG["hand"]

    det = OnsetDetector(cfg)
    t, ev = feed(det, 0.0, cfg["calib_s"] + 0.01, 30, rng, sd=3.0)
    assert [e[1] for e in ev] == ["squeeze"] and det.phase == "squeeze", ev
    t, ev = feed(det, t, cfg["mvc_s"], 530, rng, sd=3.0)
    assert [e[1] for e in ev] == ["calibrated"] and det.mvc_status == "ok", ev
    assert abs(det.mvc - 530) < 10, det.mvc
    rng_ = det.mvc - det.mean
    # thresholds raised to 10 % / 5 % of the squeeze range (the SD rule would give ~+9 / ~+5)
    assert abs(det.on_thr - (det.mean + 0.10 * rng_)) < 1e-6, det.on_thr
    assert abs(det.off_thr - (det.mean + 0.05 * rng_)) < 1e-6, det.off_thr
    # still squeezing as calibration ends, then relaxing: no grasp from that
    t, ev = feed(det, t, 0.5, 530, rng, sd=3.0)
    t, ev2 = feed(det, t, 1.5, 30, rng, sd=3.0)
    assert ev == [] and ev2 == [], (ev, ev2)
    # tone well below 10 % of the squeeze: still nothing
    t, ev = feed(det, t, 1.0, 60, rng, sd=3.0)
    assert ev == [], ev
    # a real contraction, then relax
    t, ev = feed(det, t, 0.5, 300, rng, sd=3.0)
    t, ev2 = feed(det, t, 0.5, 30, rng, sd=3.0)
    assert [e[1] for e in ev] == ["onset"] and [e[1] for e in ev2] == ["release"], (ev, ev2)
    # closure scales to the squeeze: fully closed at 70 % of it
    det.ma = det.mean + hcfg["mvc_full_close"] * rng_
    assert abs(closure_from_emg(det, hcfg) - 1.0) < 1e-9

    # too weak a squeeze is ignored: SD thresholds, config closure scaling
    det = OnsetDetector(cfg)
    t, _ = feed(det, 0.0, cfg["calib_s"] + 0.01, 30, rng, sd=3.0)
    t, ev = feed(det, t, cfg["mvc_s"], 60, rng, sd=3.0)
    assert det.mvc is None and det.mvc_status == "weak", ev
    assert abs(det.on_thr - (det.mean + cfg["k_on"] * det.sd)) < 1e-6

    # pinned at full scale: used, but flagged (gain screw too high)
    det = OnsetDetector(cfg)
    t, _ = feed(det, 0.0, cfg["calib_s"] + 0.01, 30, rng, sd=3.0)
    t, _ = feed(det, t, cfg["mvc_s"], 1023, rng, sd=0.0)
    assert det.mvc_status == "saturated" and det.mvc is not None
    print("squeeze ok")


def test_closure():
    from types import SimpleNamespace
    from hand.base import HandOutput, closure_from_emg

    hcfg = CONFIG["hand"]
    on = SimpleNamespace(calibrated=True, mean=100.0, off_thr=112.0, ma=112.0)
    full = on.mean + hcfg["full_close_above_rest"]
    assert abs(closure_from_emg(on, hcfg) - hcfg["min_closure"]) < 1e-9   # light effort: pre-shape
    on.ma = (on.off_thr + full) / 2
    assert abs(closure_from_emg(on, hcfg) - (hcfg["min_closure"] + (1 - hcfg["min_closure"]) / 2)) < 1e-9
    on.ma = 1023
    assert closure_from_emg(on, hcfg) == 1.0                              # capped
    on.calibrated = False
    assert closure_from_emg(on, hcfg) == 0.0

    class Recorder(HandOutput):
        def _apply(self, angles, name, closure):
            self.sent = list(angles)

    h = Recorder(CONFIG["poses"])
    assert h.set("power", 0.4) and h.sent == [24, 34, 34, 34, 34], h.sent   # 40% of 60/85
    assert h.pulses is None                   # no hand config: no pulses

    # servo pulses: 0..90 deg -> open_us..closed_us, clamped, per finger
    from hand.base import servo_pulses_us
    pc = dict(hcfg, open_us=[1000, 1000, 2000, 1000, 1000], closed_us=[2000, 2000, 1000, 2000, 2000])
    assert servo_pulses_us([0, 45, 45, 90, 120], pc) == [1000, 1500, 1500, 2000, 2000]
    hp = Recorder(CONFIG["poses"], pc)
    hp.set("power", 1.0)
    assert hp.pulses == servo_pulses_us(CONFIG["poses"]["power"], pc), hp.pulses
    assert not h.set("power", 0.404)          # < 1 degree change: nothing sent
    assert h.set("power", 1.0) and h.sent == CONFIG["poses"]["power"]
    assert h.set("open", 0.0) and h.sent == [0, 0, 0, 0, 0]
    print("closure ok")


def test_log_and_simhand():
    from hand.sim import SimHand
    for name, angles in CONFIG["poses"].items():
        img = SimHand.render(angles, name, 0.6)
        assert img.shape == (420, 360, 3)
        img = SimHand.render(angles, name, 0.6, [1500] * 5)
        assert img.shape == (420, 360, 3)

    with tempfile.TemporaryDirectory() as d:
        log = SessionLog(d, CONFIG, ["test"])
        log.emg([(1.0, 100), (1.002, 101)])
        log.frame(1.0, [])
        log.frame(1.033, [Detection("bottle", 0.9, (1, 2, 3, 4))])
        log.event(1.05, "onset", {"ma": 300})
        log.hand(1.06, "power", 0.5, [30, 42, 42, 42, 42], [1333, 1467, 1467, 1467, 1467])
        log.hand(1.07, "open", 0.0, [0, 0, 0, 0, 0])
        log.close()
        hand_rows = list(csv.reader(open(os.path.join(log.dir, "hand.csv"))))
        assert hand_rows[0][-1] == "pinky_us", hand_rows[0]
        assert hand_rows[1] == ["1.060000", "power", "0.500", "30", "42", "42", "42", "42",
                                "1333", "1467", "1467", "1467", "1467"], hand_rows
        assert hand_rows[2][-5:] == [""] * 5, hand_rows
        rows = list(csv.reader(open(os.path.join(log.dir, "frames.csv"))))
        assert rows[1][1] == "" and rows[2][1:] == ["bottle", "0.900", "1", "2", "3", "4"], rows
        assert len(list(csv.reader(open(os.path.join(log.dir, "emg.csv"))))) == 3
    print("log + simhand ok")


def test_stream():
    import http.client
    import json
    import queue
    from types import SimpleNamespace
    from stream import OutputStream, _put_latest, frame_message

    # message built from real objects is plain JSON
    fsm = GraspFSM(CONFIG["fusion"], CONFIG["grasp_map"])
    dets = [Detection("bottle", 0.9, (10, 200, 110, 280))]
    fsm.add_detections(1.0, dets, 480)
    scores, _, _ = fsm.scores(1.0)
    onset = OnsetDetector(CONFIG["onset"])             # not calibrated yet: thresholds null
    hand = SimpleNamespace(grasp="power", closure=0.5, angles=[30, 42, 42, 42, 42],
                           pulses=[1333, 1467, 1467, 1467, 1467])
    msg = frame_message(1.0, fsm, onset, hand, scores, dets, (480, 640, 3), 123,
                        [(0.99, "onset", {"ma": 300.0})])
    assert msg["angles"] == {"thumb": 30, "index": 42, "middle": 42, "ring": 42, "pinky": 42}
    assert msg["vision"]["best"] == "power" and msg["frame"] == [640, 480]
    assert msg["emg"]["on_thr"] is None and msg["emg"]["value"] == 123
    assert msg["pulses_us"]["thumb"] == 1333 and msg["emg"]["phase"] == "rest"
    assert json.loads(json.dumps(msg)) == msg

    # a slow reader loses its oldest messages, never blocks the sender
    q = queue.Queue(maxsize=2)
    for i in range(3):
        _put_latest(q, i)
    assert [q.get_nowait(), q.get_nowait()] == [1, 2]

    # end to end over HTTP on a free local port
    s = OutputStream(dict(CONFIG["stream"], host="127.0.0.1"), port=0)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        assert resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream"
        assert s.n_readers == 1
        s.send(msg)
        line = resp.fp.readline()
        assert line.startswith(b"data: ") and resp.fp.readline() == b"\n", line
        assert json.loads(line[6:]) == msg
        conn.close()
    finally:
        s.close()
    print("stream ok")


def test_analyze():
    """analyze_session.py reads exactly what SessionLog and GraspFSM write."""
    from analyze_session import analyze
    fsm = GraspFSM(CONFIG["fusion"], CONFIG["grasp_map"])
    with tempfile.TemporaryDirectory() as d:
        log = SessionLog(d, CONFIG, ["test"])
        t0 = time.monotonic()
        log.emg([(t0 + i / RATE, 100) for i in range(RATE)])
        log.event(t0 + 0.5, "calibrated", {"mean": 100.0, "sd": 3.0, "on_thr": 109.0, "off_thr": 104.5})
        for k in range(30):                       # a bottle in view from 1 s to 2 s
            t = t0 + 1 + k / 30
            dets = [Detection("bottle", 0.9, (500, 200, 700, 600))]
            log.frame(t, dets)
            fsm.add_detections(t, dets, 720)
        log.event(t0 + 1.9, "onset", {"ma": 300})          # 1: bottle in view -> power
        for e in fsm.on_onset(t0 + 1.9):
            log.event(*e)
        log.hand(t0 + 1.95, "power", 0.8, [48, 68, 68, 68, 68])
        log.event(t0 + 3.0, "release", {"ma": 100})
        for e in fsm.on_release(t0 + 3.0):
            log.event(*e)
        log.event(t0 + 4.5, "onset", {"ma": 300})          # 2: nothing in view -> timeout
        for e in fsm.on_onset(t0 + 4.5) + fsm.tick(t0 + 6.0):
            log.event(*e)
        log.close()
        _, text, files = analyze(d)
        assert files[:2] == ["summary.txt", "grasps.csv"], files
        rows = list(csv.DictReader(open(os.path.join(log.dir, "grasps.csv"))))
        assert [r["result"] for r in rows] == ["grasp", "no object seen"], rows
        r = rows[0]
        assert (r["grip"], r["object"], r["latency_ms"], r["max_closure"]) == ("power", "bottle", "0", "0.8"), r
        assert abs(float(r["hold_s"]) - 1.1) < 0.01, r
        assert "100.0 ± 3.0" in text and "1 grasp, 1 no object seen" in text, text
    print("analyze ok")


if __name__ == "__main__":
    test_onset()
    test_squeeze()
    test_fusion()
    test_aim()
    test_closure()
    test_log_and_simhand()
    test_stream()
    test_analyze()
    print("ALL OK")
