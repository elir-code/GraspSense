"""
GraspSense main loop.

    python main.py                                  # everything simulated, webcam 0
    python main.py --camera video --video clip.mp4
    python main.py --emg replay --replay logs/<session>/emg.csv
    python main.py --emg real --camera csi --hand real --model yolo26n.engine   # Jetson
    python main.py --stream                         # + live outputs on port 8765
    python main.py --emg real --camera csi --model yolo26n.engine --stream   # Jetson, real EMG,
                                                    # simulated hand (no arm attached)

One iteration per camera frame:
    1. grab frame (timestamped with time.monotonic())
    2. YOLO -> detections -> frames.csv + fusion history (aim-weighted:
       boxes on the grasp row of the image count most)
    3. drain all EMG samples that arrived since last frame -> emg.csv
       and feed them one by one to the onset detector; onset / release
       events go to the fusion state machine
    4. fusion tick (services WAIT: retry / timeout)
    5. hand <- grip shape from fusion, closure from EMG effort -> hand.csv
    6. draw overlay (incl. vision score per grip type)
    7. with --stream: send this frame's outputs to any connected reader
       (stream.py), then handle keys
Hardware backends are imported only when selected, so the all-simulated mode
runs on a Mac with nothing but numpy, opencv-python and ultralytics.

Keys (any OpenCV window focused): q / ESC quit, c recalibrate,
SPACE toggle contraction (SimEMG only).
"""
import argparse
import os
import signal
import sys
import time

# Never let ultralytics pip-install packages at runtime: on the Jetson that
# could pull in opencv-python or a different numpy. Must be set before
# ultralytics is imported (it is imported lazily inside Detector).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2

from config import CONFIG
from emg.onset import OnsetDetector
from fusion.state_machine import HOLD, GraspFSM
from hand.base import closure_from_emg
from session_log import SessionLog
from ui import Overlay
from vision.detector import Detector
from vision.source import FrameSource

WINDOW = "GraspSense"


def parse_args():
    p = argparse.ArgumentParser(description="GraspSense: EMG + vision grasp prediction")
    p.add_argument("--emg", choices=["sim", "replay", "real"], default="sim")
    p.add_argument("--camera", choices=["webcam", "csi", "video"], default="webcam")
    p.add_argument("--hand", choices=["sim", "real"], default="sim")
    p.add_argument("--model", default=CONFIG["vision"]["model"], help=".pt or .engine")
    p.add_argument("--cam-index", type=int, default=0, help="webcam index")
    p.add_argument("--video", help="video file for --camera video")
    p.add_argument("--replay", help="CSV (t, env) for --emg replay")
    p.add_argument("--device", help="override inference device, e.g. cpu, mps, 0")
    p.add_argument("--calib-s", type=float, help="override rest-calibration length")
    p.add_argument("--mvc-s", type=float,
                   help="squeeze-calibration length after the rest one (default: "
                        f"{CONFIG['onset']['mvc_s']} s with --emg real, off otherwise; 0 = off)")
    p.add_argument("--no-aim", action="store_true",
                   help="grip from detection confidence only, ignoring where the object is in "
                        "the image (use when the camera isn't on the wrist)")
    p.add_argument("--stream", nargs="?", type=int, const=CONFIG["stream"]["port"], metavar="PORT",
                   help="serve live outputs (state, grip, closure, finger angles, EMG, detections) "
                        "over HTTP for a simulation to read; port %(const)s if none given")
    return p.parse_args()


def make_emg(args):
    cfg = CONFIG["emg"]
    if args.emg == "sim":
        from emg.sim import SimEMG
        return SimEMG(cfg)
    if args.emg == "replay":
        if not args.replay:
            sys.exit("--emg replay needs --replay PATH.csv")
        from emg.replay import ReplayEMG
        return ReplayEMG(cfg, args.replay)
    from emg.mcp3008 import MCP3008EMG          # real hardware, imported only here
    return MCP3008EMG(cfg)


def make_hand(args):
    if args.hand == "sim":
        from hand.sim import SimHand
        return SimHand(CONFIG["poses"], CONFIG["hand"])   # shows the servo pulses too
    from hand.pca9685 import PCA9685Hand        # real hardware, imported only here
    return PCA9685Hand(CONFIG["poses"], CONFIG["hand"])


def main():
    args = parse_args()
    if args.device:
        CONFIG["vision"]["device"] = args.device
    if args.calib_s is not None:
        CONFIG["onset"]["calib_s"] = args.calib_s
    if args.mvc_s is not None:
        CONFIG["onset"]["mvc_s"] = args.mvc_s
    elif args.emg != "real":
        CONFIG["onset"]["mvc_s"] = 0.0      # sim / replay: no squeeze step unless asked
    if args.no_aim:
        CONFIG["fusion"]["aim_weighting"] = False

    # `kill` (SIGTERM) gets the same clean exit as Ctrl+C: hand opened, servos off.
    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)

    log = SessionLog(CONFIG["log_dir"], CONFIG, sys.argv)

    # Slow things first (model load + warm-up), then start the EMG stream so
    # no samples pile up while we wait.
    print(f"[main] loading {args.model}")
    detector = Detector(args.model, CONFIG["vision"], CONFIG["grasp_map"])
    camera = FrameSource(args.camera, CONFIG["vision"], index=args.cam_index, path=args.video)
    out_stream = None
    if args.stream is not None:            # before the hand, so a port error can't leave servos on
        from stream import OutputStream, frame_message
        try:
            out_stream = OutputStream(CONFIG["stream"], port=args.stream)
        except OSError as e:
            sys.exit(f"--stream: can't serve on port {args.stream}: {e}")
    hand = make_hand(args)
    emg = make_emg(args)
    onset = OnsetDetector(CONFIG["onset"])
    fsm = GraspFSM(CONFIG["fusion"], CONFIG["grasp_map"])
    overlay = Overlay(CONFIG["grasp_map"], CONFIG["fusion"])
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    # Every event goes to events.csv and, with --stream, out with the next frame.
    events = []

    def event(t, name, detail=""):
        log.event(t, name, detail)
        events.append((t, name, detail))

    help_text = "q quit | c recalibrate" + (" | SPACE contract" if args.emg == "sim" else "")
    event(time.monotonic(), "start",
          {"emg": args.emg, "camera": args.camera, "hand": args.hand, "model": args.model})

    fps, last_t = 0.0, time.monotonic()
    frame_size_logged = False
    emg_value = None                  # newest raw EMG sample, for the stream
    try:
        emg.start()                   # inside try: if the ADC fails, the hand still opens and stops
        while True:
            # 1. frame
            t_frame, frame = camera.read()
            if frame is None:
                event(time.monotonic(), "camera_end")
                break
            if not frame_size_logged:     # needed to redo aim weights from frames.csv later
                event(t_frame, "camera", {"w": frame.shape[1], "h": frame.shape[0]})
                frame_size_logged = True

            # 2. detections (frame height -> aim weighting in fusion)
            t0 = time.monotonic()
            dets = detector.predict(frame)
            infer_ms = (time.monotonic() - t0) * 1000
            log.frame(t_frame, dets)
            fsm.add_detections(t_frame, dets, frame.shape[0])

            # 3. EMG: every sample since the last frame, in order
            samples = emg.drain()
            log.emg(samples)
            if samples:
                emg_value = samples[-1][1]
            for t, v in samples:
                ev = onset.update(t, v)
                if ev is None:
                    continue
                kind, info = ev
                event(t, kind, info)
                if kind == "onset":
                    fsm_events = fsm.on_onset(t)
                elif kind == "release":
                    fsm_events = fsm.on_release(t)
                else:
                    fsm_events = []
                for e in fsm_events:
                    event(*e)

            # 4. fusion housekeeping (WAIT retry / timeout)
            for e in fsm.tick(time.monotonic()):
                event(*e)

            # 5. hand: the camera chose the grip shape (fsm.grasp), EMG effort
            #    sets how far it closes while held; open otherwise
            closure = closure_from_emg(onset, CONFIG["hand"]) if fsm.state == HOLD else 0.0
            if hand.set(fsm.grasp, closure):
                log.hand(time.monotonic(), hand.grasp, hand.closure, hand.angles, hand.pulses)

            # 6. display + keys
            scores, top, _ = fsm.scores(t_frame)     # live vision score per grip type
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
            last_t = now
            cv2.imshow(WINDOW, overlay.draw(frame, dets, onset, fsm, scores, top, closure,
                                            fps, infer_ms, help_text))
            log.flush(every_s=1.0)

            # 7. live outputs (--stream); events stay queued until a frame carries them
            if out_stream:
                out_stream.send(frame_message(t_frame, fsm, onset, hand, scores, dets,
                                              frame.shape, emg_value, events))
            events.clear()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                now = time.monotonic()
                for e in fsm.on_release(now):
                    event(*e)
                onset.recalibrate()
                event(now, "recalibrate")
            else:
                emg.handle_key(key)
    except KeyboardInterrupt:
        pass
    finally:
        # Hand first: whatever fails after this, the hand opens and (real
        # hand) every servo output is switched off.
        try:
            hand.set_grasp("open")
        finally:
            hand.close()
        log.event(time.monotonic(), "stop")
        if out_stream:
            out_stream.close()
        emg.stop()
        camera.release()
        log.close()
        cv2.destroyAllWindows()
        print(f"[main] session saved in {log.dir}")


if __name__ == "__main__":
    main()
