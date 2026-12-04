"""
OutputStream: GraspSense's outputs, live over the network, for a simulation
(or anything else) to read while the pipeline runs.

    python main.py --stream             # serve on port 8765 (CONFIG["stream"])
    curl -N http://<jetson-ip>:8765/    # watch it from another computer

Format: Server-Sent Events (SSE), i.e. plain HTTP that never ends. Every
reader gets one message per camera frame (~30 per second), each a line

    data: {"t": 812.345, "state": "HOLD", "grasp": "power", ...}

followed by a blank line. Because it's plain HTTP, a web page reads it with
EventSource, Python with urllib, and anything else that can open a URL and
read lines. Several readers can connect at once; nothing is sent back.

The server runs in background threads and never makes the main loop wait:
each reader has a short queue, and a reader that falls behind loses its
oldest messages instead of slowing the hand down. Only the standard library
is used, so nothing new has to be installed on the Jetson.

Message fields (built by frame_message below):
  t           time.monotonic() of the camera frame: same clock as the logs
  state       IDLE / WAIT / HOLD (fusion state machine)
  grasp       grip sent to the hand ("open" when not holding)
  object      class that chose the grip (e.g. "bottle"), or null
  closure     0..1, how far the hand is closed toward that grip
  angles      {"thumb": deg, "index": ..., "middle", "ring", "pinky"}:
              flexion sent to the hand, 0 = straight, 90 = fully bent
  pulses_us   {"thumb": us, ...}: servo pulse widths for those angles (what
              the PCA9685 sends, or would send with the simulated hand)
  emg         {"value": newest raw sample (ADC counts), "ma": 50 ms moving
              average, "rest": rest mean, "on_thr", "off_thr" (null until
              calibrated), "calibrated", "phase" (rest / squeeze / done),
              "mvc" (squeeze level, null without one), "active" (between
              onset and release)}
  vision      {"scores": {grip: 0..1}, "best": grip with the top score or null}
  detections  [{"cls", "conf", "box": [x1, y1, x2, y2]}] in frame pixels
  frame       [width, height] of the camera frame
  events      [[t, name, detail], ...] logged since the previous message
              (onset, release, predict, state, ...), the same rows as events.csv
"""
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from hand.base import FINGERS


def _r(x, nd):
    """Round a number for the message; keep None as null."""
    return None if x is None else round(float(x), nd)


def frame_message(t, fsm, onset, hand, scores, detections, frame_shape, emg_value, events):
    """One stream message (a plain dict) describing this camera frame."""
    best = max(scores, key=scores.get) if scores else None
    if best is not None and scores[best] <= 0:
        best = None
    return {
        "t": round(t, 4),
        "state": fsm.state,
        "grasp": hand.grasp,
        "object": fsm.obj,
        # "open" is the open pose whatever closure reached it, so report 0 there
        "closure": 0.0 if hand.grasp == "open" else _r(hand.closure, 3),
        "angles": dict(zip(FINGERS, hand.angles or [])),
        "pulses_us": dict(zip(FINGERS, getattr(hand, "pulses", None) or [])),
        "emg": {
            "value": emg_value,
            "ma": _r(onset.ma, 1),
            "rest": _r(onset.mean, 1),
            "on_thr": _r(onset.on_thr, 1),
            "off_thr": _r(onset.off_thr, 1),
            "calibrated": onset.calibrated,
            "phase": onset.phase,
            "mvc": _r(onset.mvc, 1),
            "active": onset.active,
        },
        "vision": {"scores": {g: round(s, 3) for g, s in scores.items()}, "best": best},
        "detections": [{"cls": d.cls, "conf": round(d.conf, 3), "box": list(d.box)}
                       for d in detections],
        "frame": [frame_shape[1], frame_shape[0]],
        "events": [[round(et, 4), name, detail] for et, name, detail in events],
    }


def _put_latest(q, item):
    """Put without blocking; if the queue is full, drop its oldest item first."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class _Handler(BaseHTTPRequestHandler):
    """One thread per connected reader: forwards its queue to the socket."""

    def do_GET(self):
        if self.path.split("?")[0] != "/":
            self.send_error(404, "the stream is at /")
            return
        stream = self.server.stream
        q = stream._add_reader()   # register before replying, so no message is missed
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")   # let any web page read it
            self.end_headers()
            while True:
                data = q.get()
                if data is None:          # server is shutting down
                    break
                self.wfile.write(data)
                self.wfile.flush()
        except OSError:                   # reader went away (broken pipe, reset)
            pass
        finally:
            stream._remove_reader(q)

    def log_message(self, fmt, *args):    # no console line per request
        pass


class OutputStream:
    def __init__(self, cfg, port=None):
        host = cfg["host"]
        port = cfg["port"] if port is None else port
        self._queue_len = cfg["queue_len"]
        self._readers = set()             # one queue per connected reader
        self._lock = threading.Lock()
        self.server = ThreadingHTTPServer((host, port), _Handler)
        self.server.daemon_threads = True
        self.server.stream = self
        self.port = self.server.server_address[1]   # the real port (port 0 = any free one)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"[OutputStream] live outputs on http://{host}:{self.port}/ "
              f"(try: curl -N http://<this-machine's-ip>:{self.port}/)")

    def _add_reader(self):
        q = queue.Queue(maxsize=self._queue_len)
        with self._lock:
            self._readers.add(q)
        return q

    def _remove_reader(self, q):
        with self._lock:
            self._readers.discard(q)

    @property
    def n_readers(self):
        with self._lock:
            return len(self._readers)

    def send(self, msg):
        """Queue one message (a dict) for every connected reader. Never blocks."""
        with self._lock:
            readers = list(self._readers)
        if not readers:
            return                        # nobody listening: skip the JSON work
        data = ("data: " + json.dumps(msg, separators=(",", ":"), default=str) + "\n\n").encode()
        for q in readers:
            _put_latest(q, data)

    def close(self):
        with self._lock:
            readers = list(self._readers)
        for q in readers:
            _put_latest(q, None)          # tell each reader thread to finish
        self.server.shutdown()
        self.server.server_close()
