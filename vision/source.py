"""
FrameSource: one interface for webcam, video file and Jetson CSI camera.

    src = FrameSource("webcam", cfg, index=0)
    t, frame = src.read()     # t = time.monotonic() right after capture
    src.release()

read() returns (None, None) when the source has ended or failed.

CSI camera (Jetson): GStreamer pipeline
    nvarguscamerasrc (1920x1080 @ 30, in NVMM GPU memory)
      -> nvvidconv  (hardware scale to 1280x720, output BGRx in CPU memory)
      -> videoconvert (BGRx -> BGR; nvvidconv cannot emit 3-channel BGR)
      -> appsink drop=1 max-buffers=1
`drop=1 max-buffers=1` makes appsink keep only the newest frame, so if
inference is slower than 30 fps we always process the latest image instead
of a growing backlog (lower latency, which matters for "before contact").
OpenCV must be built with GStreamer (JetPack's system OpenCV is).
"""
import time

import cv2


def csi_pipeline(c):
    return (
        f"nvarguscamerasrc sensor-id={c['csi_sensor_id']} ! "
        f"video/x-raw(memory:NVMM), width={c['csi_capture_w']}, height={c['csi_capture_h']}, "
        f"framerate={c['csi_fps']}/1 ! "
        f"nvvidconv ! video/x-raw, width={c['csi_out_w']}, height={c['csi_out_h']}, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! "
        f"appsink drop=1 max-buffers=1"
    )


class FrameSource:
    def __init__(self, kind, cfg, index=0, path=None):
        self.kind = kind
        self.cfg = cfg
        self.path = path
        if kind == "webcam":
            self.cap = cv2.VideoCapture(index)
        elif kind == "video":
            if not path:
                raise ValueError("--camera video needs --video PATH")
            self.cap = cv2.VideoCapture(path)
        elif kind == "csi":
            pipe = csi_pipeline(cfg)
            print("[FrameSource] GStreamer:", pipe)
            self.cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        else:
            raise ValueError(f"unknown camera kind {kind!r}")

        if not self.cap.isOpened():
            hint = ""
            if kind == "csi":
                hint = (" (is OpenCV built with GStreamer? check "
                        "cv2.getBuildInformation(); is nvargus-daemon running?)")
            raise RuntimeError(f"could not open {kind} camera{hint}")

        # For video files: pace playback at the file's FPS.
        fps = self.cap.get(cv2.CAP_PROP_FPS) if kind == "video" else 0
        self._period = 1.0 / fps if fps and fps > 0 else 0.0
        self._next_t = None

    def read(self):
        if self.kind == "video" and self.cfg["video_realtime"] and self._period:
            now = time.monotonic()
            if self._next_t is None:
                self._next_t = now
            if now < self._next_t:
                time.sleep(self._next_t - now)
            self._next_t = max(self._next_t + self._period, time.monotonic() - self._period)

        ok, frame = self.cap.read()
        if not ok and self.kind == "video" and self.cfg["video_loop"]:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # rewind and try once more
            ok, frame = self.cap.read()
        if not ok:
            return None, None
        return time.monotonic(), frame

    def release(self):
        self.cap.release()
