"""
Detector: thin wrapper around ultralytics YOLO.

- Accepts a PyTorch .pt (Mac, or Jetson without TensorRT) or a TensorRT
  .engine exported on the Jetson (`yolo export model=yolo26n.pt format=engine half=True`).
- Returns plain Detection tuples (class name, confidence, box), so nothing
  downstream depends on ultralytics.
- If only_grasp_classes is on, YOLO is asked only for classes that appear in
  grasp_map (e.g. COCO "bottle"), which saves NMS time and keeps the overlay
  clean. Classes in grasp_map that the model doesn't have (e.g. "bottle_cap"
  with COCO yolo26n.pt) are reported once at startup.
"""
from collections import namedtuple

import numpy as np

Detection = namedtuple("Detection", "cls conf box")   # box = (x1, y1, x2, y2) pixels


class Detector:
    def __init__(self, model_path, cfg, grasp_map):
        from ultralytics import YOLO   # imported here so the rest of the code loads fast

        self.cfg = cfg
        # task="detect" is needed for .engine files, harmless for .pt
        self.model = YOLO(model_path, task="detect")
        self.names = self.model.names               # {id: "name"}

        self.class_ids = None
        if cfg["only_grasp_classes"]:
            self.class_ids = [i for i, n in self.names.items() if n in grasp_map]
            missing = [n for n in grasp_map if n not in self.names.values()]
            if missing:
                print(f"[Detector] model has no class {missing} - those grasps can't trigger yet")
            if not self.class_ids:
                print("[Detector] WARNING: none of the grasp_map classes are in this model; "
                      "showing all classes instead")
                self.class_ids = None

        # Warm-up so the first real frame isn't slow (TensorRT/torch init).
        self.predict(np.zeros((cfg["imgsz"], cfg["imgsz"], 3), np.uint8))

    def predict(self, frame):
        r = self.model.predict(
            frame,
            imgsz=self.cfg["imgsz"],
            conf=self.cfg["min_conf"],
            classes=self.class_ids,
            device=self.cfg["device"],
            verbose=False,
        )[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        return [Detection(self.names[c], float(p), tuple(int(v) for v in b))
                for b, p, c in zip(xyxy, confs, clss)]
