"""YOLO wrapper; only loads explicitly supplied local trained weights."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]

class WasteDetector:
    def __init__(self, weights, device="cpu", imgsz=640, confidence=0.25):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Trained weights not found: {path}")
        from ultralytics import YOLO
        self.model = YOLO(str(path), task="detect")
        self.device, self.imgsz, self.confidence = device, imgsz, confidence
        self.lock = Lock()

    def detect(self, frame):
        with self.lock:
            result = self.model.predict(frame, device=self.device,
                imgsz=self.imgsz, conf=self.confidence, verbose=False)[0]
            boxes = result.boxes
            if boxes is None:
                return []
            coords = boxes.xyxy.cpu().tolist()
            ids = boxes.cls.cpu().tolist()
            scores = boxes.conf.cpu().tolist()
            return [Detection(int(i), str(result.names[int(i)]), float(s),
                      tuple(round(v) for v in xy))
                    for xy, i, s in zip(coords, ids, scores)]
