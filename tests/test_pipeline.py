import importlib.util
import unittest
from src.classifier import WasteClassifier
from src.detector import Detection
from src.pipeline import process_frame

HAS_IMAGE_DEPS = all(importlib.util.find_spec(name) is not None for name in ("cv2", "numpy"))

class FakeDetector:
    def __init__(self, detections):
        self.detections = detections
    def detect(self, frame):
        return self.detections

@unittest.skipUnless(HAS_IMAGE_DEPS, "OpenCV/NumPy not installed")
class PipelineTests(unittest.TestCase):
    def test_two_detections_and_no_input_mutation(self):
        import numpy as np
        frame = np.zeros((140, 300, 3), dtype=np.uint8)
        detector = FakeDetector([
            Detection(5, "PLASTIC", .9, (10, 30, 90, 90)),
            Detection(0, "BIODEGRADABLE", .3, (150, 50, 200, 100)),
        ])
        classifier = WasteClassifier({"PLASTIC": "Recyclable", "BIODEGRADABLE": "Organic"})
        output, rows, ms = process_frame(frame, detector, classifier)
        self.assertEqual([r["category"] for r in rows], ["Recyclable", "Uncertain"])
        self.assertEqual(rows[0]["bbox"], (10, 30, 90, 90))
        self.assertTrue((frame == 0).all())
        self.assertTrue((output != 0).any())
        self.assertGreaterEqual(ms, 0)

    def test_no_detection(self):
        import numpy as np
        frame = np.zeros((140, 300, 3), dtype=np.uint8)
        output, rows, _ = process_frame(frame, FakeDetector([]), WasteClassifier({}))
        self.assertEqual(rows, [])
        self.assertTrue(np.array_equal(output, frame))
