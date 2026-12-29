"""Exercise the API without private checkpoints or a GPU."""
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import models
from src.detector import Detection


class RegistryTests(unittest.TestCase):
    def test_exact_detection_schema(self):
        names = dict(enumerate(models.CLASS_NAMES))
        models.validate_model(SimpleNamespace(task="detect", names=names))
        for wrong in (list(reversed(models.CLASS_NAMES)), {**names, 6: "OTHER"},
                      {**names, 0: "PAPER"}, {1: "PLASTIC"}):
            with self.assertRaises(ValueError):
                models.validate_model(SimpleNamespace(task="detect", names=wrong))
        with self.assertRaises(ValueError):
            models.validate_model(SimpleNamespace(task="segment", names=names))

    def test_metrics_require_original_bytes_and_actual_split(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.json"
            scores = {key: .51 for key in models.SCORES.values()}
            blob = dict(settings=dict(split="test"), metrics=dict(scores, weights_bytes=10))
            path.write_text(json.dumps(blob))
            sha = models.digest(path)
            self.assertEqual(models._read_verified(path, sha, "test", 10)["recall"], .51)
            self.assertIsNone(models._read_verified(path, sha, "test", 11))
            blob["settings"]["split"] = "val"
            path.write_text(json.dumps(blob))
            self.assertIsNone(models._read_verified(path, sha, "test", 10))
            self.assertIsNone(models._read_verified(path, models.digest(path), "test", 10))

    def test_missing_and_invalid_checkpoints_are_not_selectable(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.models._inspect", return_value=None):
            path = next(iter(models.candidates(tmp).values()))
            path.parent.mkdir(parents=True)
            path.touch()
            self.assertEqual(models.available_models(tmp), {})
            self.assertEqual([m["status"] for m in models.experiments(tmp)],
                             ["invalid", "missing", "missing"])


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("cv2", "fastapi", "httpx", "PIL")),
                     "Requires image and web dependencies")
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        import web_app
        from fastapi.testclient import TestClient
        self.web = web_app
        self.client = TestClient(self.web.app)
        self.addCleanup(self.client.close)
        self.png = cv2.imencode(".png", np.zeros((128, 320, 3), dtype=np.uint8))[1].tobytes()

    def post(self, params=None, data=None):
        return self.client.post("/api/compare", params=params, content=self.png if data is None else data,
                                headers={"Content-Type": "application/octet-stream"})

    def test_common_frame_thresholds_and_output(self):
        import base64
        records = []
        class Detector:
            def __init__(self, path, device, imgsz, confidence):
                self.model = SimpleNamespace(task="detect", names=models.CLASS_NAMES)
                self.name = Path(path).parents[1].name
                records.append((self.name, device, imgsz, confidence))

            def detect(self, frame):
                records.append(id(frame))
                return [] if self.name == "enhanced_v8n" else [
                    Detection(5, "PLASTIC", .55, (10, 10, 80, 90))]
        with patch.object(self.web, "checkpoint", return_value="sha"), \
             patch.object(self.web, "revision", return_value=1), \
             patch.object(self.web, "WasteDetector", Detector), \
             patch.object(self.web, "slot", self.web.DetectorSlot()), \
             patch.object(self.web, "decode_image", wraps=self.web.decode_image) as decode:
            response = self.post({"threshold": .65})
        self.assertEqual(response.status_code, 200)
        decode.assert_called_once()
        data = response.json()
        self.assertEqual(data["image_sha256"], hashlib.sha256(self.png).hexdigest())
        self.assertEqual([r["id"] for r in data["results"]], ["E01", "E02", "E03"])
        self.assertEqual(len(set(v for v in records if isinstance(v, int))), 1)
        self.assertEqual(records[::3], [(name, "cpu", 640, .25)
                         for name in ("baseline", "comparator", "enhanced_v8n")])
        for r in data["results"]:
            self.assertEqual(r["threshold"], .65)
            self.assertTrue(base64.b64decode(r["image"].split(",")[1]).startswith(b"\x89PNG"))
            self.assertEqual(r["counts"]["Uncertain"], int(r["id"] != "E03"))

    def test_invalid_image_limits_and_args(self):
        self.assertEqual(self.post(data=b"").status_code, 400)
        self.assertEqual(self.post(data=b"garbage").status_code, 400)
        for params in ({"threshold": 2}, {"device": "cuda:5"}):
            self.assertEqual(self.post(params).status_code, 422)
        with patch.object(self.web, "MAX_PIXELS", 32), patch("cv2.imdecode") as decode:
            self.assertEqual(self.post().status_code, 400)
            decode.assert_not_called()
        with patch.object(self.web, "MAX_BYTES", 1):
            self.assertEqual(self.post().status_code, 413)

    def test_partial_catalog_and_redacted_errors(self):
        with patch.object(self.web, "checkpoint", side_effect=["one", None, None]):
            self.assertEqual(self.post().status_code, 409)
        with patch.object(self.web, "compare", side_effect=RuntimeError("private/path")), \
             self.assertLogs("web_app", level="ERROR"):
            response = self.post()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private/path", response.text)

    def test_static_comparison(self):
        self.assertIn("Compare models", self.client.get("/").text)
        for path in ("compare.js", "compare.css"):
            self.assertEqual(self.client.get("/assets/" + path).status_code, 200)
