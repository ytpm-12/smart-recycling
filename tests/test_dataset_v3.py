import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "yaml")),
                     "Requires the dataset dependencies")
class DatasetReviewTests(unittest.TestCase):
    def test_source_unchanged_and_split_leakage_removed(self):
        import cv2
        import numpy as np
        from scripts.prepare_dataset_v3 import build, CLASS_NAMES
        names = dict(enumerate(CLASS_NAMES))
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "source"
            dst = Path(d) / "v3"
            rng = np.random.default_rng(42)
            samples = [rng.integers(0, 256, (80, 80, 3), dtype=np.uint8) for _ in range(3)]
            for split, indexes in {"train": [0, 1, 2], "val": [1], "test": [2]}.items():
                for kind in ("images", "labels"):
                    (src / kind / split).mkdir(parents=True)
                for i in indexes:
                    stem = split + str(i)
                    cv2.imwrite(str(src / "images" / split / (stem+".png")), samples[i])
                    (src / "labels" / split / (stem+".txt")).write_text("1 0.5 0.5 0.4 0.4")
            def snapshot():
                return {p: hashlib.sha256(p.read_bytes()).digest() for p in src.rglob("*") if p.is_file()}
            before = snapshot()
            result = build(src, dst, names)
            self.assertEqual(snapshot(), before)
            self.assertEqual(result["images"]["train_retained"], 1)
            self.assertEqual(result["images"]["train_quarantine"], 2)
            self.assertFalse((dst / "images/test").exists())
            self.assertEqual(json.loads((dst / "review.json").read_text())["manifest_sha256"],
                             hashlib.sha256((dst / "manifest.csv").read_bytes()).hexdigest())
            for invalid in (dst, src, src/"child"):
                with self.assertRaises(ValueError):
                    build(src, invalid, names)

    def test_manual_annotation_is_restricted_to_reviewed_image(self):
        from scripts.prepare_dataset_v3 import review_annotation, REPAIRS
        digest = next(iter(REPAIRS))
        self.assertTrue(review_annotation(digest, b"", (640, 640), "train")[0])
        self.assertFalse(review_annotation(digest, b"", (640, 640), "val")[0])
        self.assertFalse(review_annotation(digest, b"", (320, 640), "train")[0])
        self.assertFalse(review_annotation("unknown", b"", (640, 640), "train")[0])
        self.assertEqual(review_annotation(digest, b"existing", (640,640), "train")[0], b"existing")
