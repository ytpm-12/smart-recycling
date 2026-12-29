import csv
import io
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from src.classifier import WasteClassifier
from src.presentation import available_models, category_counts, export_csv, TRAINED_CLASSES

ROOT = Path(__file__).resolve().parents[1]

class PresentationTests(unittest.TestCase):
    def test_all_six_material_rules(self):
        classifier = WasteClassifier.from_file(ROOT / "configs/waste_rules.json")
        for material in TRAINED_CLASSES:
            expected = "Organic" if material == "biodegradable" else "Recyclable"
            self.assertEqual(classifier.classify(material.upper(), .9).category, expected)
            self.assertEqual(classifier.classify(material.upper(), .2).category, "Uncertain")

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(available_models(tmp), {})

    def test_model_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results/training/baseline/weights/best.pt"
            p.parent.mkdir(parents=True)
            p.touch()
            with patch("src.models._inspect", return_value="verified"):
                self.assertEqual(available_models(tmp), {"YOLOv8n — Baseline": p})

    def test_summary_and_export(self):
        rows = [{"class_id": 5, "label": "PLASTIC", "confidence": .85,
                 "bbox": (5, 7, 17, 29), "category": "Recyclable", "reason": "Configured sorting rule"},
                {"class_id": 0, "label": "BIODEGRADABLE", "confidence": .3,
                 "bbox": (1, 2, 3, 4), "category": "Uncertain", "reason": "Low detector confidence"}]
        counts = category_counts(rows)
        self.assertEqual(sum(counts.values()), 2)
        self.assertEqual(counts["Recyclable"], 1)
        self.assertEqual(counts["Uncertain"], 1)
        exported = list(csv.DictReader(io.StringIO(export_csv(rows))))
        self.assertEqual(exported[0]["label"], "PLASTIC")
        self.assertEqual(exported[0]["x2"], "17")
        self.assertEqual(exported[1]["category"], "Uncertain")

    def test_empty_summary(self):
        self.assertEqual(sum(category_counts([]).values()), 0)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(export_csv([]))))), 0)

if __name__ == "__main__":
    unittest.main()
