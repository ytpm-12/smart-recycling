import csv
import io
import unittest
from src.session_analytics import append_scan, export_history, scan_record, summarize, HISTORY_LIMIT

class AnalyticsTests(unittest.TestCase):
    def record(self, rows, ms):
        return scan_record(rows, model="YOLOv8n", device="cpu", source="Image upload",
                           decision_threshold=.5, detection_threshold=.25, ms=ms)

    def test_empty_dashboard(self):
        stats = summarize([])
        self.assertEqual(stats["scans"], 0)
        self.assertIsNone(stats["median_ms"])

    def test_combined_scans_and_csv(self):
        records = [
            self.record([{"label": "PLASTIC", "category": "Recyclable"},
                         {"label": "PAPER", "category": "Uncertain"}], 200),
            self.record([{"label": "BIODEGRADABLE", "category": "Organic"}], 100),
            self.record([], 150),
        ]
        stats = summarize(records)
        self.assertEqual(stats["scans"], 3)
        self.assertEqual(stats["detections"], 3)
        self.assertEqual(stats["categories"]["Uncertain"], 1)
        self.assertEqual(stats["median_ms"], 150)
        parsed = list(csv.DictReader(io.StringIO(export_history(records))))
        self.assertEqual(parsed[0]["Recyclable"], "1")
        self.assertEqual(parsed[2]["detections"], "0")
        self.assertNotIn("image", records[0])

    def test_limit(self):
        record = self.record([], 1)
        records = []
        for _ in range(HISTORY_LIMIT + 1):
            records = append_scan(records, record)
        self.assertEqual(len(records), HISTORY_LIMIT)

if __name__ == "__main__":
    unittest.main()
