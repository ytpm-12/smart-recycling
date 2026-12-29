"""In-memory scan summaries. No photos or live video frames are stored here."""
from collections import Counter
import csv
import io
from datetime import datetime, timezone
from statistics import median

from src.presentation import category_counts, DISPLAY_CATEGORIES

HISTORY_LIMIT = 200

def scan_record(rows, *, model, device, source, decision_threshold, detection_threshold, ms):
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "device": device,
        "source": source,
        "decision_threshold": decision_threshold,
        "detection_threshold": detection_threshold,
        "detections": len(rows),
        "processing_ms": round(ms, 2),
        "categories": category_counts(rows),
        "materials": dict(Counter(r["label"] for r in rows)),
    }

def summarize(records):
    categories = {category: 0 for category in DISPLAY_CATEGORIES}
    materials = Counter()
    for record in records:
        for name in categories:
            categories[name] += record["categories"].get(name, 0)
        materials.update(record["materials"])
    return {
        "scans": len(records),
        "detections": sum(r["detections"] for r in records),
        "categories": categories,
        "materials": dict(materials),
        "median_ms": median(r["processing_ms"] for r in records) if records else None,
    }

def append_scan(records, record):
    return [*records, record][-HISTORY_LIMIT:]

def export_history(records):
    output = io.StringIO(newline="")
    fields = ["time", "model", "device", "source", "decision_threshold", "detection_threshold",
              "detections", "processing_ms", *DISPLAY_CATEGORIES]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        writer.writerow({**record, **record["categories"]})
    return output.getvalue()
