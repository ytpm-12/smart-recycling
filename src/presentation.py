"""Dependency-free helpers for the local web interface."""
from collections import Counter
from pathlib import Path
import csv
import io

DISPLAY_CATEGORIES = ("Recyclable", "Organic", "Hazardous", "Residual", "Uncertain")
TRAINED_CLASSES = frozenset({"biodegradable", "cardboard", "glass", "metal", "paper", "plastic"})

def available_models(root):
    """Expose only fixed, trusted local checkpoint locations."""
    root = Path(root)
    candidates = {
        "YOLOv8n — Baseline": root / "results/training/baseline/weights/best.pt",
        "YOLOv8s — Comparator": root / "results/training/comparator/weights/best.pt",
        "Selected deployment model": root / "models/best.pt",
    }
    return {name: p for name, p in candidates.items() if p.is_file()}

def category_counts(rows):
    counts = Counter(r["category"] for r in rows)
    return {category: counts.get(category, 0) for category in DISPLAY_CATEGORIES}

def export_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["object_id", "class_id", "label", "confidence", "x1", "y1", "x2", "y2", "category", "reason"])
    for i, row in enumerate(rows, 1):
        writer.writerow([i, row["class_id"], row["label"], row["confidence"], *row["bbox"], row["category"], row["reason"]])
    return stream.getvalue()
