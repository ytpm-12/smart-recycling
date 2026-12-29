"""Dependency-free helpers for the local web interface."""
from collections import Counter
from src.models import CLASS_NAMES, available_models
import csv
import io

DISPLAY_CATEGORIES = ("Recyclable", "Organic", "Hazardous", "Residual", "Uncertain")
TRAINED_CLASSES = frozenset(label.casefold() for label in CLASS_NAMES)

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
