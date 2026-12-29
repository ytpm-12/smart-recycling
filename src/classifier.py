"""Configurable waste sorting recommendations, independent of ML libraries."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

CATEGORIES = {"Recyclable", "Organic", "Hazardous", "Residual", "Uncertain"}

def normalize(label: str) -> str:
    return " ".join(label.replace("_", " ").casefold().split())

@dataclass(frozen=True)
class Decision:
    category: str
    reason: str

class WasteClassifier:
    def __init__(self, rules: dict[str, str], threshold: float = 0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        self.rules = {normalize(k): v for k, v in rules.items()}
        if not set(self.rules.values()) <= CATEGORIES:
            raise ValueError("Invalid category in sorting rules.")
        self.threshold = threshold

    @classmethod
    def from_file(cls, path: str | Path, threshold: float = 0.5):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), threshold)

    def classify(self, label: str, confidence: float) -> Decision:
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            return Decision("Uncertain", "Invalid detector score")
        if confidence < self.threshold:
            return Decision("Uncertain", "Low detector confidence")
        category = self.rules.get(normalize(label))
        if not category or category == "Uncertain":
            return Decision("Uncertain", "No definitive sorting rule")
        return Decision(category, "Configured sorting rule; verify locally")
