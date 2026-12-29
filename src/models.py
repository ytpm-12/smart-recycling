"""Trusted model locations, validation and the provenance of historical scores."""
import csv
import hashlib
import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock

from src.classifier import normalize

CLASS_NAMES = ("BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC")
EXPERIMENTS = {
    "E01": ("baseline", "YOLOv8n — Baseline"),
    "E02": ("comparator", "YOLOv8s — Comparator"),
    "E03": ("enhanced_v8n", "YOLOv8n — Enhanced"),
}
DEPLOYMENT = "Selected deployment model"
LOCK = RLock()
LOG = logging.getLogger(__name__)


def candidates(root):
    root = Path(root)
    paths = {label: root / "results" / "training" / run / "weights" / "best.pt"
             for run, label in EXPERIMENTS.values()}
    paths[DEPLOYMENT] = root / "models" / "best.pt"
    return paths


def revision(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def validate_model(model):
    names = model.names
    if isinstance(names, dict):
        if set(names) != set(range(len(CLASS_NAMES))):
            raise ValueError("Unexpected class IDs.")
        names = [names[i] for i in range(len(CLASS_NAMES))]
    if model.task != "detect" or tuple(map(normalize, names)) != tuple(map(normalize, CLASS_NAMES)):
        raise ValueError("Expected a detection checkpoint with the six material IDs in order.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=16)
def _inspect(path, version):
    # Cache only metadata. Discovery never puts models on the GPU.
    try:
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO
        model = YOLO(str(path))
        validate_model(model)
        checksum = digest(path)
        if revision(path) != version:
            return None
        return checksum
    except Exception:
        LOG.exception("Could not validate local model %s", path)
        return None


def checkpoint(path):
    with LOCK:
        try:
            return _inspect(path, revision(path)) if path.is_file() else None
        except OSError:
            return None


def available_models(root):
    return {name: path for name, path in candidates(root).items() if checkpoint(path)}


SCORES = {
    "precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)", "map50_95": "metrics/mAP50-95(B)",
}


def _read_verified(path, checksum, kind, weights_bytes):
    if not checksum or not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            return None
        if kind == "validation":
            rows = csv.DictReader(raw.decode("utf-8-sig").splitlines())
            row = max(rows, key=lambda x: float(x[SCORES["map50_95"]]))
            meta = {"epoch": int(row["epoch"]), "images": 1008}
        else:
            doc = json.loads(raw)
            if kind == "latency":
                if doc["weights_bytes"] != weights_bytes:
                    return None
                timing = {k: float(doc[k]) for k in ("median_ms", "p95_ms", "throughput_fps")}
                if any(not math.isfinite(v) or v <= 0 for v in timing.values()):
                    return None
                return {**timing, "frames": int(doc["frames"])}
            row = doc["metrics"]
            if doc["settings"]["split"] != "test" or row["weights_bytes"] != weights_bytes:
                return None
            meta = {"images": 505}
        scores = {k: float(row[key]) for k, key in SCORES.items()}
        if any(not 0 <= v <= 1 for v in scores.values()):
            return None
        return {**meta, **scores}
    except (KeyError, TypeError, ValueError, OSError, csv.Error):
        return None


def experiments(root):
    root = Path(root)
    results = root / "results"
    try:
        evidence = json.loads((root / "configs/experiment_hashes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        evidence = {}
    catalog = []
    for code, (run, label) in EXPERIMENTS.items():
        path = candidates(root)[label]
        sha = checkpoint(path)
        hashes = evidence.get(code, {})
        status = "ready" if sha else ("invalid" if path.exists() else "missing")
        size = path.stat().st_size if sha else None
        item = dict(id=code, model=label, status=status, weights_bytes=size,
                    sha256=sha, validation=None, test=None, latency=None)
        if sha and sha == hashes.get("weights"):
            files = {
                "validation": results / "training" / run / "results.csv",
                "test": results / "evaluation" / (run + "_test") / "metrics.json",
                "latency": results / (run + "_latency.json"),
            }
            for kind, source in files.items():
                item[kind] = _read_verified(source, hashes.get(kind), kind, size)
        catalog.append(item)
    return catalog
