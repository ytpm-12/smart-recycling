"""Run the local Smart Recycling UI with python web_app.py."""
import base64
import gc
import hashlib
import io
import json
import logging
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.classifier import WasteClassifier
from src.detector import WasteDetector
from src.models import (EXPERIMENTS, LOCK, available_models, candidates, checkpoint,
                        experiments, revision, validate_model)
from src.pipeline import process_frame
from src.presentation import category_counts

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
IMAGE_SIZE = 640
logger = logging.getLogger(__name__)
app = FastAPI(title="Smart Recycling", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")


@app.get("/")
def index():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/models")
def models():
    return {"models": list(available_models(ROOT))}


@app.get("/api/experiments")
def catalog():
    return {"experiments": experiments(ROOT), "imgsz": IMAGE_SIZE}


class DetectorSlot:
    """The caller holds LOCK from decode through encoding for the entire request."""

    def __init__(self):
        self.key = None
        self.detector = None

    def clear(self):
        cuda = self.key and self.key[2] == "0"
        self.key = self.detector = None
        # Ultralytics predictor and callback objects may form reference cycles.
        gc.collect()
        if cuda:
            import torch
            torch.cuda.empty_cache()

    def get(self, path, device, threshold):
        key = (path, revision(path), device, threshold)
        if self.key != key:
            if self.detector is not None:
                self.clear()
            detector = WasteDetector(str(path), device=device, imgsz=IMAGE_SIZE, confidence=threshold)
            validate_model(detector.model)
            self.detector, self.key = detector, key
        return self.detector


slot = DetectorSlot()


def decode_image(raw):
    import cv2
    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(400, "Image exceeds 25 megapixels.")
            if getattr(image, "is_animated", False):
                raise HTTPException(400, "Please use a still image.")
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (Image.DecompressionBombError, ValueError, OSError, SyntaxError, cv2.error) as exc:
        raise HTTPException(400, "Choose a valid JPEG, PNG or WebP image.") from exc
    if frame is None:
        raise HTTPException(400, "Image could not be decoded.")
    return frame


def _one(frame, name, path, device, threshold, classifier, warmup):
    import cv2
    low = min(.25, threshold)
    sha = checkpoint(path)
    if not sha:
        raise HTTPException(409, "A model changed or failed validation. Refresh and try again.")
    detector = slot.get(path, device, low)
    if warmup:
        detector.detect(frame)
    output, rows, ms = process_frame(frame, detector, classifier)
    ok, encoded = cv2.imencode(".png", output)
    if not ok:
        raise HTTPException(500, "Could not encode annotated image.")
    return {"model": name, "device": device, "threshold": threshold, "detection_threshold": low,
            "imgsz": IMAGE_SIZE, "sha256": sha, "rows": rows, "counts": category_counts(rows),
            "processing_ms": round(ms, 2),
            "image": "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")}


def _run(raw, model, device, threshold):
    with LOCK:
        if device == "0":
            import torch
            if not torch.cuda.is_available():
                raise HTTPException(400, "CUDA unavailable. Select CPU.")
        paths = candidates(ROOT)
        if model is not None and (model not in paths or not checkpoint(paths[model])):
            raise HTTPException(400, "Select an available trusted waste checkpoint.")
        frame = decode_image(raw)
        rules = (ROOT / "configs/waste_rules.json").read_bytes()
        classifier = WasteClassifier(json.loads(rules), threshold)
        if model is not None:
            return _one(frame, model, paths[model], device, threshold, classifier, False)
        ready = [(code, label) for code, (_, label) in EXPERIMENTS.items() if checkpoint(paths[label])]
        if len(ready) < 2:
            raise HTTPException(409, "Comparison requires at least two validated experiments.")
        results = []
        start = perf_counter()
        for code, name in ready:
            item = _one(frame, name, paths[name], device, threshold, classifier, True)
            item["id"] = code
            results.append(item)
        return {"results": results, "image_sha256": hashlib.sha256(raw).hexdigest(),
                "rules_sha256": hashlib.sha256(rules).hexdigest(), "imgsz": IMAGE_SIZE,
                "device": device, "threshold": threshold, "detection_threshold": min(.25, threshold),
                "width": frame.shape[1], "height": frame.shape[0],
                "comparison_ms": round((perf_counter() - start) * 1000, 2)}


def analyze(raw, model, device, threshold):
    return _run(raw, model, device, threshold)


def compare(raw, device, threshold):
    return _run(raw, None, device, threshold)


async def read_image(request):
    if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
        raise HTTPException(415, "Expected binary image data.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds 20 MB.")
        data.extend(chunk)
    if not data:
        raise HTTPException(400, "No image supplied.")
    return bytes(data)


async def execute(action, *args):
    try:
        return await run_in_threadpool(action, *args)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Local inference failed")
        raise HTTPException(500, "Analysis failed. Check the model and device in the local server log.") from exc


@app.post("/api/analyze")
async def api_analyze(request: Request, model: str, device: str = Query("cpu", pattern="^(cpu|0)$"),
                      threshold: float = Query(.5, ge=.1, le=.95)):
    raw = await read_image(request)
    if model not in await run_in_threadpool(available_models, ROOT):
        raise HTTPException(400, "Select an available trusted waste checkpoint.")
    return await execute(analyze, raw, model, device, threshold)


@app.post("/api/compare")
async def api_compare(request: Request, device: str = Query("cpu", pattern="^(cpu|0)$"),
                      threshold: float = Query(.5, ge=.1, le=.95)):
    return await execute(compare, await read_image(request), device, threshold)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8502)
