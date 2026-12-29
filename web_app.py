"""Local-only Smart Recycling web server. Run: python web_app.py"""
import base64
from functools import lru_cache
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.classifier import WasteClassifier, normalize
from src.detector import WasteDetector
from src.pipeline import process_frame
from src.presentation import available_models, TRAINED_CLASSES, category_counts

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
app = FastAPI(title="Smart Recycling", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
inference_lock = Lock()

@app.get("/")
def index():
    return FileResponse(ROOT / "web/index.html")

@app.get("/api/models")
def models():
    return {"models": list(available_models(ROOT))}

@lru_cache(maxsize=1)
def load_detector(path, revision, device, threshold):
    detector = WasteDetector(path, device=device, confidence=threshold)
    names = detector.model.names
    labels = list(names.values() if isinstance(names, dict) else names)
    if len(labels) != 6 or {normalize(str(x)) for x in labels} != TRAINED_CLASSES:
        raise ValueError("Checkpoint does not match the six trained waste classes.")
    return detector

def analyze(raw, model, device, threshold):
    import cv2
    import numpy as np

    candidates = available_models(ROOT)
    if model not in candidates:
        raise HTTPException(400, "Select an available trusted waste checkpoint.")
    if device == "0":
        import torch
        if not torch.cuda.is_available():
            raise HTTPException(400, "CUDA unavailable. Select CPU.")
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Image could not be decoded.")
    if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
        raise HTTPException(400, "Image exceeds 25 megapixels.")
    path = candidates[model]
    low = min(.25, threshold)
    with inference_lock:
        detector = load_detector(str(path), path.stat().st_mtime_ns, device, low)
        classifier = WasteClassifier.from_file(ROOT / "configs/waste_rules.json", threshold)
        output, rows, ms = process_frame(frame, detector, classifier)
        ok, encoded = cv2.imencode(".png", output)
    if not ok:
        raise HTTPException(500, "Could not encode annotated image.")
    return {"model": model, "device": device, "threshold": threshold, "detection_threshold": low,
            "rows": rows, "counts": category_counts(rows), "processing_ms": round(ms, 2),
            "image": "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")}

@app.post("/api/analyze")
async def api_analyze(request: Request, model: str, device: str = Query("cpu", pattern="^(cpu|0)$"),
                      threshold: float = Query(.5, ge=.1, le=.95)):
    if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
        raise HTTPException(415, "Expected binary image data.")
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds 20 MB.")
    if not data:
        raise HTTPException(400, "No image supplied.")
    if model not in available_models(ROOT):
        raise HTTPException(400, "Select an available trusted waste checkpoint.")
    try:
        return await run_in_threadpool(analyze, bytes(data), model, device, threshold)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Analysis failed: {exc}") from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8502)
