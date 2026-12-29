import argparse
import json
from pathlib import Path
import statistics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    import cv2
    from src.detector import WasteDetector
    from src.classifier import WasteClassifier
    from src.pipeline import process_frame
    detector = WasteDetector(a.weights, a.device, a.imgsz)
    classifier = WasteClassifier.from_file("configs/waste_rules.json")
    files = sorted(f for f in Path(a.images).rglob("*") if f.suffix.lower() in {".jpg",".jpeg",".png"})
    frames = [frame for f in files if (frame := cv2.imread(str(f))) is not None]
    if not frames:
        raise ValueError("No readable benchmark images.")
    for _ in range(5):
        process_frame(frames[0], detector, classifier)
    times = [process_frame(frame, detector, classifier)[2] for frame in frames]
    sorted_ms = sorted(times)
    import math
    report = {"settings":vars(a), "frames":len(times), "median_ms":statistics.median(times),
        "p95_ms":sorted_ms[math.ceil(len(times)*.95)-1], "throughput_fps":1000/statistics.mean(times),
        "weights_bytes":Path(a.weights).stat().st_size,
        "scope":"decoded frame inference, classification and annotation; excludes capture, decode and browser transport"}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
