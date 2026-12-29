import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["val","test"], default="test")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    from ultralytics import YOLO
    weights = Path(a.weights).resolve(strict=True)
    data = Path(a.data).resolve(strict=True)
    metrics = YOLO(str(weights)).val(data=str(data), split=a.split, device=a.device,
        imgsz=a.imgsz, workers=0, plots=True,
        project=str(Path("results/evaluation").resolve()), name=a.name)
    scores = {k: float(v) for k,v in metrics.results_dict.items()}
    precision, recall = float(metrics.box.mp), float(metrics.box.mr)
    scores["F1_from_mean_precision_recall"] = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    scores["weights_bytes"] = weights.stat().st_size
    out = Path(metrics.save_dir) / "metrics.json"
    out.write_text(json.dumps({"settings":vars(a), "metrics": scores}, indent=2))
    print(out)

if __name__ == "__main__":
    main()
