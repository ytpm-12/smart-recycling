import argparse
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--name", required=True)
    a = p.parse_args()
    from ultralytics import YOLO
    data = Path(a.data).resolve(strict=True)
    YOLO(a.model).train(data=str(data), epochs=a.epochs, batch=a.batch,
        imgsz=a.imgsz, device=a.device, seed=42, workers=0,
        project=str(Path("results/training").resolve()), name=a.name,
        exist_ok=False, plots=True)

if __name__ == "__main__":
    main()
