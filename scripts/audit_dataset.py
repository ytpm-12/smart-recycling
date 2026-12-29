"""Audit a conventional YOLO detection folder before training."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

def audit(root, names):
    root = Path(root)
    issues, stats, hashes = [], {}, {}
    for split in ("train", "val", "test"):
        image_root = root / "images" / split
        label_root = root / "labels" / split
        images = sorted(p for p in image_root.rglob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"})
        counts = Counter()
        if not images:
            issues.append(f"{split}: no images")
        for image in images:
            h = hashlib.sha256(image.read_bytes()).hexdigest()
            if h in hashes and hashes[h][0] != split:
                issues.append(f"Cross-split duplicate: {image} / {hashes[h][1]}")
            hashes[h] = (split, str(image))
            label = label_root / image.relative_to(image_root).with_suffix(".txt")
            if not label.exists():
                issues.append(f"Missing label: {label} (confirm intentional background)")
                continue
            for i, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError("Expected 5 detection fields")
                    cls = int(fields[0])
                    x,y,w,h = map(float, fields[1:])
                    if cls not in names or not all(map(math.isfinite,(x,y,w,h))):
                        raise ValueError("Invalid class or coordinate")
                    if not (0 < w <= 1 and 0 < h <= 1 and
                            x-w/2 >= -1e-5 and y-h/2 >= -1e-5 and
                            x+w/2 <= 1+1e-5 and y+h/2 <= 1+1e-5):
                        raise ValueError("Invalid normalized bounding box")
                    counts[cls] += 1
                except ValueError as exc:
                    issues.append(f"{label}:{i}: {exc}")
        image_stems = {i.relative_to(image_root).with_suffix("") for i in images}
        for label in label_root.rglob("*.txt"):
            if label.relative_to(label_root).with_suffix("") not in image_stems:
                issues.append(f"Orphan label: {label}")
        stats[split] = {"images":len(images), "objects_by_class": {v:counts[k] for k,v in names.items()}}
    return {"stats":stats, "issues":issues,
            "limitations":"Exact byte duplicates only; manually review near duplicates, licensing, image readability and annotation quality."}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--data", required=True, help="YAML file with names")
    p.add_argument("--output", default="results/dataset_audit.json")
    a = p.parse_args()
    import yaml
    names = yaml.safe_load(Path(a.data).read_text())["names"]
    names = dict(enumerate(names)) if isinstance(names,list) else {int(k):v for k,v in names.items()}
    if not names or set(names) != set(range(len(names))) or len(set(names.values())) != len(names):
        raise ValueError("Class IDs must be contiguous from 0 and names unique.")
    report = audit(a.root, names)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["issues"]))

if __name__ == "__main__":
    main()
