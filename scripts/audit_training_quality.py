"""Read-only visual audit of YOLO development data (train and val only)."""
import argparse
import json
import math
import random
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image, ImageDraw, ImageOps

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = ["#24ab70", "#a76a2a", "#00b3d2", "#9b60de", "#e4a60a", "#ea5978"]


def labels(path, names):
    boxes = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            c, x, y, w, h = int(parts[0]), *map(float, parts[1:])
            if (len(parts) != 5 or c not in names or not all(map(math.isfinite, (x, y, w, h)))
                or not (0 < w <= 1 and 0 < h <= 1 and x-w/2 >= -1e-5
                        and y-h/2 >= -1e-5 and x+w/2 <= 1+1e-5 and y+h/2 <= 1+1e-5)):
                raise ValueError("invalid box")
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
        boxes.append((c, x, y, w, h))
    return boxes


def scan(root, split, names):
    ir, lr = root / "images" / split, root / "labels" / split
    images = sorted(p for p in ir.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    if not images:
        raise ValueError(f"No images found in {ir}")
    records, errors = [], []
    for image in images:
        relative = image.relative_to(ir)
        try:
            boxes = labels(lr / relative.with_suffix(".txt"), names)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        records.append((image, relative.as_posix(), boxes))
    return records, errors, len(images)


def summarize(records, names, errors, scanned):
    classes = {}
    for c, name in names.items():
        sizes = [w*h for _, _, bs in records for k, x, y, w, h in bs if k == c]
        classes[name] = {
            "images_with_class": sum(any(b[0] == c for b in bs) for _, _, bs in records),
            "boxes": len(sizes),
            "median_box_area_fraction": round(statistics.median(sizes), 5) if sizes else None,
            "boxes_under_1pct_image_area": sum(a < .01 for a in sizes),
        }
    density = [len(bs) for _, _, bs in records]
    return {"scanned_images": scanned, "valid_label_records": len(records), "errors": errors,
            "empty_label_images": density.count(0), "images_with_2plus_classes": sum(len({b[0] for b in bs}) >= 2 for _, _, bs in records),
            "images_over_30_boxes": sum(n > 30 for n in density),
            "median_boxes_per_image": statistics.median(density) if density else None,
            "max_boxes_per_image": max(density, default=0), "classes": classes}


def sheet(records, path, title, names):
    # Original and labelled views use identical geometry, except labels are omitted
    # from the raw image. Counts are labels, not model predictions.
    tile_w, tile_h, cols = 520, 290, 2
    rows = (len(records)+cols-1)//cols
    canvas = Image.new("RGB", (cols*tile_w, 38+rows*tile_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12,12), title + " | Original (left), annotations (right)", fill="black")
    failures = []
    for i, (image, relative, boxes) in enumerate(records):
        x0, y0 = (i%cols)*tile_w, 38+(i//cols)*tile_h
        try:
            with Image.open(image) as loaded:
                raw = loaded.convert("RGB")
            raw.thumbnail((250, 235))
            marked = raw.copy()
            md = ImageDraw.Draw(marked)
            W, H = marked.size
            for c, x, y, w, h in boxes:
                rect = ((x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H)
                color = COLORS[c % len(COLORS)]
                md.rectangle(rect, outline=color, width=2)
                md.text((max(0,rect[0]), max(0,rect[1]-10)), names[c][:4], fill=color, stroke_width=1, stroke_fill="black")
            canvas.paste(raw, (x0+5, y0+15))
            canvas.paste(marked, (x0+265, y0+15))
        except (OSError, ValueError) as exc:
            failures.append(f"{relative}: {exc}")
        draw.text((x0+5, y0+252), f"{i+1}. {relative[:77]}", fill="black")
        counts = Counter(names[b[0]] for b in boxes)
        desc = ", ".join(f"{k[:4]}:{v}" for k,v in sorted(counts.items()))
        draw.text((x0+5, y0+267), f"{len(boxes)} boxes | {desc}", fill="black")
    canvas.save(path, quality=87)
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="datasets/waste_clean")
    p.add_argument("--data", default="configs/dataset_clean.yaml")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="results/dataset_quality_review.zip")
    a = p.parse_args()
    if not 1 <= a.samples <= 24:
        p.error("--samples must be between 1 and 24")
    out = Path(a.output)
    if out.exists():
        p.error(f"Output already exists: {out}; choose a different --output.")
    raw = yaml.safe_load(Path(a.data).read_text(encoding="utf-8-sig"))["names"]
    names = dict(enumerate(raw)) if isinstance(raw, list) else {int(k):v for k,v in raw.items()}
    rng = random.Random(a.seed)
    report = {"scope":"train and val only; no test images or labels read", "seed":a.seed, "splits":{},
              "limitations":"Filename grouping is a heuristic, not proof of duplicate content. Contact sheets are a sample, not a complete semantic audit."}
    grouped = defaultdict(lambda: defaultdict(list))
    with TemporaryDirectory() as work:
        w = Path(work)
        for split in ("train", "val"):
            records, errors, scanned = scan(Path(a.root), split, names)
            report["splits"][split] = summarize(records,names,errors,scanned)
            report["splits"][split]["visual_samples"] = {}
            for _, relative, _ in records:
                stem = Path(relative).stem.lower().split(".rf.",1)[0]
                grouped[stem][split].append(relative)
            for c, name in names.items():
                candidates = [r for r in records if any(b[0]==c for b in r[2])]
                items = rng.sample(candidates,min(a.samples,len(candidates)))
                key = f"{split}_class_{c}"
                report["splits"][split]["visual_samples"][key] = [r[1] for r in items]
                if items:
                    errors.extend(sheet(items,w/f"{key}.jpg",f"{split}: {name}",names))
            dense = sorted(records,key=lambda r:len(r[2]),reverse=True)[:a.samples]
            if dense:
                key=f"{split}_dense"
                report["splits"][split]["visual_samples"][key]=[r[1] for r in dense]
                errors.extend(sheet(dense,w/f"{key}.jpg",f"{split}: highest object density",names))
        report["possible_filename_groups_across_train_val"] = [
            {"source_stem":k, **v} for k,v in sorted(grouped.items()) if len(v)>1]
        (w/"dataset_quality.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(w.iterdir()):
                z.write(path,path.name)
    print(f"Read-only audit exported to {out.resolve()}")
    for s, info in report["splits"].items():
        print(f"{s}: {info['scanned_images']} images, {len(info['errors'])} issues, {info['images_over_30_boxes']} dense images")
    print("Possible source filename groups across train/val:",len(report["possible_filename_groups_across_train_val"]))


if __name__ == "__main__":
    main()
