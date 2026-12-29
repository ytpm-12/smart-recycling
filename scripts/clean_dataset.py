"""Create a separate, audited YOLO detection dataset from mixed box/polygon labels.

Run from the project root. Source files are never modified.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

SPLITS = ("test", "val", "train")  # protect held-out data first
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPS = 1e-5


def parse_annotation(line, names):
    fields = line.split()
    cls = int(fields[0])
    if cls not in names:
        raise ValueError("Unknown class ID")
    coords = list(map(float, fields[1:]))
    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Non-finite coordinate")
    if len(fields) == 5:
        x, y, w, h = coords
        converted = False
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        if any(v < -EPS or v > 1 + EPS for v in coords):
            raise ValueError("Polygon coordinates outside normalized image")
        # Clamp only tiny floating-point boundary errors.
        coords = [min(1.0, max(0.0, v)) for v in coords]
        points = list(zip(coords[::2], coords[1::2]))
        if len(set(points)) < 3:
            raise ValueError("Polygon has fewer than three distinct vertices")
        xs, ys = zip(*points)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        x, y = (left + right) / 2, (top + bottom) / 2
        w, h = right - left, bottom - top
        converted = True
    else:
        raise ValueError("Unrecognized detection or polygon annotation")
    if not (0 < w <= 1 and 0 < h <= 1 and
            x-w/2 >= -EPS and y-h/2 >= -EPS and
            x+w/2 <= 1+EPS and y+h/2 <= 1+EPS):
        raise ValueError("Invalid bounding box")
    result = f"{cls} " + " ".join(f"{v:.12g}" for v in (x,y,w,h))
    return cls, result, converted


def source_group(stem):
    """Roboflow source filename prefix; conservative proxy, not perceptual matching."""
    match = re.match(r"^(.+)\.rf\.[0-9a-f]+(?:\s*\(\d+\))?$", stem, re.I)
    return match.group(1).casefold() if match else None


def clean(source, target, names):
    from PIL import Image
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Source and target must be separate directories.")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing target: {target}")
    for split in SPLITS:
        for kind in ("images", "labels"):
            if not (source / kind / split).is_dir():
                raise FileNotFoundError(source / kind / split)

    report = {"source": str(source), "target": str(target),
              "policy": "Keep valid pairs; convert normalized polygon extrema to boxes; exclude whole images with missing/invalid labels; never infer labels from names. Preserve test then validation then training when source-name groups overlap. Drop exact image duplicates conservatively.",
              "splits": {}, "excluded_images": [], "orphan_labels": [],
              "limitations": "Filename groups are a conservative proxy for related images; near-duplicates with different names may remain. Visual checks and rule validation are still necessary."}
    seen_hashes, seen_groups = {}, {}
    for split in SPLITS:
        image_root, label_root = source/"images"/split, source/"labels"/split
        image_out, label_out = target/"images"/split, target/"labels"/split
        image_out.mkdir(parents=True)
        label_out.mkdir(parents=True)
        images = sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        stems = {p.relative_to(image_root).with_suffix("") for p in images}
        ambiguous = Counter(p.relative_to(image_root).with_suffix("") for p in images)
        orphans = [str(p.relative_to(source)) for p in sorted(label_root.rglob("*.txt"))
                   if p.relative_to(label_root).with_suffix("") not in stems]
        report["orphan_labels"].extend(orphans)
        counts, reasons = Counter(), Counter()
        stats = {"source_images": len(images), "kept_images": 0, "existing_boxes_kept": 0,
                 "converted_polygons_kept": 0, "empty_labels_kept": 0, "orphan_labels": len(orphans)}
        def exclude(image, reason, detail=""):
            reasons[reason] += 1
            report["excluded_images"].append({"split": split, "image": str(image.relative_to(source)),
                                              "reason": reason, "detail": detail})
        for image in images:
            rel = image.relative_to(image_root)
            label_rel = rel.with_suffix(".txt")
            label = label_root / label_rel
            if ambiguous[rel.with_suffix("")] > 1:
                exclude(image, "ambiguous_image_stem")
                continue
            if not label.is_file():
                exclude(image, "missing_exact_label")
                continue
            try:
                rows = []
                for n, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                    if line.strip():
                        try:
                            rows.append(parse_annotation(line, names))
                        except (ValueError, IndexError) as exc:
                            raise ValueError(f"Line {n}: {exc}") from exc
            except (ValueError, UnicodeError, OSError) as exc:
                exclude(image, "invalid_annotation", str(exc))
                continue
            try:
                with Image.open(image) as im:
                    im.verify()
                with Image.open(image) as im:
                    im.load()
                    if min(im.size) < 10:
                        raise ValueError("Image too small")
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
            except Exception as exc:
                exclude(image, "unreadable_image", str(exc))
                continue
            if digest in seen_hashes:
                exclude(image, "exact_duplicate", seen_hashes[digest])
                continue
            group = source_group(image.stem)
            if group and group in seen_groups and seen_groups[group][0] != split:
                exclude(image, "cross_split_source_name", seen_groups[group][1])
                continue
            dest_img, dest_label = image_out/rel, label_out/label_rel
            dest_img.parent.mkdir(parents=True, exist_ok=True)
            dest_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dest_img)
            dest_label.write_text("".join(row[1] + "\n" for row in rows), encoding="utf-8")
            seen_hashes[digest] = str(image.relative_to(source))
            if group:
                seen_groups[group] = (split, str(image.relative_to(source)))
            stats["kept_images"] += 1
            stats["empty_labels_kept"] += int(not rows)
            for cls, _, converted in rows:
                stats["converted_polygons_kept" if converted else "existing_boxes_kept"] += 1
                counts[cls] += 1
        stats["excluded_images"] = len(images) - stats["kept_images"]
        stats["exclusions_by_reason"] = dict(reasons)
        stats["objects_by_class"] = {name: counts[i] for i, name in names.items()}
        report["splits"][split] = stats
    return report


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="datasets/waste")
    parser.add_argument("--target", default="datasets/waste_clean")
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--output-data", default="configs/dataset_clean.yaml")
    parser.add_argument("--report", default="results/dataset_cleaning.json")
    args = parser.parse_args()
    out_config, out_report = Path(args.output_data), Path(args.report)
    for path in (out_config, out_report):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    config = yaml.safe_load(Path(args.data).read_text(encoding="utf-8-sig"))
    raw = config["names"]
    names = dict(enumerate(raw)) if isinstance(raw, list) else {int(k):v for k,v in raw.items()}
    if not names or set(names) != set(range(len(names))) or len(set(names.values())) != len(names):
        raise ValueError("Class IDs must be consecutive and labels unique.")
    report = clean(args.source, args.target, names)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2))
    print(f"Full report: {out_report}")
    if any(not stats["kept_images"] for stats in report["splits"].values()):
        raise RuntimeError("Empty split after cleaning; review report. No YAML generated.")
    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump({"path": Path(args.target).resolve().as_posix(),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(names), "names": names}, sort_keys=False), encoding="utf-8")
    print(f"Dataset configuration: {out_config}")
    print("Run audit_dataset against the cleaned copy before training.")


if __name__ == "__main__":
    main()
