"""Prepare the E03 density-filtered training experiment without editing source data."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import yaml

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_records(root, split, names):
    images = root / "images" / split
    labels = root / "labels" / split
    records = []
    if not images.is_dir() or not labels.is_dir():
        raise ValueError(f"Missing image or label folder for {split}")
    seen = set()
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in EXT:
            continue
        rel = image.relative_to(images)
        stem = rel.with_suffix("")
        if stem in seen:
            raise ValueError(f"Duplicate image stem: {rel}")
        seen.add(stem)
        label = labels / rel.with_suffix(".txt")
        counts = Counter()
        for i, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError("Expected five detection fields")
                c = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if (c not in names or not all(map(math.isfinite, (x,y,w,h)))
                    or not (0 < w <= 1 and 0 < h <= 1 and x-w/2 >= -1e-5
                            and y-h/2 >= -1e-5 and x+w/2 <= 1+1e-5 and y+h/2 <= 1+1e-5)):
                    raise ValueError("Invalid class or box")
                counts[c] += 1
            except ValueError as e:
                raise ValueError(f"{label}:{i}: {e}") from e
        records.append((image, label, rel, counts))
    if not records:
        raise ValueError(f"No images in {images}")
    return records


def stats(records, names):
    counts = Counter()
    for _, _, _, c in records:
        counts.update(c)
    return {"images": len(records), "boxes": sum(counts.values()),
            "boxes_by_class": {v: counts[k] for k,v in names.items()},
            "empty_label_images": sum(not c for _,_,_,c in records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="datasets/waste_clean")
    p.add_argument("--data", default="configs/dataset_clean.yaml")
    p.add_argument("--output", default="datasets/waste_v2")
    p.add_argument("--max-boxes", type=int, default=30)
    args = p.parse_args()
    if args.max_boxes < 1:
        p.error("--max-boxes must be positive")
    root, dest = Path(args.root).resolve(), Path(args.output).resolve()
    if dest.exists() or dest.is_relative_to(root) or root.is_relative_to(dest):
        p.error("Output must be a new directory separate from source")
    config = yaml.safe_load(Path(args.data).read_text(encoding="utf-8-sig"))
    raw = config["names"]
    names = dict(enumerate(raw)) if isinstance(raw,list) else {int(k):v for k,v in raw.items()}
    if not names or set(names) != set(range(len(names))):
        raise ValueError("Expected contiguous class IDs starting at zero")
    train, val = read_records(root,"train",names), read_records(root,"val",names)
    keep = [r for r in train if sum(r[3].values()) <= args.max_boxes]
    exclude = [r for r in train if sum(r[3].values()) > args.max_boxes]
    if not keep or any(v == 0 for v in stats(keep,names)["boxes_by_class"].values()):
        raise ValueError("Filtering would remove all instances of at least one class")
    report = {"experiment":"E03", "source":str(root), "rule":f"exclude train images with > {args.max_boxes} boxes",
              "original_train":stats(train,names),"retained_train":stats(keep,names),
              "excluded_train":stats(exclude,names),"unchanged_val":stats(val,names),
              "test_policy":"No test data read or copied. Reserve a fresh independent holdout for final assessment.",
              "limitations":"Density-based selection is a heuristic; no relabeling, new images, or semantic verification."}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".waste_v2_",dir=dest.parent) as work:
        stage = Path(work)/"dataset"
        stage.mkdir()
        with (stage/"manifest.csv").open("w",newline="",encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["split","relative_image","decision","box_count","image_sha256","label_sha256"])
            for split, records in [("train",keep),("val",val)]:
                for image,label,rel,c in records:
                    ip=stage/"images"/split/rel
                    lp=stage/"labels"/split/rel.with_suffix(".txt")
                    ip.parent.mkdir(parents=True,exist_ok=True)
                    lp.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(image,ip)
                    shutil.copy2(label,lp)
                    ih,lh=digest(image),digest(label)
                    if digest(ip)!=ih or digest(lp)!=lh:
                        raise IOError(f"Copy verification failed: {rel}")
                    writer.writerow([split,rel.as_posix(),"retained",sum(c.values()),ih,lh])
            for image,label,rel,c in exclude:
                writer.writerow(["train",rel.as_posix(),"excluded_density",sum(c.values()),digest(image),digest(label)])
        (stage/"dataset.yaml").write_text(yaml.safe_dump({"path":dest.as_posix(),
                "train":"images/train","val":"images/val","nc":len(names),"names":names},sort_keys=False),encoding="utf-8")
        (stage/"preparation_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    print(json.dumps(report,indent=2))
    print(f"Dataset YAML: {dest / 'dataset.yaml'}")
    print(f"Preparation report: {dest / 'preparation_report.json'}")


if __name__ == "__main__":
    main()
