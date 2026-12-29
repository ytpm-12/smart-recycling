"""Build a new, audited development split. Never alter the source or historical test."""
import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from scripts.audit_training_quality import labels, EXT
from scripts.clean_dataset import source_group
from src.models import CLASS_NAMES, digest

# Reviewed on the original 640 x 640 files. Never apply edits by filename alone.
REPAIRS = {
    "6784603783f60fdd70841c459d4967e0d68e838ae3059b2ba3f78fddb75c4036":
        (0, (5, 62, 583, 570), "whole cabbage"),
    "991df9664a82681d44b68fd8180185e1b6c28db54c70e85dd5208b162c27effe":
        (1, (57, 0, 599, 615), "open carton"),
}
BACKGROUND = "15cd46e8da7560b55b4b1b00f8cdf4929f482713946bef8528a6cd08ee62bd55"
# Full source digests for related views. Higher-priority partitions are preserved.
MATCHES = {
    frozenset(pair) for pair in [
        ("eb4a30b0ad9e84e57b7e8ba082725801c36cbac508cb3c76d07e7c46207977c1",
         "9b32327c51c33ff3c985a3f620802d7bc6d5e7235b502eee55874306ec8c7cdb"),
        ("da347ee06fc4b3ced96018ed84c084157353d4725396b1a2ab7d9e958685e302",
         "56139edeeac4e0be99b2c87085fbd5bd3392dcb858be926714f7cd6069218a27"),
        ("34706dd52a8fcfe8a664a1f2154cee75e80849d3bb136d9e1d092ae25b1f611e",
         "023637b4590769cb2fe3ec3eb2d72a5eb4d37b4d03bc7770e4af3f62148df606"),
    ]
}
# Distinct bottles confirmed during the audit. Match the exact image bytes.
DISTINCT = {frozenset(pair) for pair in [
    ("b6a0ebfe1a28dbcc388c2e9d4c67bd79b6bdad7d6e9d3d69b66183235fbbce38",
     "ad9d78f50814d2ce56f245f49b9a3ad658d6226cee68c277693a5f631833b267"),
    ("22af9f30507443e5f9735534e1b94ea826cef77a9c52dcb53c53e0ddefae0b44",
     "3a1fac9acc184691c5deb6d3f1f9427708b19a09f9410205db7917680e1f939d"),
    ("22af9f30507443e5f9735534e1b94ea826cef77a9c52dcb53c53e0ddefae0b44",
     "beb045ba00cd03815ccd927c8d0b64a6bd9eed66c899fe99dcfca826ec9b5006"),
    ("dad31a0c185833fb9fe44058f3b37730493d705babbb0255da373d7187a47404",
     "3a1fac9acc184691c5deb6d3f1f9427708b19a09f9410205db7917680e1f939d"),
]}


def fingerprint(frame):
    thumb = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    freq = cv2.dct(gray.astype("float32"))[:8, :8].ravel()[1:]
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    def bits(values):
        return int.from_bytes(np.packbits(values).tobytes(), "big")
    return bits(freq > np.median(freq)), bits(small[:, 1:] > small[:, :-1])


def review_annotation(sha, raw, shape, split):
    if raw.strip():
        return raw, "source"
    if split == "train" and sha in REPAIRS and shape[:2] == (640, 640):
        cid, (left, top, right, bottom), note = REPAIRS[sha]
        row = (f"{cid} {(left+right)/1280} {(top+bottom)/1280} "
               f"{(right-left)/640} {(bottom-top)/640}\n")
        return row.encode(), "manual_box: " + note
    if sha == BACKGROUND and split == "train":
        return raw, "reviewed background"
    return raw, "unreviewed empty label"


def build(source, output, names):
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Choose a new destination outside the source tree.")
    if names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("The six source IDs and their order must match the detector.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".review-") as work:
        stage = Path(work) / "v3"
        stage.mkdir()
        report = prepare(source, stage, names)
        config = dict(path=output.as_posix(), train="images/train", val="images/val",
                      nc=len(names), names=names)
        (stage / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
        report["manifest_sha256"] = digest(stage / "manifest.csv")
        report["builder_sha256"] = digest(Path(__file__))
        (stage / "review.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return report


def prepare(source, stage, names):
    seen = {}
    groups = {}
    previous, pairs, manifest = [], [], []
    counts, totals, classes = Counter(), Counter(), {}
    for split in ("test", "val", "train"):
        images, lab = source / "images" / split, source / "labels" / split
        files = sorted(x for x in images.rglob("*") if x.is_file() and x.suffix.lower() in EXT)
        stems = {p.relative_to(images).with_suffix("") for p in files}
        if not files or len(stems) != len(files) or stems != {
                p.relative_to(lab).with_suffix("") for p in lab.rglob("*.txt")}:
            raise ValueError(f"Missing or ambiguous image/label pairs in {split}")
        current, by_class = [], Counter()
        for image in files:
            rel = image.relative_to(images)
            label = lab / rel.with_suffix(".txt")
            data, raw = image.read_bytes(), label.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable image: {image}")
            ph, dh = fingerprint(frame)
            key = f"{split}/{rel.as_posix()}"
            group = source_group(image.stem) or image.stem.casefold()
            pixel_id = hashlib.sha256(frame).hexdigest()
            new, edit = review_annotation(sha, raw, frame.shape, split)
            reasons = []
            if pixel_id in seen:
                reasons.append("same pixels as " + seen[pixel_id])
            if group in groups and groups[group] != split:
                reasons.append("same filename group as " + groups[group])
            if edit == "unreviewed empty label":
                reasons.append(edit)
            for other, ref, p, d in previous:
                distance = (ph ^ p).bit_count()
                if distance > 6 or (dh ^ d).bit_count() > 8:
                    continue
                pair = frozenset((ref, sha))
                verdict = ("distinct" if pair in DISTINCT else
                           "same scene" if pair in MATCHES else "review required")
                pairs.append(dict(first=other, second=key, phash=distance,
                                  dhash=(dh ^ d).bit_count(), verdict=verdict))
                if verdict != "distinct":
                    reasons.append(verdict + " with " + other)
            current.append((key, sha, ph, dh))
            # Screen against the entire historical test set, even ambiguous records.
            if split == "test" or not reasons:
                seen[pixel_id] = key
                groups[group] = split
            action = "historical_only" if split == "test" else "quarantine" if reasons else "retained"
            counts[split + "_" + action] += 1
            out_hash = ""
            if action == "retained":
                dest = stage / "images" / split / rel
                txt = stage / "labels" / split / rel.with_suffix(".txt")
                dest.parent.mkdir(exist_ok=True, parents=True)
                txt.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(data)
                txt.write_bytes(new)
                out_hash = digest(txt)
                if digest(dest) != sha or out_hash != hashlib.sha256(new).hexdigest():
                    raise IOError(f"Failed to verify copy: {key}")
                boxes = labels(txt, names)
                if len(boxes) != len(set(boxes)):
                    raise ValueError(f"Duplicate label rows in {key}")
                by_class.update(names[c] for c, *_ in boxes)
                totals[split] += len(boxes)
            manifest.append([split, rel.as_posix(), sha, hashlib.sha256(raw).hexdigest(),
                             out_hash, group, action, edit, " | ".join(reasons)])
        previous.extend(current)
        if split != "test":
            if not by_class:
                raise ValueError(f"No usable boxes for {split}")
            classes[split] = by_class
        print(split, len(files), "reviewed", flush=True)
    with (stage / "manifest.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "relative_image", "image_sha256", "source_label_sha256",
                         "output_label_sha256", "filename_group", "action", "annotation", "reason"])
        writer.writerows(manifest)
    return dict(source="Trash Detection Dataset v1 / waste_clean", images=counts, boxes=totals,
                by_class=classes, pairs=pairs, test_policy="Historical test used for overlap screening only.",
                limits="Filename groups and perceptual similarity are proxies. No independent holdout yet.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/waste_clean"))
    p.add_argument("--data", type=Path, default=Path("configs/dataset_clean.yaml"))
    p.add_argument("--output", type=Path, default=Path("datasets/waste_v3"))
    args = p.parse_args()
    config = yaml.safe_load(args.data.read_text(encoding="utf-8-sig"))
    if Path(config["path"]).resolve() != args.root.resolve():
        p.error("The data file points to a different source.")
    report = build(args.root, args.output, config["names"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
