# Dataset review and preparation guide

## What changed in waste_v3

The local development copy starts from `datasets/waste_clean`, the same source as E01 and E02. It preserves the original validation partition and dense training scenes. E03's density filter remains a separate experiment. None of the three existing checkpoints was trained on this new copy.

| Partition | Source images | Retained in v3 | Annotations in v3 |
|---|---:|---:|---:|
| Training | 3,536 | 3,533 | 23,504 |
| Validation | 1,008 | 1,008 | 7,284 |
| Historical test | 505 | 0 | — |

The audit compared decoded pixels, source-name groups and perceptual signatures. It screened a 63-bit DCT hash at distance ≤ 6 together with a 64-bit difference hash at distance ≤ 8. All seven flagged cross-partition pairs were reviewed. The following three repeated scenes were excluded from training. The four other pairs were distinct bottles.

| Training prefix | Matched prefix | Decision |
|---|---|---|
| cardboard287 | cardboard627 in validation | Exclude training copy of open carton |
| metal73 | metal812 in validation | Exclude training copy of stacked tins. Review fragment annotations separately. |
| metal834 | metal100 in historical test | Exclude training copy. The test photo also has a box spanning the entire tin and lid. |

Two empty training labels received provisional full-object boxes from visual inspection. Coordinates below are pixel corners in the 640 × 640 source. Verify them with a second reviewer before training. `paper721` was retained as an intentional room-scene background. No class was inferred from a filename. Edits require the reviewed file digest, split, dimensions and an empty label.

| Prefix | Target ID | Top left | Bottom right |
|---|---:|---|---|
| biodegradable579 | 0 | 5, 62 | 583, 570 |
| cardboard102 | 1 | 57, 0 | 599, 615 |

Removing the three repeated images removed ten labels. Two new labels brought the training count from 23,512 to 23,504. There are 13,025 biodegradable boxes, 1,992 cardboard, 1,538 glass, 2,588 metal, 1,617 paper and 2,744 plastic. The class imbalance remains. No independent test set is included.

## Reproduce the review

Use the project environment from the [README](../README.md) and run from the repository root. The input is private. It needs matching `images/{train,val,test}` and `labels/{train,val,test}` folders and a local `configs/dataset_clean.yaml` with the six ordered IDs and the absolute root of `waste_clean`.

```powershell
python -m scripts.prepare_dataset_v3 --output datasets/waste_v3_check
```

The script requires a new, separate output directory. It verifies copied bytes and box geometry, stages the output and then renames the completed directory. It checks the historical test partition for related images without copying it or evaluating models. The following local files document the result.

- `dataset.yaml` points to the new training and validation images. It intentionally omits a test key.
- `manifest.csv` records each of the 5,049 input images, source and output label hashes, split, filename group, decision and reason. A quarantined record stays in the source only.
- `review.json` provides counts, seven pair decisions and SHA-256 hashes of the manifest and builder. The audited Windows manifest hash is `0539a30b4b93ea3a48f5a9e2a915441f9ac014f5b5259184dbb6052766a0689c`.

Run only on the stated source. The review logic cannot guarantee that all edited photos, sequences, original objects or photographers have been identified. Handle new source collections through a separate ingestion review.

## Candidate acquisition register

The [machine-readable register](../configs/dataset_sources.csv) describes the current source and candidate collections. No additional images were downloaded or combined during this review.

1. **Current source.** Pavel Kan's [Trash Detection Dataset v1](https://data.mendeley.com/datasets/z732f9pwxt/1) lists CC BY 4.0 and seven classes including ALL. The local files use six IDs and mixed raw box and polygon labels. Preserve source attribution and confirm the exact archive and image lineage before distributing any media.
2. **Contextual litter.** [TACO](https://github.com/pedropro/TACO) provides hierarchical COCO annotations for outdoor scenes. Use reviewed annotations only. Freeze the revision and verify each image's license and attribution before import. The toolkit license alone cannot establish image rights.
3. **Household object variation.** [HOWA v1](https://www.iuii.ua.es/datasets/howa/index.html) documents 6,943 single-object scenes and per-image JSON with boxes and segmentation. Its terms limit use to non-profit research or education with citation. Consider lighting and occlusion trials. Review carton semantics and keep related views together.
4. **Additional material categories.** [ProjectVerba on Roboflow](https://universe.roboflow.com/projectverba/yolo-waste-detection) lists CC BY 4.0 and 42 object-detection classes. Confirm the exact version export, upstream sources and annotations. Exclude ambiguous composites from the six-class mapping.

## Annotation and holdout protocol

- Record the original URL, author, version, usage terms, source file hashes, object or scene group, unmodified labels and conversion version. Keep raw inputs immutable. A draft [mapping](../configs/class_mapping.csv) identifies candidate translations. All labels without a reviewed mapping remain out of training. Review entire images for other unlabelled in-scope objects.
- Draw one tight box per distinct visible object. Avoid simultaneous part and whole-object labels. Apply an explicit policy for separate lids, partially occluded objects, groups of produce and unresolvable material. Require two reviews for corrections and ambiguous labels.
- Collect independent household scenes with consent. Cover all six materials, dirty or crushed objects, multiple items, different lighting, empty backgrounds and out-of-scope items. Record subject, location group and capture sequence without personal identifiers. Keep every view of the same object or capture session in one split.
- Group by source, capture session and visual duplicates before splitting. Keep untouched holdout groups separate from all existing data. Check nearest matches visually, freeze hashes and document the split policy. Only use validation for model or threshold selection.
- Report results per material and object size, false alarms on negative scenes, abstention and agreement with independently checked sorting rules. The previous test scores remain historical. A final evaluation requires new independent data.
