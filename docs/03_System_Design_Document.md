# Smart Recycling — System Design Document (SDD)
**Version 0.1 | 2026-12-26 | Draft**

## 1. Architecture
```mermaid
flowchart LR
  A[Upload or browser camera] --> B[Frame decoding / validation]
  B --> C[YOLO object detector]
  C --> D[Structured detections]
  D --> E[Rule-based sorting engine]
  F[JSON rule configuration] --> E
  E --> G[Annotated frame and decisions]
  G --> H[Streamlit web interface]
  E -. future adapter .-> I[Smart bin / industrial controller]
```
The detector and sorting engine are ordinary Python modules with explicit data contracts. The interface is not required to import training code. Future hardware integration would require an adapter, safety controls, timing calibration and independent industrial verification.

## 2. Module responsibility
| Component | File | Responsibility |
|---|---|---|
| UI | app.py | Upload, camera stream, settings, status |
| Detection | src/detector.py | Load selected trained weights; inference; convert output |
| Classification | src/classifier.py | Resolve rule; reject low-confidence/unmapped labels |
| Presentation | src/pipeline.py | Compose results; draw bounding boxes |
| Configuration | configs/waste_rules.json | Provisional exact label mapping |
| Audit | scripts/audit_dataset.py | Check conventional YOLO layout, label geometry, per-class support and split duplicates |
| Training | scripts/train.py | Fine-tune chosen checkpoint on audited data |
| Evaluation | scripts/evaluate.py | Validate held-out split and record metrics |
| Benchmark | scripts/benchmark.py | Measure end-to-end frame processing latency and throughput |
| Tests | tests/ | Dependency-light rule and audit checks |

## 3. Data contract
Each object has label (string), class_id (integer), confidence (float 0–1), bbox (four pixel coordinates). Classification emits category and reason. Rule lookup uses case-folding and whitespace normalization. Threshold is configurable; initial 0.50 is an engineering placeholder selected on validation before test. Inference threshold is lower than the decision threshold so that visible uncertain detections can be marked. Unmapped classes always return Uncertain.

## 4. Dataset plan
Prefer one licensed, annotated detection dataset with realistic multi-object images and enough examples for a compact taxonomy. TACO is the primary candidate: its original COCO annotations contain boxes and masks but many fine-grained categories are sparse. An already-converted YOLO dataset may save time only if provenance, licence and label integrity are verified. A classification-only dataset is not an adequate substitute for box annotations.

Audit category counts, label validity, source provenance, image duplicates and coverage. Prefer a source-defined reliable split; otherwise use deterministic group-aware train/val/test splitting (approximately 70/20/10), keeping related images and near duplicates together. Freeze test set before tuning. Do not silently merge visually or materially ambiguous classes. Unsupported categories remain Uncertain; final classes depend on actual data. TACO conversion, if necessary, follows source category IDs and bbox geometry; do not substitute image-level labels.

Candidate sources: https://github.com/pedropro/TACO and https://universe.roboflow.com/ . Dataset acquisition and licence audit are pending.

## 5. Experimental protocol (preliminary)
1. Same dataset, split, resolution (initial 640), pretrained initialization, epochs (initial 40), seed (42), augmentation and comparable batch settings for YOLOv8n and YOLOv8s.
2. Run one epoch first to verify CUDA, memory, paths and labels. Use smaller batch on out-of-memory; record differences. Select weights using validation performance, not test.
3. Evaluate both selected checkpoints on the same held-out test split. Report precision, recall, mAP50, mAP50–95, per-class support and confusion matrix; compute F1 from P/R with aggregation clearly labelled.
4. Benchmark both on the same hardware, resolution and frames after warm-up; report median/p95 end-to-end processing latency, observed throughput and weight size. Separate model throughput from browser/transport frame rate.
5. Use a separately annotated real-world challenge set, tagged by lighting, occlusion, deformation and motion blur. Do not tune on this set; report sample counts and failure examples. Measure sorting recommendation accuracy against human-verified local rules, including abstention rate and coverage.
6. Choose the deployed model using validation accuracy, speed and robustness priorities; publish held-out outcomes honestly.

## 6. Implementation and risks
Python 3.11 or 3.12 recommended, PyTorch CUDA build appropriate to driver, Ultralytics, OpenCV, Streamlit and WebRTC. Use a clean virtual environment and record installed versions after validation. CPU fallback is supported for inference, not assumed adequate for training. Data scarcity, GPU memory, licences, browser camera permissions, domain shift and unknown-object errors are primary risks. Review framework and weights licences before any redistribution or industrial deployment.

## 7. References for implementation
- Ultralytics detection format: https://docs.ultralytics.com/datasets/detect/
- Ultralytics modes: https://docs.ultralytics.com/modes/
- PyTorch installation: https://pytorch.org/get-started/locally/
- TACO source repository: https://github.com/pedropro/TACO
