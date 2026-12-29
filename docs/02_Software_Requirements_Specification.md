# Smart Recycling — Software Requirements Specification (SRS)
**Version 0.1 | 2026-12-26 | Draft for review**

## 1. Purpose and users
A local browser application assists a user in identifying visible waste and interpreting suggested sorting categories. A developer can train, evaluate and replace the underlying detector without rewriting sorting logic. Industrial hardware is outside the current release.

## 2. Functional requirements
Priority M = mandatory for the proposed prototype; S = desirable. Acceptance evidence below is planned, not yet obtained.

| ID | Priority | Requirement | Acceptance test |
|---|---|---|---|
| FR-01 | M | Accept JPEG/PNG image upload | Valid file renders predictions; invalid file produces a readable error |
| FR-02 | M | Process browser camera frames after consent | Webcam stream produces actual inference overlays; stopping stream ends capture |
| FR-03 | M | Detect multiple visible target objects | Multi-object test image returns separate labels and boxes |
| FR-04 | M | Output class, bounding box and confidence for each detection | Inspect structured result and overlay |
| FR-05 | M | Map detected labels to disposal categories via external configuration | Change a test mapping without changing detector |
| FR-06 | M | Mark low-confidence or unmapped detections Uncertain | Unit tests for threshold boundary and unmapped label |
| FR-07 | M | Distinguish no detection from confident sorting recommendation | Empty detection displays explanatory status |
| FR-08 | M | Select trained model weights and inference device | Missing/invalid weights show error; CPU fallback configurable |
| FR-09 | M | Train and compare baseline and comparator with recorded configuration | Saved training logs, weights and held-out evaluation files |
| FR-10 | M | Record test metrics and benchmark latency | Export machine-readable metrics and benchmark report |
| FR-11 | S | Show inference timing and category summary | Compare displayed timing and counts with result data |

## 3. Non-functional requirements
| ID | Requirement | Verification |
|---|---|---|
| NFR-01 | Accuracy: measure P, R, mAP50, mAP50–95 and class-wise metrics; targets TBD | Locked test split |
| NFR-02 | Efficiency: report latency (median/p95), throughput, model size, device and input resolution | Benchmark on same machine/settings, exclude warm-up |
| NFR-03 | Robustness: investigate lighting, occlusion, deformation and motion blur | Annotated challenge subset; disclose sample sizes |
| NFR-04 | Reproducibility: version code, dataset manifest, split seed, settings and dependencies | Clean setup and repeat command |
| NFR-05 | Usability: English labels, visible errors and no unsupported claims | Manual walkthrough |
| NFR-06 | Privacy: local processing; no automatic image persistence by application | Code review and camera permission test |
| NFR-07 | Maintainability: model, sorting rules and interface remain separate | Unit tests and module review |
| NFR-08 | Safety: uncertain outputs are not automatic disposal commands | Check rejection logic; future physical actuators excluded |

No numerical pass target is claimed until supervisor and hardware constraints are clarified. Real-time means continuous frame processing; actual achievable frame rate is measured.

## 4. Data and business rules
The detector predicts dataset-specific visual labels. A sorting rule maps exact normalized labels to Recyclable, Organic, Hazardous, Residual or Uncertain. Rules are provisional, not a statement of local law. Ambiguous, contaminated or unrecognized objects require manual verification. A confidence score is a model score, not a calibrated probability; unknown objects may still produce confident false positives.

Input: RGB image or decoded frame. Output per object: class ID, label, confidence score, pixel bounding box [x1,y1,x2,y2], recommended category and decision reason. Missing detections do not establish absence of waste.

## 5. Traceability / validation
FR-01/02/03/04/07/08/11: manual end-to-end checks with trained weights.
FR-05/06: automated classifier unit tests.
FR-09/10 and NFR-01/02/03/04: experiment reports and environment record.
NFR-05/06/07/08: walkthrough, code review and tests.

## 6. Pending supervisor approvals
Dataset and class minimums, sorting standard, whether YOLOv8 is mandatory, required novelty and experimental thresholds, hardware expectations, academic deliverables and collaboration policy.
