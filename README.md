# Smart Recycling / Waste Classification App

**Starter release 0.1 — 2026-12-26.** This is a working-source scaffold, not a trained or validated waste detector. No dataset, trained weights, GPU results or reported model accuracy are included. The app requires trusted locally trained detection weights. Documentation and code are in English.

## 1. Windows / VS Code setup

Open the extracted `smart-recycling` folder in VS Code, then open a PowerShell terminal. Check installed Python and GPU:

```powershell
python --version
py -0p
nvidia-smi
```

Python 3.11 or 3.12 is recommended. Use an available compatible version, e.g.:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

If only Python 3.12 is installed, use `py -3.12`. Select `.venv\Scripts\python.exe` via VS Code's Python: Select Interpreter. No PowerShell activation is required.

Install the CUDA-enabled PyTorch and torchvision build using the official selector: https://pytorch.org/get-started/locally/ (Windows, Pip, Python, CUDA). Use the output of `nvidia-smi` to check driver compatibility; replace the selector command's `pip` with `.\.venv\Scripts\python.exe -m pip`. Do not blindly install a CPU build or guess a CUDA version.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.check_environment
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip freeze > environment-lock.txt
```

If CUDA is unavailable, stop GPU training and diagnose the driver/package combination first. CPU inference can still be tried. The starter dependency ranges are provisional; the actual environment lock is created on the target machine.

## 2. Dataset gate (before any waste training)

We need an annotated detection dataset, with actual images and bounding boxes. Evaluate TACO and a verified YOLO-format alternative. Record source, version/date, licence, class names, counts, annotation quality and provenance. TACO's COCO format may need conversion; this starter audits already-converted YOLO data and does not yet ship a TACO converter.

Use the conventional layout:

```text
datasets/waste/
  images/train/  images/val/  images/test/
  labels/train/  labels/val/  labels/test/
```

Copy `configs/dataset.example.yaml` to `configs/dataset.yaml`; replace the absolute dataset root and all class names with real class IDs. Preserve the official split if suitable; otherwise make group-aware splits and record them. Every image must have a matching label file (an empty file for an intentional background image). Review duplicates and near duplicates. Then:

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_dataset --root datasets/waste --data configs/dataset.yaml
```

Inspect the report and correct problems before training. Edit `configs/waste_rules.json` to match verified dataset names and approved disposal rules. The example mappings do not imply the model can detect those classes.

## 3. Training and evaluation (after dataset and CUDA gates)

The first use of a pretrained checkpoint may need internet access. Only download weights from a trusted official source. Do not use generic COCO weights as a validated waste detector.

```powershell
.\.venv\Scripts\python.exe -m scripts.train --data configs/dataset.yaml --model yolov8n.pt --epochs 1 --batch 4 --name smoke
.\.venv\Scripts\python.exe -m scripts.train --data configs/dataset.yaml --model yolov8n.pt --epochs 40 --batch 8 --name baseline
.\.venv\Scripts\python.exe -m scripts.train --data configs/dataset.yaml --model yolov8s.pt --epochs 40 --batch 8 --name comparator
```

Adjust batch for available VRAM; record settings. Use new run names for reruns. Confirm actual output directories in the training logs. Validation selects checkpoints and deployment settings; do not use held-out test results for tuning.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --data configs/dataset.yaml --weights results/training/baseline/weights/best.pt --name baseline_test
.\.venv\Scripts\python.exe -m scripts.evaluate --data configs/dataset.yaml --weights results/training/comparator/weights/best.pt --name comparator_test
.\.venv\Scripts\python.exe -m scripts.benchmark --weights results/training/baseline/weights/best.pt --images datasets/waste/images/test --device 0 --output results/baseline_latency.json
```

Repeat benchmark for comparator on identical files and hardware; CPU and GPU results are separate. Held-out scores and robustness results must come from actual experiments. Additional sorting accuracy and robustness evaluation requires human-verified challenge labels.

## 4. Launch web prototype

Copy the selected trusted checkpoint to `models/best.pt`, then:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the localhost URL shown in terminal. Choose CPU or CUDA device 0. Upload a photo, capture a snapshot, or grant camera permission for live detection. WebRTC may need browser/network configuration; snapshot mode is a fallback, not continuous streaming. On localhost no public exposure is required. Do not expose the file-path or inference controls to untrusted remote users. Restart the app if replacing weights at the same path.

## 5. Status and handover

- Initial design and requirements: draft.
- Pure-Python classifier and dataset audit logic: unit-tested in development workspace.
- YOLO training, GPU, webcam, actual inference and full dependency integration: pending target-machine validation.
- Dataset, class taxonomy, sorting policy and trained checkpoints: pending.
- Review framework/dataset/weights licence and university's external assistance rules before reuse or distribution.
- See docs/ for the three initial documents. Do not treat provisional plans as experiment results.
