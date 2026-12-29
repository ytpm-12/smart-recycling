# Smart Recycling

A local waste detection prototype with **FastAPI** for side-by-side comparisons and **Streamlit** for single-model analysis. YOLOv8 locates objects. A separate [rule table](configs/waste_rules.json) suggests a sorting stream or asks for review.

## Start on the existing Windows machine

From the `smart-recycling` folder, use the virtual environment in its parent directory.

```powershell
..\.venv\Scripts\python.exe web_app.py
```

Open [Compare models](http://127.0.0.1:8502/#compare). Choose a JPEG, PNG or WebP photo, set CPU or NVIDIA GPU and click **Compare 3 models**. The original photo is shared with **Waste detection**. A camera snapshot can also be compared after capture. Live analysis uses one detector at a time.

- Each result includes an annotated preview, material scores, sorting suggestions, review count and a processing time. Click a preview to enlarge it or download its PNG.
- **Download comparison CSV** includes experiment and file hashes, thresholds, device, coordinates and per-object decisions. A run with zero detections still gets a row. Comparisons do not add three scans to the session history.
- **Experiment results** switches between validation and historical test metrics. Speed columns use a separate decoded-image benchmark. A dash means no verified value for those weights.
- Return to **Waste detection** to use manual review, camera controls and session exports. Camera access is optional. Stopping live analysis releases the camera.

For the alternative UI, run `..\.venv\Scripts\python.exe -m streamlit run app.py` and open [Streamlit](http://127.0.0.1:8501). Stop a terminal-launched server with Ctrl+C. Use one GPU application at a time on 4 GiB hardware.

## Fresh checkout

This repository contains source code. It excludes trained checkpoints, original media, local configuration paths, experiment outputs, backups and the virtual environment.

1. Use Python 3.11 or newer. The tested Windows environment used CPython 3.11.9. From this directory run `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
2. Install PyTorch and torchvision appropriate for the hardware using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). CPU inference is supported. The local Windows CUDA installation used torch 2.11.0+cu126 and torchvision 0.26.0+cu126.
3. From the activated environment run the checks below. To constrain packages on a matching Windows CUDA 12.6 machine, append `-c constraints-win-cu126.txt` to the first command. This recorded environment does not apply to other PyTorch builds.

```powershell
python -m pip install -r requirements.txt -r requirements-web.txt
python -m pip check
python -m scripts.check_environment
python -m unittest discover -s tests -v
python web_app.py
```

Without weights the interface explains which files are missing. Install only trusted local PyTorch checkpoints. The model format is loaded before its labels can be verified. Generic pretrained COCO weights do not match this application.

| ID | Detector | Local checkpoint |
|---|---|---|
| E01 | YOLOv8n Baseline | `results/training/baseline/weights/best.pt` |
| E02 | YOLOv8s Comparator | `results/training/comparator/weights/best.pt` |
| E03 | YOLOv8n Enhanced | `results/training/enhanced_v8n/weights/best.pt` |

The optional `models/best.pt` is available for single analysis only. The comparison requires two or more valid experiments and includes all available E01–E03 models. Refresh after changing local files. Both interfaces require detection weights with these IDs in order.

| ID | Material | Provisional suggestion |
|---|---|---|
| 0 | BIODEGRADABLE | Organic |
| 1 | CARDBOARD | Recyclable |
| 2 | GLASS | Recyclable |
| 3 | METAL | Recyclable |
| 4 | PAPER | Recyclable |
| 5 | PLASTIC | Recyclable |

## Comparison protocol and limitations

`POST /api/compare?device=cpu&threshold=0.5` accepts the raw image as `application/octet-stream` (maximum 20 MiB, 25 megapixels). `device=0` selects CUDA. The API decodes once and takes one snapshot of the rules. A shared lock serializes decoding and inference. A single detector slot releases the previous model before the next load. Each model uses the same 640-pixel inference size, one warm-up on the image and one measured pass through the same detector, sorting and annotation pipeline. Timing excludes model loading, encoding and browser transport. Single-photo timings vary and are unsuitable for hardware benchmarks.

The detector cutoff is the smaller of 0.25 and the decision threshold. Returned predictions below the decision threshold or without a rule require manual review. Objects below the detector cutoff may be missed. Confidence scores are uncalibrated. Unfamiliar objects may still produce high scores. There are no dedicated hazardous, electronic or residual classes. Local sorting guidance and human judgment remain necessary.

`GET /api/models` lists usable checkpoints. `GET /api/experiments` reports availability, sizes, validation, test and timing data. The [evidence file](configs/experiment_hashes.json) pins the audited weights and result bytes. Changed files invalidate their historical values. Validation uses the best mAP50–95 epoch in `results/training/<run>/results.csv`. Test figures come from `results/evaluation/<run>_test/metrics.json`, speed from `results/<run>_latency.json`. E03 currently has validation records only. Historical train, validation and test photos overlap. See [the dataset review](docs/DATASET_REVIEW.md) before interpreting these results.

## Tests and data preparation

- Run `python -m unittest discover -s tests -v` with both dependency sets installed. The tests use temporary data and mocked checkpoints.
- With Node 20+ run `node --test tests/test_web_ui.cjs` to test the client with simulated controls and media streams. For the three-model integration check, also start FastAPI and set `$env:SMART_RECYCLING_TEST_IMAGE` to the absolute path of a local validation JPEG. It sends the photograph only to the loopback server.
- Follow [the data review and preparation guide](docs/DATASET_REVIEW.md) for the development split, acquisition register and new holdout protocol. No training starts when the server launches.
- The comparison feature is implemented in `web_app.py`, `src/models.py`, `web/compare.js` and `web/compare.css`. The early design and requirement drafts in `docs/` record the original proposal.
