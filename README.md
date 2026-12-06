# Sat2City3D

Building heights from a single RGB satellite image, turned into a 3D city you can explore in the browser.

![Jacksonville test tile: predicted heights extruded over the satellite image](docs/media/demo_jacksonville.jpg)

*A Jacksonville tile the model never saw in training. Footprints come from the reference data; heights are the model's.*

Height maps normally come from stereo imagery or LiDAR. This project fine-tunes Depth Anything V2 (Small) to predict height above ground for every pixel of one image, then extrudes building footprints into LoD1 blocks and shows them in CesiumJS with a sun-position slider and a flood-level slider.

**Status (6 Dec 2026):** v0.5. Training, evaluation, inference, API and viewer all work. The research phase (split-leakage study, cross-city tests, failure analysis) is in progress; v1.0 with an ONNX build and a public demo is planned for 18 Dec.

## Results

All test sets are geographically separate from training. Per-building error is the error of each building's median height.

**DFC2023 Track 2** (11 cities, 0.5 m). Test tiles are held-out spatial blocks with no pixel overlap with training (170 tiles, 10,406 buildings).

| Model | Per-building MAE (m) | Building-pixel RMSE (m) | Floors within ±1 |
|---|---|---|---|
| U-Net, ResNet-34 (24.5 M params) | 3.47 | 7.09 | 77% |
| Depth Anything V2-S, 5 epochs | 3.13 | 6.44 | 80% |
| **Depth Anything V2-S, final recipe** (mean of 2 seeds) | **2.47 ± 0.02** | **5.59** | **86%** |

**New Delhi held out completely** (131 tiles, never seen in training):

| | Per-building MAE (m) | Floors within ±1 |
|---|---|---|
| Final recipe | 5.76 | 50% |
| Same model, one scale factor fitted on 5 New Delhi tiles | 4.24 | 66% |

The model reads New Delhi's 8–12 storey apartment blocks at about half their height. Most of that gap is one scale error (×1.47), which five tiles with known heights are enough to estimate.

**DFC2019 / US3D** (Jacksonville + Omaha, ~0.3 m), held-out tiles:

| Model | RMSE (m) | Building-pixel RMSE (m) | Per-building MAE (m) |
|---|---|---|---|
| U-Net, ResNet-34 | 3.52 | 8.03 | 1.89 |
| **Depth Anything V2-S, final recipe** | **3.18** | **7.12** | **1.62** |

Published DFC2019 results go down to 2.45 m RMSE (Depth2Elevation, ViT-B), probably on a random image split. DFC2019 has about 24 photos of each place, so random splits put the same place in train and test. A controlled study of how much that inflates scores is the next experiment.

## What I learned along the way

- **Tall buildings are compressed.** Buildings over 60 m come out at about 40% of their height. Longer training, a height-weighted loss and a small MSE term halved the error on 30 m+ buildings (7.5 → 3.8 m), but didn't remove the bias.
- **Bridges and elevated roads** are read as ground (about 6 m too low). Trees are slightly under-predicted.
- **Evaluation bugs I caught in my own code:**
  - An asymmetric padding bug made the U-Net hallucinate 170 m towers at evaluation time.
  - 40% of the DFC2023 "held-out" tiles overlapped training tiles. Re-scoring on the clean tiles left every conclusion unchanged (2.48 → 2.47 m).
  - A wrong pixel size (1.3 m instead of 0.3 m) drew DFC2019 buildings four times too wide in 3D.

  Each one is written up in the [lab notebook](docs/LOG.md).

## How it works

1. **Data.** Leak-safe splits by tile, spatial block or city (`configs/splits/`).
2. **Model.** Depth Anything V2-Small fine-tuned with L1 + scale-invariant log + gradient loss. L1 is weighted by building height, with a small MSE term. Trained in bf16 with a cosine learning-rate schedule and checkpoint selection that also scores tall buildings.
3. **Evaluation.** Pixel, building-pixel, per-building and floor-count metrics, split by height bin (`src/sat2city/eval/`).
4. **3D.** Per-building median height → GeoJSON LoD1 → CesiumJS viewer with shadows and a flood level (`web/`).
5. **Serving.** FastAPI (`api/`): predict an uploaded image or a benchmark tile.

## Run it

Python 3.11. Data lives outside the repo (set `SAT2CITY_DATA`). Paths are in `configs/paths.yaml`.

```bash
python -m venv venv
venv/Scripts/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
venv/Scripts/python -m pip install -r requirements.txt -e .
venv/Scripts/python -m pytest -q          # 47 tests
```

**Train:**
```bash
python -m sat2city.train --config configs/train/p2/d_mse.yaml --dataset dfc23 --split block --run-name my_run
```

**Serve and view:**
```bash
SAT2CITY_CKPT=<data>/runs/my_run/best.pt uvicorn api.main:app --port 8000
python -m http.server 8765 --directory web
# open http://localhost:8765/?api=http://127.0.0.1:8000
```

Opening `web/index.html` without `?api=` loads the static DFC2019 demo in `web/demo/`.

**Analysis scripts:** `scripts/calibration_check.py`, `failure_gallery.py`, `check_split_overlap.py` and `evaluate_run.py` (re-score a saved checkpoint). See [configs/train/p3/README.md](configs/train/p3/README.md).

## Limitations

- Heights are estimates. They are least reliable for very tall buildings and for cities unlike the training data.
- The 3D city uses reference footprints for benchmark tiles. Uploaded images only get footprints thresholded from the height map, which are rough.
- Uploaded images aren't resampled to the training resolution yet, so heights on other imagery are unreliable.
- The flood view compares water level with building height. It is not a hydraulic model.
- DFC2019 images have no georeference, so they are placed at an approximate location.

## Repository layout

```
src/sat2city/   data loaders, models and losses, metrics, training, inference, LoD1 export
api/            FastAPI service
web/            CesiumJS viewer and static DFC2019 demo (+ two early feasibility pages)
configs/        training recipes (one change per experiment) and split files
scripts/        dataset inspection, baselines, analysis, demo export
tests/          unit tests (metrics, splits, losses, API, LoD1, training utilities)
docs/           DATA (datasets and licences), DECISIONS, LOG (lab notebook), RESEARCH (related work)
```

## Data and acknowledgements

- **DFC2019 / US3D** (IEEE DataPort, CC-BY). The authors would like to thank the Johns Hopkins University Applied Physics Laboratory and IARPA for providing the data used in this study, and the IEEE GRSS Image Analysis and Data Fusion Technical Committee for organizing the Data Fusion Contest. Le Saux et al., 2019.
- **DFC2023 Track 2** (IEEE DataPort), used under the contest terms. Redistribution terms are still being checked, so no DFC2023 imagery, labels or trained weights are published here.
- **Depth Anything V2-Small** (Apache-2.0).
