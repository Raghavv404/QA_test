# Automated Hardware QA Inspection Pipeline (POC)

Software-only quality checks for screws, bolts and nuts, with a person deciding unclear cases:

```text
Raw image ─▶ [SAM2 outline] ─▶ [Size and shape limits] ─▶ [PatchCore surface score] ─▶ [Router + review UI]
```

## Project Structure

```text
├── configs/default.yaml          # Central paths, model names, and thresholds
├── docs/qa-pipeline-poc-roadmap.md
├── stage1_seg/                   # Stage 1: SAM2 zero-shot segmentation & cropping
├── stage2/                       # Stage 2: Anomalib PatchCore anomaly detection
├── geometry/                     # Size and shape measurement, ISO sizes, tolerances
├── surface/                      # Good/bad surface-defect model trained on labelled photos
├── benchmarks/                   # Simulated size benchmark
├── demo/                         # Offline demo screen for factory visits
├── tests/
├── stage4_ui/                    # Stage 4: Streamlit HITL dashboard
├── pipeline/                     # End-to-end pipeline orchestration (Phase 4)
├── data/                         # (gitignored) MVTec AD datasets
├── tools/                        # (gitignored) SAM2 clone & checkpoints
└── outputs/                      # (gitignored) crops, checkpoints, heatmaps, metrics
```

## Setup

1. Create a Python 3.10+ virtual environment and install dependencies:
   ```bash
   python -m venv vevn
   source vevn/bin/activate
   python -m pip install -r requirements.txt
   ```
2. Download SAM2 checkpoints into `tools/sam2/checkpoints/` (e.g., `sam2.1_hiera_tiny.pt`) and place MVTec AD `metal_nut` / `screw` under `data/`.

## Running the Stages

- **Stage 1 (Segmentation & Cropping):**
  ```bash
  python stage1_seg/segment_and_crop.py \
    --input_dirs ./data/metal_nut/test ./data/screw/test \
    --checkpoint ./tools/sam2/checkpoints/sam2.1_hiera_tiny.pt \
    --output_dir ./outputs/stage1_seg/phase1_validation \
    --num_samples 50 --save_viz
  ```
- **Stage 2 (PatchCore Train & Threshold Eval):**
  ```bash
  python stage2/train_and_eval.py \
    --data_root ./data --category metal_nut \
    --output_dir ./outputs/stage2/phase2_patchcore
  ```
- **Stage 4 (Streamlit UI):**
  ```bash
  streamlit run stage4_ui/hello_world.py
  ```

## Phase 2 evaluation on Stage 1 crops

From the repository root, crop the train and test images for both MVTec AD
categories, preserving the dataset layout:

```bash
export MPLBACKEND=Agg
python stage1_seg/segment_and_crop.py \
  --input_dirs data/metal_nut/train data/metal_nut/test data/screw/train data/screw/test \
  --checkpoint tools/sam2/checkpoints/sam2.1_hiera_tiny.pt \
  --output_dir outputs/phase2_cropped/crops_512 \
  --num_samples 815 --preserve_structure \
  --encoder_size 512 --points_per_side 4 --points_per_batch 16
```

The 512 px encoder configuration reduces CPU time and retries implausible masks
with the default 1024 px encoder. Saved crops are 256 px. The metadata records
the input path, crop path, bounding box, and encoder size for each image.

```bash
for category in metal_nut screw; do
  python stage2/train_and_eval.py --cropped \
    --data_root outputs/phase2_cropped/crops_512 \
    --category "$category" --output_dir "outputs/phase2_cropped/$category"
done
```

PatchCore fits on `train/good`. Anomalib splits the labeled evaluation crops
evenly by clean/defective label with seed 42. The script selects the threshold on
the validation half and applies it to the held-out half. Each run saves a
checkpoint, per-image scores with split labels, validation and held-out metrics,
the validation threshold tradeoff, and sample held-out heatmap overlays. Clean
referral rate here is the fraction of clean images flagged by PatchCore.

### Phase 2 baseline results

SAM2 produced 815 crops. PatchCore fit on 220 clean metal-nut crops and 320 clean
screw crops. The table uses the high-recall threshold selected on validation.

| Category | Threshold | Validation recall | Validation clean flagged | Held-out recall | Held-out clean flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metal nut | 0.5000 | 100% (46/46) | 0% (0/11) | 97.87% (46/47) | 0% (0/11) |
| Screw | 0.4795 | 98.31% (58/59) | 35% (7/20) | 100% (60/60) | 28.57% (6/21) |

Both categories exceeded 98% recall on validation. On held-out crops, metal-nut
recall fell below that target and screw false positives exceeded 10%. The missed
metal nut, `metal_nut/test/bent/007.png`, lost part of a visible bent tab during
segmentation. The thresholds above were applied to the held-out crops as selected
on validation.

## Phase 4 inspection API and review dashboard

From the repository root, launch the dashboard:

```bash
vevn/bin/python -m pip install 'streamlit>=1.40.0'
vevn/bin/python -m streamlit run stage4_ui/dashboard.py --server.address 127.0.0.1
```

Choose a part type, upload an image, and select **Inspect image**. The result
appears in the review queue, where you can compare the images and record a
pass or fail decision.

To test the conveyor API separately, run it in another terminal:

```bash
python -m pipeline.api
```

Send a PNG or JPEG as the request body, with `metal_nut` or `screw` in the
category query parameter:

```bash
curl --fail-with-body 'http://127.0.0.1:8080/inspect?category=metal_nut' \
  -H 'Content-Type: image/png' \
  --data-binary @data/metal_nut/test/bent/000.png
```

The response contains the inspection ID, measurements, PatchCore score,
routing reason, and timings. Refresh the dashboard
to view the queued inspection, compare the original, crop, and heatmap, and save
a pass or fail decision. Inspection artifacts and the SQLite review history
are saved under `outputs/phase4`. If you override `--root` for the API, give the
dashboard the same value after `--`.

Dashboard uploads always go to review. Starting the API with `--enable-auto`
lets clear results through: a part passes only when its size was checked against a
spec and its surface score is clearly normal, and fails when either is clearly
wrong. Everything else, including errors, goes to review.

To inspect one image directly from the terminal and populate the same dashboard
queue, run:

```bash
python -m pipeline.inspect --category screw --image data/screw/test/thread_top/000.png
```

## Demo screen for factory visits (demo)

```bash
python -m demo.server
```

Then open http://127.0.0.1:8090. It works without internet and needs only `numpy`,
`opencv-python` and `pyyaml`, not SAM2 or Streamlit.

- **Bolts and nuts:** ten simulated photos run through the real size checks.
- **Screw heads:** six real M2 photos run through the surface model. This tab appears only on a
  computer that has the photos and the trained model (next section). Both are too big for git.
- **Your photo:** check a JPEG or PNG of a bolt or nut taken on a light panel. Set the scale first
  from a photo of a part of known length, with the camera at the same height.

The software only suggests; a person accepts or rejects, and the list can be saved as CSV.
Nothing is uploaded, and decisions are lost when the tab closes unless saved.

## Surface-defect model (surface)

Trains on labelled close-ups of one part under one fixed camera. A model does not
carry over to another part, camera or lighting. Results are in [PLAN.md](PLAN.md).

Data: [M2 screw defect detection dataset](https://data.mendeley.com/datasets/2y6mcsyrpy/2),
Rizki Putra Prastio and Rodik Wahyu Indrawan, 2026, CC BY 4.0, doi 10.17632/2y6mcsyrpy.2.
Download `HEAD.rar` in a browser and unpack it into `data/m2_screw/images/`.

```bash
python -m surface.train --data data/m2_screw/images/HEAD --crop 252 302 96 96 --keep-radius 68 --out outputs/surface/m2_head
python -m surface.evaluate --model outputs/surface/m2_head/model.pt --data data/m2_screw/images/HEAD
python -m surface.model --model outputs/surface/m2_head/model.pt --image photo.png
```

It is not connected to `pipeline.inspect`, because these photos are M2 screw heads
and the pipeline inspects other parts.

## Size and shape checks (geometry)

See [PLAN.md](PLAN.md) for current status, measured accuracy and next steps.

PatchCore sees a crop resized to 256 × 256, so it cannot tell a long screw from a
short one. `geometry/` measures the part on the full-resolution outline instead and
checks each value against a tolerance spec.

| Part | Main measurements |
| --- | --- |
| Screw | length under head, head height and width, shank diameter, thread pitch, straightness, bend angle |
| Metal nut | across flats, across corners, hole count, hole diameter, hole offset |

**Photos must be backlit**, with the whole part in view. A photo with glare, shadow or a
cut-off part is refused, because its outline cannot be trusted.

1. Calibrate: photograph a gauge of known length, then put the printed `mm_per_px` under
   `geometry` in `configs/default.yaml`. Keep the camera and lens fixed afterwards.

   ```bash
   python -m geometry.measure --calibrate --image gauge.png --known-length-mm 25
   ```

2. Create a spec from a standard size (read the source notes in `geometry/standards.py` first):

   ```bash
   python -m geometry.standards bolt --size M8 --length 40 --out configs/geometry/screw.yaml
   ```

   For a non-standard part, learn the spec from good samples with `python -m geometry.tolerance fit`,
   or write it by hand from the drawing, for example `length: {min: 24.5, max: 25.5}`.

3. Check a part:

   ```bash
   python -m geometry.tolerance check --spec configs/geometry/screw.yaml --image part.png --mm-per-px 0.025 --uncertainty 0.04
   ```

When `configs/geometry/<category>.yaml` exists, `pipeline.inspect` applies it. Parts out of
tolerance go to review, or fail with `--enable-auto`. Parts that cannot be measured, or lie within
`uncertainty` of a limit, always go to review.

Fit specs with the same outline method you inspect with. SAM2 may fill in a nut's hole.

Run the tests and the simulated accuracy benchmark:

```bash
python -m pytest tests
python -m benchmarks.run
```
