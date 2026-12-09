# Automated Hardware QA Inspection Pipeline (POC)

Four-stage software-only quality assurance pipeline for industrial hardware parts (benchmarked on MVTec AD `metal_nut` and `screw`):

```text
Raw Image ─▶ [Stage 1: SAM2] ─▶ [Stage 2: PatchCore] ─▶ [Stage 3: Ollama VLM] ─▶ [Stage 4: Router + HITL UI]
             Crop & isolate     Anomaly score/heatmap    Defect label + conf     >95% Auto / <95% Human Queue
```

## Project Structure

```text
├── configs/default.yaml          # Central paths, model names, and thresholds
├── docs/qa-pipeline-poc-roadmap.md
├── stage1_seg/                   # Stage 1: SAM2 zero-shot segmentation & cropping
├── stage2/                       # Stage 2: Anomalib PatchCore anomaly detection
├── stage3_vlm/                   # Stage 3: Ollama VLM defect classification
├── stage4_ui/                    # Stage 4: Streamlit HITL dashboard
├── pipeline/                     # End-to-end pipeline orchestration (Phase 4)
├── data/                         # (gitignored) MVTec AD datasets
├── tools/                        # (gitignored) SAM2 clone & checkpoints
└── outputs/                      # (gitignored) crops, checkpoints, heatmaps, metrics
```

## Setup

1. Create a Python 3.10+ virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Download SAM2 checkpoints into `tools/sam2/checkpoints/` (e.g., `sam2.1_hiera_tiny.pt`) and place MVTec AD `metal_nut` / `screw` under `data/`.
3. Ensure [Ollama](https://ollama.com) is running locally with `llava-phi3` and `moondream` pulled:
   ```bash
   ollama pull llava-phi3
   ollama pull moondream
   ```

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
- **Stage 3 (VLM Smoke Test):**
  ```bash
  python stage3_vlm/vlm_smoke_test.py \
    --image ./data/metal_nut/test/scratch/000.png \
    --models moondream llava-phi3
  ```
- **Stage 4 (Streamlit UI):**
  ```bash
  streamlit run stage4_ui/hello_world.py
  ```
