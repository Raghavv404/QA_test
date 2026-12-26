# QA Pipeline POC — Project Roadmap

> **Original POC roadmap, kept for history.** Stage 3 (VLM) was removed on 26 December 2026 after scoring 0 of 32. Current plan: [PLAN.md](../PLAN.md).

### Automated Hardware Inspection with SAM2 + Anomalib + VLM + HITL Dashboard

**Goal:** Prove technical viability of a software-only, four-stage QA pipeline on public datasets (MVTec AD / Screws) before pitching to plant leadership.
**Timeline:** 6 weeks (compressible to 4 if scope is trimmed — see "Fast-Track" note at the end)
**Definition of done:** All four POC evaluation metrics measured on a held-out MVTec test split, with a working end-to-end demo (image in → pass/fail or HITL flag out).

---

## Phase 0 — Setup & Environment

**Objective:** Get every repo running standalone before wiring them together.

- Stand up local compute environment (confirm GPU/CPU availability — note the 300ms/frame latency target likely needs a GPU for SAM2 + Anomalib)
- Clone and smoke-test each repo independently:
  - `segment-anything-2` — run on 2–3 sample images
  - `anomalib` — run a pretrained PatchCore example
  - `ollama` — pull `moondream2` and/or `llava-phi3`, confirm local inference
  - `streamlit` or `gradio` — hello-world app running
- Download and inspect datasets: MVTec AD (nut/screw subsets), MVTec Screws, one Roboflow fastener set
- Set up project repo structure (`/data`, `/stage1_seg`, `/stage2_anomaly`, `/stage3_vlm`, `/stage4_ui`, `/pipeline`, `/eval`)

**Deliverable:** All 4 tools run independently on sample data; dataset folders organized and documented.

---

## Phase 1 — Stage 1: Auto-Segmentation & Cropping

**Objective:** Zero-shot isolate hardware parts from background, normalize crops.

- Integrate SAM2 for automatic mask generation (no manual prompts — use automatic mask generator mode)
- Filter/select the dominant foreground object per image (heuristics: largest central mask, or size/aspect filters tuned to nuts/screws)
- Normalize crop size and orientation
- Batch-process MVTec nut/screw subset → save crops to disk with metadata (original path, mask, bounding box)

**Deliverable:** Script that takes a raw image → outputs a clean, cropped, background-removed part image. Validate visually on ~50 samples.

**Risk to flag:** SAM2 is not defect-aware — it segments the whole part, not damaged regions. Confirm early that segmentation quality doesn't degrade on visibly defective parts (bent shafts, etc.) — a bent part might get an unexpected mask.

---

## Phase 2 — Stage 2: Unsupervised Anomaly Detection

**Objective:** Train "clean-only" anomaly models and generate heatmaps + deviation scores.

- Train PatchCore (and optionally FastFlow for comparison) on **clean-only** samples from MVTec nut/screw subset via Anomalib
- Run inference on held-out clean + defective samples
- Generate heatmap overlays and per-image anomaly scores
- Establish a threshold (or score distribution) that separates clean vs. defective on validation data
- Wire Stage 1 output (cropped images) as Stage 2 input

**Deliverable:** Given a cropped part image → anomaly heatmap + numeric deviation score. Initial pass at the >98% recall target, measured on validation split.

**Risk to flag:** Recall vs. false-positive tradeoff — pushing recall to >98% will likely inflate the HITL referral rate above the <10% target. This tension should be explicitly tracked, not resolved by only tuning one metric.

---

## Phase 3 — Stage 3: VLM Defect Classification

**Objective:** Turn anomaly scores into human-readable defect categories with confidence.

- Prompt-engineer `moondream2` / `llava-phi3` via Ollama to classify cropped image + heatmap into defect categories (Thread Damage, Surface Burr, Bent Shaft, etc.)
- Design a structured output format (JSON) so downstream stages can parse label + confidence programmatically
- Calibrate confidence scores against the 95% auto-pass/fail threshold from the workflow diagram
- Test on a labeled MVTec subset to sanity-check classification accuracy against ground truth defect types

**Deliverable:** Given crop + heatmap + anomaly score → structured `{label, confidence}` output. Confusion matrix against MVTec ground-truth labels.

**Risk to flag:** Small VLMs (moondream2, llava-phi3) are lightweight but may struggle with fine-grained industrial defect vocabulary out of the box — plan a fallback (few-shot prompting with example images, or a simple prompt-tuning pass) if zero-shot classification accuracy is weak.

---

## Phase 4 — Stage 4: HITL Dashboard + Pipeline Integration

**Objective:** Wire all stages into one pipeline; build the operator review UI.

- Build the end-to-end orchestration script: image in → SAM2 crop → Anomalib score/heatmap → VLM label/confidence → routing decision
- Implement the confidence-based router (>95% → auto pass/fail; <95% → HITL queue)
- Build Streamlit/Gradio dashboard:
  - Display original frame, SAM2 crop, anomaly heatmap, VLM label + confidence
  - Pass/Fail verification buttons for the operator
  - Log operator decisions to a queue/table (this becomes the active learning dataset)
- Mock the "conveyor belt" trigger as a REST API endpoint accepting image payloads, per the out-of-scope note in the plan

**Deliverable:** Working end-to-end demo — drop an image in via the API, watch it flow through all 4 stages, land in either an auto-decision or the HITL queue.

---

## Phase 5 — Evaluation & Active Learning Loop

**Objective:** Measure against all four POC metrics and demonstrate the active learning concept.

- Run the full pipeline over a held-out MVTec test split; compute:
  1. **Anomaly Detection Recall** (target >98%)
  2. **Human Referral Rate** (target <10% on clean batches)
  3. **Inference Latency** end-to-end per frame (target <300ms)
  4. **Active Learning Efficiency** — simulate 2–3 rounds of operator corrections feeding back into Stage 2/3 thresholds or few-shot examples, and measure whether the HITL referral rate drops
- Log and visualize results (a simple metrics table/chart is enough for a POC pitch)
- Write up findings: where the pipeline meets targets, where it doesn't, and why (e.g., latency likely dominated by SAM2 + VLM inference — worth profiling per-stage timing)

**Deliverable:** Metrics report + demo recording, ready to present to plant leadership.

---

## Phase 6 — Polish & Pitch Prep

- Clean up the dashboard UI for a live demo
- Prepare a short slide/one-pager summarizing architecture, metrics achieved vs. targets, and next steps for a real deployment (camera integration, PLC triggers, on-site installation — explicitly called out as Phase 2 work)
- Document known limitations and the path from POC to production

**Deliverable:** Demo-ready POC + pitch materials.

---

## Key Risks to Track Throughout

- **Recall vs. referral-rate tension** (Phase 2/3): tightening one usually loosens the other — track both from day one, not just at evaluation.
- **Latency budget** (<300ms/frame): SAM2 and VLM inference are the likely bottlenecks — profile per-stage timing early rather than only at the end.
- **VLM classification accuracy on industrial vocabulary**: validate against MVTec ground truth in Phase 3, not just visually.
- **Segmentation on defective (deformed) parts**: confirm SAM2 masks stay usable on bent/damaged samples, not just clean ones.
