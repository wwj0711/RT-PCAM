# RT-PCAM: Selective Wearer Association for Real-Time Safety Helmet Monitoring

[![Paper](https://img.shields.io/badge/Journal-JRTIP%20(Under%20Review)-blue)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official evaluation, violation-tracing, and review-capacity analysis repository for:

> **RT-PCAM: selective wearer association for real-time safety helmet monitoring**  
> Weijie Weng, Hui Ma\*, Boyang Zhang  
> School of Data Science, Chengdu Technological University, Chengdu, 611730, Sichuan, China  
> \*Corresponding author: `mahuiswjtu@163.com`

---

## Overview

In crowded construction sites, object detectors often localize helmets accurately while leaving wearer ownership ambiguous. Standard box-level metrics (e.g., mAP) and uniform confidence screening cannot show whether a shorter human-review queue comes from resolving an assignment conflict or from discarding a worker's only reviewable record.

**RT-PCAM** operates directly on unmodified detector outputs and is paired with a deterministic **four-state violation-transition framework** ($A$: direct alert, $U$: referral for review, $C$: incorrect compliance, $M$: evaluation-only missing match):

1. **Evidence-retaining association (`v2`, `v2+asym`, `v2+hyst`)**: enforces bidirectional unique person–head matching while retaining low-confidence helmet candidates down to $0.25$ to reduce false alerts caused by discarded evidence.
2. **Conflict-gated facial-landmark disambiguation**: `ppe_v2_policy.py` applies conflict-gated anatomical scoring to externally supplied pose detections when head ownership is contested (the full `YOLO11n-Pose` / Core ML inference runtime is planned upon acceptance).
3. **Past-only track-history confirmation**: resolves eligible single-frame video ambiguities using earlier direct binary decisions on the same track without writing inferred labels back into history.
4. **Finite review-capacity analysis**: quantifies exact operating regimes where confidence screening increases or decreases total recovered violations under limited vs. full human review capacity.

---

## Release Status & Relationship to Online Resource 2 (`ESM_2.zip`)

This repository contains all scripts and figure sources distributed in **Online Resource 2 (`ESM_2.zip`)**, plus **three path-sanitized RT-DETR-L 640 numeric prediction caches** (`caches/`, box coordinates and class scores only — zero raw images) so reviewers and readers can reproduce Tables 1, 2, and 4 out of the box.

| Component | Status | Notes |
| --- | --- | --- |
| Core association policies (`v1`, `Hungarian`, `v2`, `v1+defer`, `v2+asym`, `v2+hyst`) & gated pose association | **Released (`ppe_v2_policy.py`)** | Python 3.10+ standard library only |
| Four-state violation tracer, threshold sweep & CPU timing replay | **Released (`trace_and_sweep.py`)** | Runs directly on bundled `caches/*.jsonl` |
| Finite review-capacity crossover calculator | **Released (`review_capacity.py`)** | Reproduces SH17 capacity trade-offs from Tables 1 & 2 |
| Path-sanitized RT-DETR-L 640 prediction caches (SH17 val/test & Hard Hats v2) | **Released (`caches/`, with `SHA256SUMS.txt`)** | Bare filenames & numeric boxes only (no images) |
| Editable publication figure sources (`Figs. 1–5`) | **Released (`Fig1_Motivation.pptx`, `Fig1_Motivation.svg`, `Fig2_RTPCAM.pptx`, `Fig2_RTPCAM.svg`, `redraw_fig2.py`, `draw_vectors.py`)** | Attribution & coordinates in `FIG2_SOURCE.md` |
| Remaining detector caches, training scripts, trained weights & full real-time Core ML / Web deployment system | **Planned upon acceptance** | Full end-to-end streaming and asynchronous review system |

---

## Repository Structure

```text
RT-PCAM/
├── ppe_v2_policy.py              # Standalone RT-PCAM policies & conflict-gated pose association
├── trace_and_sweep.py            # Prediction-cache replay, 4-state transitions & threshold sweep
├── review_capacity.py            # Review-capacity crossover calculator (Tables 1 & 2)
├── caches/                       # Path-sanitized numeric RT-DETR-L 640 caches (no images)
│   ├── sh17_test_rtdetr_l_640.jsonl
│   ├── sh17_val_rtdetr_l_640.jsonl
│   ├── hardhats_v2_rtdetr_l_640.jsonl
│   └── SHA256SUMS.txt
├── Fig1_Motivation.pptx          # Editable native PowerPoint source for Fig. 1 (motivation)
├── Fig1_Motivation.svg           # Editable vector SVG source for Fig. 1 (motivation)
├── Fig2_RTPCAM.pptx              # Editable native PowerPoint source for Fig. 2 (workflow)
├── Fig2_RTPCAM.svg               # Editable vector SVG source for Fig. 2 (workflow)
├── draw_vectors.py               # Vector generator for Figs. 4 and 5
├── redraw_fig2.py                # Publication-grade generator for Fig. 3
├── FIG2_SOURCE.md                # Source image IDs, boxes, display scores & CC BY 4.0 attribution
├── inputs/                       # Hard Hats v2 qualitative cases (CC BY 4.0) + cases.json
├── requirements.txt              # Optional plotting dependencies (core code uses stdlib only)
└── LICENSE                       # MIT License
```

---

## Quick Start

```bash
git clone https://github.com/wwj0711/RT-PCAM.git
cd RT-PCAM
```

### 1. Reproduce the Review-Capacity Analysis (Zero External Dependencies)

Requires Python 3.10+ (standard library only):

```bash
python3 review_capacity.py
```

Verifies the SH17 recovery trade-offs from Tables 1 and 2:
- At a fixed capacity of **968 reviews** (uniform sampling without replacement, accurate inspection), screened `v2` recovers **2,002** violations vs. **1,807** expected for raw `v2`.
- At **full review capacity**, raw `v2` recovers **2,035** violations (**+33** more than screened `v2`).

### 2. Reproduce Core Evaluation Tables Directly from Bundled Caches (Zero External Dependencies)

All commands below run immediately out of the box on the bundled numeric caches in `caches/`:

```bash
# Reproduce Table 1 (all six decision rules on identical SH17 RT-DETR-L detections)
python3 trace_and_sweep.py --cache caches/sh17_test_rtdetr_l_640.jsonl --mode table1

# Reproduce Table 2 four-state violation transition matrices (SH17 and Hard Hats v2)
python3 trace_and_sweep.py --cache caches/sh17_test_rtdetr_l_640.jsonl --mode trace
python3 trace_and_sweep.py --cache caches/hardhats_v2_rtdetr_l_640.jsonl --external --mode trace

# Reproduce SH17 validation threshold sweep for three-state hysteresis
python3 trace_and_sweep.py --cache caches/sh17_val_rtdetr_l_640.jsonl --mode sweep --policy v2_hyst

# Reproduce Hard Hats v2 zero-shot asymmetric screening (Table 4, RT-DETR-L)
python3 trace_and_sweep.py --cache caches/hardhats_v2_rtdetr_l_640.jsonl --external --mode eval --policy v2_asym --tau 0.50
```

Verify bundled cache integrity:

```bash
shasum -a 256 -c caches/SHA256SUMS.txt
```

### 3. Regenerate Publication Figures (Figs. 3–5)

```bash
pip install -r requirements.txt
python3 redraw_fig2.py --wide-context
python3 draw_vectors.py
```

---

## Datasets & Attribution

- **SH17**: [GitHub (ahmadmughees/SH17dataset)](https://github.com/ahmadmughees/SH17dataset) — CC BY-NC-SA 4.0 (derived SH17 numeric box caches in `caches/` carry the same non-commercial research attribution).
- **Hard Hats v2**: [Hugging Face (keremberke/hard-hat-detection)](https://huggingface.co/datasets/keremberke/hard-hat-detection) — CC BY 4.0 (case overlays in `inputs/` are documented in `FIG2_SOURCE.md`).
- **Roboflow 100 Construction Safety**: [Roboflow Universe](https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb) — CC BY 4.0.
- The 13 recorded construction-site videos are not redistributed under their source licensing terms; derived timing logs, clip identifiers, and human-audit manifests are available from the corresponding author upon reasonable request.

---

## Citation

If you find this framework or code useful in your research, please cite:

```bibtex
@article{weng2026rtpcam,
  title   = {RT-PCAM: selective wearer association for real-time safety helmet monitoring},
  author  = {Weng, Weijie and Ma, Hui and Zhang, Boyang},
  journal = {Journal of Real-Time Image Processing},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). Third-party dataset sample images in `inputs/` retain their CC BY 4.0 license (see `FIG2_SOURCE.md`), and derived SH17 evaluation caches in `caches/` remain subject to SH17's CC BY-NC-SA 4.0 license.
