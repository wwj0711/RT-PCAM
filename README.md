# RT-PCAM: Selective Wearer Association for Real-Time Safety Helmet Monitoring

[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Supplementary Code accompanies the manuscript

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

## Scope of the supplied data

The three path-sanitized numeric caches cover RT-DETR-L at 640 pixels. They contain detector outputs and reference annotations. They support Tables 1 and 2 and the RT-DETR-L rows of Tables 4 and S11. The other four detectors are represented by aggregate counts. Their raw predictions are required for an independent image-level replay. Pose counts inferred from rounded metrics have a separate provenance described in `README_pose.md`. The archive contains no video tracks or per-image pose landmarks.

## Repository Structure

```text
RT-PCAM/
├── ppe_v2_policy.py              # Standalone RT-PCAM policies & conflict-gated pose association
├── trace_and_sweep.py            # Prediction-cache replay, 4-state transitions & threshold sweep
├── review_capacity.py            # Review-capacity crossover calculator (Tables 1 & 2)
├── replay_static.py              # RT-DETR-L false alerts and frozen hysteresis thresholds
├── transfer_validation.csv       # All 65 SH17 validation settings
├── transfer_results.csv          # Selected settings and fixed controls across five detectors
├── pose_bounds.py                # Integer count ranges compatible with printed metrics
├── README_pose.md                # Methods and provenance for Table S12
├── pose_stages.csv               # Counts by policy
├── pose_contrasts.csv            # Paired policy differences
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

## Quick start

Extract the archive and run the following commands in its top directory. The evaluation routines use Python 3.10 or later and the standard library. No network connection is needed.

### Additional checks in Sections S2, S3 and S10

```sh
python3 replay_static.py --output replay
python3 pose_bounds.py --source . --output replay
```

The first command verifies the three cache hashes, then writes `validation.csv`, `test.csv` and `selection.json`. FP_m counts alerts on matched helmeted references. FP_x counts unmatched alerts. J counts all referrals. TP, U, C and M partition reference violations. Uncertain SH17 references contribute to N but do not enter binary scores. F and Q are measured per 100 references and R is measured per 100 violations.

In `transfer_validation.csv`, keep rows with 100 FP ≤ 3 N and 100 J ≤ 40 N. Maximize TP within detector, breaking a tie retrospectively by the largest 2 TP / (N_pos + TP + FP). The selected SH17 thresholds are reused without target tuning. In `transfer_results.csv`, compare **frozen** and **control** on Hard Hats v2 to check Table S11. Both use hysteresis, with 0.50 as the control. The **uniform** and **asymmetric** rows use different helmet rules. Table 4 reports these two policies for three detectors. The two other medium YOLO detectors were included in a separate post hoc replay.

The second command checks the no-pose counts from the caches and derives the bounds in Table S12 from the reported pose metrics. It does not run pose inference. The capacity calculation below includes the hypothetical review sensitivity analysis in Section S2.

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
(cd caches && shasum -a 256 -c SHA256SUMS.txt)
```

### 3. Regenerate Publication Figures (Figs. 3–5)

```bash
pip install -r requirements.txt
python3 redraw_fig2.py --wide-context   # writes Fig2_600ppi.pdf (Fig3.pdf in manuscript)
python3 draw_vectors.py                 # writes Fig4.pdf and Fig5.pdf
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
@misc{weng2026rtpcam,
  title   = {RT-PCAM: selective wearer association for real-time safety helmet monitoring},
  author  = {Weng, Weijie and Ma, Hui and Zhang, Boyang},
  year    = {2026},
  note    = {Research manuscript}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). Third-party dataset sample images in `inputs/` retain their CC BY 4.0 license (see `FIG2_SOURCE.md`), and derived SH17 evaluation caches in `caches/` remain subject to SH17's CC BY-NC-SA 4.0 license.
