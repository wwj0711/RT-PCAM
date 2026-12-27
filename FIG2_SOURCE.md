# Figures 1–3 | Motivation, RT-PCAM workflow and Hard Hats v2 cases

## Figures 1 and 2

The editable sources for the research motivation diagram (Fig. 1) are `Fig1_Motivation.pptx` and `Fig1_Motivation.svg`.

The editable sources for the layered RT-PCAM workflow are `Fig2_RTPCAM.ai` (six-layer Adobe Illustrator vector document), `Fig2_RTPCAM.pptx` (native PowerPoint shapes, connectors and text boxes), and `Fig2_RTPCAM.svg`. The photographic crops in H2, H3 and H5 come from three independent Hard Hats v2 test images listed below, using the H3 head and helmet boxes in `inputs/cases.json` (where the helmet score `0.35` falls below the uniform `0.50` cutoff and is retained as weak evidence under hysteresis).

All labels use embedded vector fonts, and photographic crops are embedded at native pixel resolution without upsampling. In Fig. 2, the candidate-ownership graph, conflict-only pose landmarks and seven-frame track timeline are schematic illustrations of the RT-PCAM decision rules rather than consecutive video frames or additional detections on image H3.

## Redrawing Figure 3

Keep `redraw_fig2.py` beside `inputs/` (requires Python 3.10+, NumPy, Pillow and Matplotlib, using Arial with fallback to Liberation Sans or DejaVu Sans):

- `python3 redraw_fig2.py --wide-context` writes `Fig2_600ppi.pdf` (copy to `main/Fig3.pdf` for publication typesetting at `≥ 600` ppi) and a raster preview.
- `python3 redraw_fig2.py` writes a tighter-crop `Fig2.pdf` for close-up inspection.

At the `160 × 75` mm figure size, the full-scene panels render at `1,084` ppi and the `--wide-context` crop panels render at `610` ppi (`305–406` ppi in the tighter inspection view), while bounding boxes, legends, rules and `8.05–9` pt labels remain vector graphics.

## Source photographs and coordinates

Source images and COCO annotations come from [Hard Hats v2](https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5/dataset/2) (Roboflow Universe Projects, distributed via [keremberke](https://huggingface.co/datasets/keremberke/hard-hat-detection) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). `inputs/H2.jpg`, `H3.jpg`, `H5.jpg` and `H6.jpg` are unmodified `640 × 640` test JPEGs renamed to case identifiers, with crops, box overlays and text annotations added in the figure:

| Case | Test image ID | COCO annotation ID | Reference class | Reference box (left, top, width, height) |
|---|---:|---:|---|---|
| H2 | 384 | 1000 | no-hardhat | 510, 286, 101, 148.5 |
| H3 | 426 | 1116 | hardhat | 463, 207, 75.5, 57 |
| H5 | 1603 | 4407 | no-hardhat | 107, 375, 53, 87 |
| H6 | 282 | 785 | no-hardhat | 82, 442, 101, 148 |

`inputs/cases.json` stores the original filenames, COCO reference boxes (`reference_xywh`) and plotted RT-DETR-L boxes (`v1_xyxy` and `v2_xyxy`, in `[left, top, right, bottom]` pixels rounded to three decimals) for the focal worker and relevant competing boxes. The displayed confidence annotations (`Helmet score 0.35` in H3 and `Person score 0.36` in H6, taken from the frozen RT-DETR-L Hard Hats v2 prediction cache) are stored in the `info` dictionary of `redraw_fig2.py`. Under `v1`, the plotted boxes correspond to the head (H2), head and helmet (H3), head (H5), and person and head (H6); under screened `v2`, they show the retained heads (H2, H3), the upper-body proxy `r(p)` (H5) and the unassigned head left after person-box removal (H6).
