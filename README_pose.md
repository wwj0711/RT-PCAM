# Fixed-threshold comparisons of conflict-gated pose

The two CSV files cover RT-DETR-L at 640 pixels. Each comparison is within a dataset. SH17 uses 2,734 persons including 2,181 violations. Hard Hats v2 uses 5,518 heads including 1,038 violations. The operating threshold applies to person and head detections. Hysteresis on SH17 also uses that threshold to distinguish strong from weak helmets. Both retention policies keep helmets down to 0.25. The pose score threshold stays at 0.50.

## Reproduction

Python 3.10 or newer with the standard library is sufficient. To recompute both tables from the embedded counts and article metrics, run

```
python3 pose_bounds.py --output results
```

To also verify the no-pose counts from the RT-PCAM release, set the source directory containing `trace_and_sweep.py`, `ppe_v2_policy.py` and the `caches` subdirectory.

```
python3 pose_bounds.py --source /path/to/RT-PCAM --output results
```

The optional check verifies both detection file digests, reference totals, no-pose counts, agreement between the no-pose rule and its pose extension with no landmarks, and conflict gates. At 0.50 the gates select 220 of 1,620 SH17 images and 511 of 2,001 Hard Hats images, consistent with the rounded frequencies in Table 5. At 0.70 the detection-only gates select 180 and 385 images, respectively. These are counts of eligible images. No pose inference or timing measurements are performed.

## Reading the tables

- `pose_stages.csv` gives the minimum and maximum compatible counts for each configuration. `uniform` uses the same cutoff for all boxes. `retain` uses hysteresis on SH17 and asymmetric screening on Hard Hats v2. `pose` adds conflict-gated pose to the corresponding retention policy. The suffix gives the threshold in hundredths.
- `pose_contrasts.csv` subtracts the baseline from each comparison. Only the rows labeled `pose` hold screening fixed while adding pose. The `table_5` rows use the original baselines and also change the operating threshold. The ratio of changes in FP and TP is computed from counts. F and R have different denominators.
- The no-pose counts come from detection-cache replay. The exact SH17 pose counts at 0.50 come from Table S3. All other pose counts are arithmetic bounds from the reported metrics in Table 5. They are conditional on direct rounding of the pooled metrics to the displayed precision. The bounds include both endpoints at half a unit in the last displayed place. They measure rounding uncertainty only.
- For each printed R, F and Q we enumerate nonnegative integer values of TP, FP and J consistent with 100 TP / N+, 100 FP / N and 100 J / N. Where available, event F1 adds the constraint 2 TP / (N+ + TP + FP). No pose-validation sweep or per-image pose decisions are reconstructed.

At 0.70 on Hard Hats v2, the rounded R and F1 with F constrain TP and FP to 742 and 1,163. Q allows 930 to 935 referrals. Compared with 555 true alerts and 879 false alerts without pose at the same threshold, this implies 187 more true alerts and 284 more false alerts in aggregate, or 1.52 additional false alerts per net additional true alert.

Each retained person produces one output at a fixed threshold. Hard Hats labels every reference as helmeted or bare and counts unmatched alerts as extra false positives. Thus the total number of alert outputs is TP + FP. The 788 to 793 fewer referrals at 0.70 imply 471 more alerts and 317 to 322 more compliant decisions. Independent head matching can change the reference assigned to an output. These net changes cannot identify individual transitions, the split of additional errors between helmeted and unmatched heads, or their causes. The same output-count identity need not hold on SH17 because uncertain references are excluded from binary scoring.
