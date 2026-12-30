#!/usr/bin/env python3
"""RT-DETR-L at 640 px. Bound pose counts from printed metrics without inference.

Run with no arguments to use the transcribed inputs. Optionally pass --source
pointing to the RT-PCAM release directory to verify the no-pose rows and gates
against the detection caches. Both paths write the same tables to --output.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import itertools
from pathlib import Path
import sys

# Images, N, N+, policy, number of images with a head conflict at .50 and .70.
SETS = {
    "SH17": (1620, 2734, 2181, "v2_hyst", (220, 180)),
    "Hard Hats v2": (2001, 5518, 1038, "v2_asym", (511, 385)),
}
# (TP, FP, J) without pose from the detection caches. Uniform at .50, then
# hysteresis on SH17 or asymmetric screening on Hard Hats at .50 and .70.
BASE = {
    "SH17": [(1584, 66, 968), (1572, 63, 984), (1543, 51, 816)],
    "Hard Hats v2": [(553, 1328, 2260), (552, 1041, 2259), (555, 879, 1723)],
}
# (R, F, Q, event F1) from Table 5. Preserve trailing zeros for rounding.
# The exact SH17 fixed-.50 counts are in Supplementary Material, Table S3.
PRINTED = {
    ("SH17", "0.70"): ("82.21", "2.52", "18.54", "0.8870"),
    ("Hard Hats v2", "0.50"): ("73.0", "25.0", "24.4", None),
    ("Hard Hats v2", "0.70"): ("71.5", "21.1", "16.9", "0.5042"),
}
S3_SH17 = (1828, 82, 663)
CACHES = {
    "SH17": ("sh17_test_rtdetr_l_640.jsonl",
             "dc4d1b21f4b70ebbd09c306b08fca75d2c457c407c6c49681e425a8a839ccc1b"),
    "Hard Hats v2": ("hardhats_v2_rtdetr_l_640.jsonl",
                     "8dceace16b6b50f0680aaf6bae2a4f5344e3c019675a5d3795739a43ea562196"),
}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def verify(source, caches):
    """Check the fixed operating points. This does not fit a pose threshold."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source.resolve()))
    import trace_and_sweep as api
    from ppe_v2_policy import associate_v2_with_pose
    for name, (n_img, n, n_pos, policy, gates) in SETS.items():
        filename, digest = CACHES[name]
        path = caches / filename
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, filename)
        rows = api.load_cache(path)
        ext = name == "Hard Hats v2"
        labels = Counter(s for r in rows for s in api.gt_for_row(r, ext)[1])
        require((len(rows), sum(labels.values()), labels["violation"]) == (n_img, n, n_pos), name)
        if ext:
            require(set(labels) == {"violation", "compliant"}, "Non-binary head label")
        for idx, (pol, tau) in enumerate([("v2", .50), (policy, .50), (policy, .70)]):
            ref = api.evaluate_policy(rows, pol, tau, ext, .25)
            require(tuple(ref[k] for k in ("TP", "FP", "J")) == BASE[name][idx], (name, pol, tau))
            if idx == 0:
                continue
            triggers = alerts = 0
            for r in rows:
                d = api.run_policy_on_row(r, pol, tau)
                d0 = associate_v2_with_pose(r["pred_boxes"], r["pred_classes"], api.row_scores(r),
                                            pose_dets=None, mode=pol[3:], tau_obj=tau)
                require(d == d0, "Baseline differs from the pose rule with no landmarks")
                triggers += any(v.reason in ("multi_head", "shared_head") for v in d)
                alerts += sum(v.status == "violation" for v in d)
            require(triggers == gates[idx - 1], (name, tau, triggers))
            if ext:
                require(alerts == ref["TP"] + ref["FP"], "Head-level alert count")
    print("Verified no-pose counts and conflict gates from detection caches.")


def window(text):
    """Use closed half-unit bounds to avoid assuming a tie-breaking rule."""
    half = Fraction(1, 2 * 10 ** len(text.split(".")[1]))
    return Fraction(text) - half, Fraction(text) + half


def candidates(text, denominator):
    # No arbitrary cap at the reference count. Extra records can exceed it.
    lo, hi = (v * denominator / 100 for v in window(text))
    return range(max(0, -(-lo.numerator // lo.denominator)), hi.numerator // hi.denominator + 1)


def pose_counts(name, tau):
    if (name, tau) == ("SH17", "0.50"):
        return [S3_SH17]
    _, n, n_pos, _, _ = SETS[name]
    r, f, q, f1 = PRINTED[name, tau]
    counts = []
    for t, p, j in itertools.product(candidates(r, n_pos), candidates(f, n), candidates(q, n)):
        if t > n_pos:
            continue
        if f1 is not None:
            lo, hi = window(f1)
            if not lo <= Fraction(2*t, t + p + n_pos) <= hi:
                continue
        counts.append((t, p, j))
    require(counts, ("No compatible counts", name, tau))
    return counts


def bounds(label, values):
    vals = list(values)
    return {label + "_min": min(vals), label + "_max": max(vals)}


def tabulate():
    stages, contrasts = [], []
    for name, (_, n, n_pos, policy, gates) in SETS.items():
        a, b, c = BASE[name]
        configs = {
            "uniform_050": ([a], "cache"),
            "retain_050": ([b], "cache"),
            "pose_050": (pose_counts(name, "0.50"), "S3 counts" if name == "SH17" else "Table 5 bounds"),
            "pose_070": (pose_counts(name, "0.70"), "Table 5 bounds"),
            "retain_070": ([c], "cache"),
        }
        for stage, (counts, source) in configs.items():
            entry = dict(dataset=name, stage=stage, policy="v2" if stage == "uniform_050" else policy,
                         source=source, N=n, N_pos=n_pos, compatible_triples=len(counts))
            for field, values in zip(("TP", "FP", "J"), zip(*counts)):
                entry.update(bounds(field, values))
            stages.append(entry)
        for label, before, after in [
            ("retain", "uniform_050", "retain_050"),
            ("pose", "retain_050", "pose_050"),
            ("screening_threshold", "pose_050", "pose_070"),
            ("pose", "retain_070", "pose_070"),
            ("table_5", "uniform_050" if name == "SH17" else "retain_050", "pose_070"),
        ]:
            diff = [tuple(y-x for x, y in zip(first, second))
                    for first, second in itertools.product(configs[before][0], configs[after][0])]
            entry = dict(dataset=name, change=label, baseline=before, comparison=after)
            for field, values in zip(("dTP", "dFP", "dJ"), zip(*diff)):
                entry.update(bounds(field, values))
            entry.update(bounds("dR_pp", (round(100*t/n_pos, 6) for t, _, _ in diff)))
            if label == "pose":
                entry.update(bounds("dFP_per_dTP", (round(p/t, 6) for t, p, _ in diff)))
                # All Hard Hats references are binary. Every issued alert is a
                # TP or FP. At fixed screening, the person record count is fixed.
                if name == "Hard Hats v2":
                    entry.update(bounds("d_alert_outputs", (t+p for t, p, j in diff)))
                    entry.update(bounds("d_compliant_outputs", (-j-t-p for t, p, j in diff)))
            contrasts.append(entry)
    return stages, contrasts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="Optional RT-PCAM release root")
    ap.add_argument("--caches", type=Path, help="Optional alternative to SOURCE/caches")
    ap.add_argument("--output", type=Path, default=Path.cwd())
    args = ap.parse_args()
    if args.caches and not args.source:
        ap.error("--caches requires --source")
    if args.source:
        verify(args.source, args.caches or args.source / "caches")
    else:
        print("Using transcribed no-pose counts. No cache replay requested.")
    args.output.mkdir(exist_ok=True, parents=True)
    for filename, rows in zip(("pose_stages.csv", "pose_contrasts.csv"), tabulate()):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (args.output / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(filename, len(rows), "rows")


if __name__ == "__main__":
    main()
