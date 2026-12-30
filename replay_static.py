#!/usr/bin/env python3
"""Decompose RT-DETR-L false alerts and transfer the SH17 hysteresis setting."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(api, dataset, rows, policy, tau):
    ext = dataset == "hardhats_v2"
    c = Counter()
    for row in rows:
        boxes, states = api.gt_for_row(row, ext)
        c.update(states)
        dec = api.run_policy_on_row(row, policy, tau, 0.25)
        loc = ([d.head if d.head is not None else api.upper_central_proxy(d.person)
                for d in dec] if ext else [d.person for d in dec])
        pairs, missed, extra = api.match_boxes(boxes, loc, 0.50)
        for gi, pi in pairs:
            action = dec[pi].status
            if states[gi] == "compliant" and action == "violation":
                c["FP_m"] += 1
            if states[gi] == "violation":
                c[{"violation": "TP", "unknown": "U", "compliant": "C"}[action]] += 1
        c["FP_x"] += sum(dec[pi].status == "violation" for pi in extra)
        c["M"] += sum(states[gi] == "violation" for gi in missed)
        c["J"] += sum(d.status == "unknown" for d in dec)
    c["FP"] = c["FP_m"] + c["FP_x"]
    n = c["violation"] + c["compliant"] + c["unknown"]
    if sum(c[k] for k in ("TP", "U", "C", "M")) != c["violation"]:
        raise ValueError("Violation partition does not sum to the reference count")
    ref = api.evaluate_policy(rows, policy, tau, ext, 0.25)
    for k in ("TP", "FP", "J", "U", "C", "M"):
        if c[k] != ref[k]:
            raise ValueError((dataset, policy, tau, k, c[k], ref[k]))
    return dict(dataset=dataset, policy=policy, tau=f"{tau:.2f}", images=len(rows),
                N=n, N_pos=c["violation"], N_comp=c["compliant"], N_unc=c["unknown"],
                **{k: c[k] for k in ("TP", "FP_m", "FP_x", "FP", "J", "U", "C", "M")},
                F=f"{100*c['FP']/n:.2f}", Q=f"{100*c['J']/n:.2f}",
                R=f"{100*c['TP']/c['violation']:.2f}", F1=f"{ref['F1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--caches", type=Path, help="Defaults to SOURCE/caches")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.source.resolve()))
    import trace_and_sweep as api
    caches = args.caches or args.source / "caches"
    sums = {s.split()[1]: s.split()[0] for s in
            (caches / "SHA256SUMS.txt").read_text().splitlines() if s.strip()}
    inputs = {name: sha(args.source / name) for name in
              ("trace_and_sweep.py", "ppe_v2_policy.py")}

    def load(dataset):
        path = caches / (dataset + "_rtdetr_l_640.jsonl")
        inputs[path.name] = sha(path)
        if inputs[path.name] != sums[path.name]:
            raise ValueError("Cache digest mismatch for " + path.name)
        return api.load_cache(path)

    val = load("sh17_val")
    sweep = [replay(api, "sh17_val", val, "v2_hyst", k/100) for k in range(25, 86, 5)]
    feasible = [r for r in sweep if 100*r["FP"] <= 3*r["N"] and 100*r["J"] <= 40*r["N"]]
    peak = max(r["TP"] for r in feasible)
    ties = [r for r in feasible if r["TP"] == peak]
    best = max(ties, key=lambda r: Fraction(2*r["TP"], r["N_pos"]+r["TP"]+r["FP"]))
    # The F1 tie-break was retrospective. Include all ties and the fixed 0.50 control.
    thresholds = sorted({float(r["tau"]) for r in ties} | {0.50})
    report = dict(inputs_sha256=inputs, val_limits_per_100={"F": 3, "Q": 40},
                  feasible=[r["tau"] for r in feasible], recall_ties=[r["tau"] for r in ties],
                  retrospective_F1_choice=best["tau"])
    results = []
    for dataset in ("sh17_test", "hardhats_v2"):
        rows = load(dataset)
        specs = [("v1", .25), ("v2", .25), ("v2", .50), ("v2_asym", .50)]
        specs += [("v2_hyst", t) for t in thresholds]
        if dataset == "hardhats_v2":
            # The asymmetric policy uses different evidence rules. Carrying over
            # just the number is a secondary check, not a same-policy transfer.
            specs += [("v2_asym", float(best["tau"])), ("v2_asym", 0.70)]
        else:
            specs.append(("v2_hyst", 0.70))
        results.extend(replay(api, dataset, rows, p, t) for p, t in specs)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("validation.csv", sweep), ("test.csv", results)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (args.output / "selection.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
