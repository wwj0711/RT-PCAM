#!/usr/bin/env python3
"""Replay all six Table 1 policies (v1, Hungarian, v2, screened v2, screened Hungarian, v1+defer),
asymmetry, hysteresis, transitions, triage and CPU timing from frozen caches."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

from ppe_v2_policy import (
    accumulate_transitions,
    associate_hungarian,
    associate_v1,
    associate_v1_defer,
    associate_v2,
    filter_detections,
    match_boxes,
    positive_outcomes,
    upper_central_proxy,
)


def load_cache(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["image"].replace("\\", "/").split("/")[-1])


def row_scores(row: dict) -> list[float] | None:
    return row.get("pred_confs") if "pred_confs" in row else row.get("pred_scores")


def gt_for_row(row: dict, external: bool) -> tuple[list[tuple[float, ...]], list[str]]:
    if external:
        return [tuple(g["box"]) for g in row["gt_heads"]], [g["state"] for g in row["gt_heads"]]
    gt_dec = associate_v1(row["gt_boxes"], row["gt_classes"])
    return [d.person for d in gt_dec], [d.status for d in gt_dec]


def run_policy_on_row(row: dict, policy: str, tau: float, tau_evid: float = 0.25):
    scores = row_scores(row)
    if policy == "v1":
        boxes, classes = filter_detections(row["pred_boxes"], row["pred_classes"], scores, min_conf=tau)
        return associate_v1(boxes, classes)
    if policy == "hungarian":
        boxes, classes = filter_detections(row["pred_boxes"], row["pred_classes"], scores, min_conf=tau)
        return associate_hungarian(boxes, classes)
    if policy == "v1_defer":
        return associate_v1_defer(row["pred_boxes"], row["pred_classes"], scores, defer_tau=tau, min_conf=tau_evid)
    v2_mode = {"v2": "sym", "v2_asym": "asym", "v2_hyst": "hyst"}[policy]
    return associate_v2(
        row["pred_boxes"], row["pred_classes"], scores,
        mode=v2_mode, tau_obj=tau, tau_evid_lo=tau_evid, tau_evid_hi=tau,
    )


def evaluate_policy(rows: list[dict], policy: str, tau: float, external: bool, tau_evid: float = 0.25) -> dict:
    c = Counter()
    reason_tot = Counter()
    reason_viol = Counter()
    for row in rows:
        decs = run_policy_on_row(row, policy, tau, tau_evid)
        gt_boxes, gt_states = gt_for_row(row, external)
        eval_boxes = (
            [d.head if d.head is not None else upper_central_proxy(d.person) for d in decs]
            if external
            else [d.person for d in decs]
        )
        matches, miss, extra = match_boxes(gt_boxes, eval_boxes, 0.50)
        inv = {pi: gi for gi, pi in matches}
        pair_c = Counter((gt_states[gi], decs[pi].status) for gi, pi in matches if gt_states[gi] != "unknown")
        tp = pair_c["violation", "violation"]
        tn = pair_c["compliant", "compliant"]
        fp = pair_c["compliant", "violation"]
        fn = pair_c["violation", "compliant"]
        fp_extra = sum(decs[pi].status == "violation" for pi in extra)
        efp = fp + fp_extra
        m_cnt = sum(gt_states[gi] == "violation" for gi in miss)
        u_cnt = pair_c["violation", "unknown"]
        efn = m_cnt + u_cnt + fn
        c["N"] += len(gt_states)
        c["N_pos"] += gt_states.count("violation")
        c["M_known"] += sum(gt_states[gi] != "unknown" for gi, _ in matches)
        c["TP"] += tp; c["TN"] += tn; c["FP_m"] += fp; c["FP_x"] += fp_extra
        c["FP"] += efp; c["FN"] += efn; c["J"] += sum(d.status == "unknown" for d in decs)
        c["M"] += m_cnt; c["U"] += u_cnt; c["C"] += fn
        for pi, d in enumerate(decs):
            if d.status == "unknown":
                reason_tot[d.reason] += 1
                if pi in inv and gt_states[inv[pi]] == "violation":
                    reason_viol[d.reason] += 1

    N, Np = c["N"], c["N_pos"]
    tp, tn, fp, fn, efp, efn, J = c["TP"], c["TN"], c["FP_m"], c["C"], c["FP"], c["FN"], c["J"]
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    cov = (tp + tn + fp + fn) / c["M_known"] if c["M_known"] > 0 else 0.0
    triage = {
        k: {
            "total": reason_tot[k],
            "gt_viol": reason_viol[k],
            "yield_pct": round(100.0 * reason_viol[k] / reason_tot[k], 1) if reason_tot[k] else 0.0,
        }
        for k in sorted(reason_tot)
    }
    return {
        "policy": policy, "tau": round(tau, 2), "tau_evid": round(tau_evid, 2),
        "TP": tp, "FP": efp, "J": J,
        "F": round(100.0 * efp / N, 2), "Q": round(100.0 * J / N, 2),
        "R": round(100.0 * tp / Np, 2),
        "P": round(tp / (tp + efp), 4) if (tp + efp) else 0.0,
        "F1": round(2 * tp / (2 * tp + efp + efn), 4) if (2 * tp + efp + efn) else 0.0,
        "Cov": round(cov, 4),
        "MCC": round(mcc, 4), "M": c["M"], "U": c["U"], "C": c["C"],
        "triage": triage,
    }


def trace_pair(rows: list[dict], pol_a: str, tau_a: float, pol_b: str, tau_b: float, external: bool) -> dict:
    mat = Counter()
    for row in rows:
        gt_boxes, gt_states = gt_for_row(row, external)
        da = run_policy_on_row(row, pol_a, tau_a)
        db = run_policy_on_row(row, pol_b, tau_b)
        mat += accumulate_transitions(
            positive_outcomes(gt_boxes, gt_states, da, external),
            positive_outcomes(gt_boxes, gt_states, db, external),
        )
    states = ("A", "U", "C", "M")
    return {a: {b: mat[(a, b)] for b in states} for a in states}


def bench_cpu_us(rows: list[dict], tau: float = 0.50, repeats: int = 5) -> dict:
    buckets: dict[str, list[float]] = {"all": [], "0": [], "1": [], "2-3": [], "4-6": [], "7+": []}
    prepped = [(r["pred_boxes"], r["pred_classes"], row_scores(r)) for r in rows]
    for boxes, classes, scores in prepped:
        n_p = sum(1 for c, s in zip(classes, scores or [1.0] * len(classes)) if int(c) == 0 and float(s) >= tau)
        bname = "0" if n_p == 0 else "1" if n_p == 1 else "2-3" if n_p <= 3 else "4-6" if n_p <= 6 else "7+"
        t0 = time.perf_counter_ns()
        for _ in range(repeats):
            associate_v2(boxes, classes, scores, mode="hyst", tau_obj=tau, tau_evid_lo=0.25, tau_evid_hi=tau)
        us = (time.perf_counter_ns() - t0) / (1000.0 * repeats)
        buckets["all"].append(us)
        buckets[bname].append(us)
    out = {}
    for k, vals in buckets.items():
        if not vals:
            continue
        sv = sorted(vals)
        p95 = sv[min(len(sv) - 1, int(0.95 * len(sv)))]
        out[k] = {"n": len(vals), "mean_us": round(statistics.mean(vals), 2), "p95_us": round(p95, 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce JRTIP Table 1 policies, association tracing, asymmetric screening, and triage.")
    ap.add_argument("--cache", required=True, type=Path, help="Path to frozen JSONL prediction cache")
    ap.add_argument("--external", action="store_true", help="Use Hard Hats head-level external protocol")
    ap.add_argument("--mode", choices=["eval", "table1", "trace", "sweep", "bench"], default="eval")
    ap.add_argument("--policy", choices=["v1", "v1_defer", "hungarian", "v2", "v2_asym", "v2_hyst"], default="v2")
    ap.add_argument("--tau", type=float, default=0.50)
    ap.add_argument("--tau-evid", type=float, default=0.25)
    args = ap.parse_args()

    rows = load_cache(args.cache)
    if args.mode == "eval":
        print(json.dumps(evaluate_policy(rows, args.policy, args.tau, args.external, args.tau_evid), indent=2))
    elif args.mode == "table1":
        specs = [
            ("v1", "v1", 0.25),
            ("Hungarian", "hungarian", 0.25),
            ("v2", "v2", 0.25),
            ("v2 + screen", "v2", 0.50),
            ("Hungarian + screen", "hungarian", 0.50),
            ("v1 + defer (0.50)", "v1_defer", 0.50),
        ]
        out = []
        for label, pol_name, t in specs:
            res = evaluate_policy(rows, pol_name, t, args.external, args.tau_evid)
            out.append({"label": label, **{k: res[k] for k in ("TP", "FP", "J", "F", "Q", "R", "P", "F1", "Cov", "MCC")}})
        print(json.dumps(out, indent=2))
    elif args.mode == "trace":
        pol_a = "v1" if args.external else "v2"
        print(json.dumps(trace_pair(rows, pol_a, 0.25, "v2", 0.50, args.external), indent=2))
    elif args.mode == "sweep":
        taus = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
        print(json.dumps([evaluate_policy(rows, args.policy, t, args.external, args.tau_evid) for t in taus], indent=2))
    elif args.mode == "bench":
        print(json.dumps(bench_cpu_us(rows, tau=args.tau), indent=2))


if __name__ == "__main__":
    main()
