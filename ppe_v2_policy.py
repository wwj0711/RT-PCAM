"""Standalone, dependency-free implementation of Algorithm 1 (v2), permissive v1,
confidence-deferred v1 (v1 + defer), maximum-weight Hungarian assignment,
evidence-asymmetric screening (v2+asym), three-state evidence hysteresis (v2+hyst),
conflict-typed queue provenance/priority ranking, and deterministic evaluation tracing.

Paper: "RT-PCAM: selective wearer association for real-time safety helmet monitoring"
Target journal: Journal of Real-Time Image Processing (Springer Nature)
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Sequence

CLS_PERSON = 0
CLS_HEAD = 1
CLS_HELMET = 2
CLS_VEST = 3

DEFAULT_HELMET_IOU = 0.30
DEFAULT_HELMET_COVER = 0.50

# Structural conflict review priority (lower number = higher review urgency; 0 = decided)
CONFLICT_PRIORITY = {
    "multi_head": 1,
    "shared_head": 2,
    "weak_helmet": 3,
    "shared_helmet": 4,
    "no_head": 5,
    "low_pair_conf": 5,
    "alert": 0,
    "compliant": 0,
}

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class PersonDecision:
    person_idx: int
    person: Box
    head: Box | None
    status: str           # "violation" | "compliant" | "unknown"
    reason: str = ""      # "alert" | "compliant" | "multi_head" | "shared_head" | "weak_helmet" | "shared_helmet" | "no_head"
    priority: int = 0     # 1..5 for unknown queue triage; 0 for decided


def _area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0.0 else 0.0


def cover_ratio(inner: Sequence[float], outer: Sequence[float]) -> float:
    area = _area(inner)
    if area <= 0.0:
        return 0.0
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area


def head_in_person(head: Sequence[float], person: Sequence[float]) -> bool:
    cx = 0.5 * (head[0] + head[2])
    cy = 0.5 * (head[1] + head[3])
    return person[0] <= cx <= person[2] and person[1] <= cy <= person[3]


def helmet_eligible(
    head: Sequence[float],
    helmet: Sequence[float],
    helmet_iou: float = DEFAULT_HELMET_IOU,
    helmet_cover: float = DEFAULT_HELMET_COVER,
) -> bool:
    return box_iou(head, helmet) >= helmet_iou or cover_ratio(head, helmet) >= helmet_cover


def upper_central_proxy(person: Sequence[float]) -> Box:
    """Upper-central 80% width x 25% height proxy region r(p) for head-based external matching."""
    w = person[2] - person[0]
    h = person[3] - person[1]
    return (person[0] + 0.1 * w, person[1], person[0] + 0.9 * w, person[1] + 0.25 * h)


def filter_detections(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[int],
    scores: Sequence[float] | None,
    min_conf: float = 0.25,
) -> tuple[list[Box], list[int]]:
    if scores is None or min_conf <= 0.0:
        return [tuple(map(float, b)) for b in boxes], [int(c) for c in classes]
    out_b: list[Box] = []
    out_c: list[int] = []
    for b, c, s in zip(boxes, classes, scores):
        if float(s) >= min_conf:
            out_b.append(tuple(map(float, b)))
            out_c.append(int(c))
    return out_b, out_c


def associate_v1(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[int],
    helmet_iou: float = DEFAULT_HELMET_IOU,
    helmet_cover: float = DEFAULT_HELMET_COVER,
) -> list[PersonDecision]:
    """Permissive greedy wearer-helmet association (v1)."""
    persons = [tuple(map(float, b)) for b, c in zip(boxes, classes) if int(c) == CLS_PERSON]
    heads = [tuple(map(float, b)) for b, c in zip(boxes, classes) if int(c) == CLS_HEAD]
    helmets = [tuple(map(float, b)) for b, c in zip(boxes, classes) if int(c) == CLS_HELMET]

    used_heads: set[int] = set()
    out: list[PersonDecision] = []
    for pi, p in enumerate(persons):
        cands = [hi for hi, h in enumerate(heads) if hi not in used_heads and head_in_person(h, p)]
        if not cands:
            out.append(PersonDecision(pi, p, None, "unknown", "no_head", CONFLICT_PRIORITY["no_head"]))
            continue
        hi = max(cands, key=lambda idx: (_area(heads[idx]), -idx))
        used_heads.add(hi)
        h = heads[hi]
        has_h = any(helmet_eligible(h, k, helmet_iou, helmet_cover) for k in helmets)
        st = "compliant" if has_h else "violation"
        rsn = "compliant" if has_h else "alert"
        out.append(PersonDecision(pi, p, h, st, rsn, 0))
    return out


def associate_v1_defer(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[int],
    scores: Sequence[float] | None = None,
    *,
    defer_tau: float = 0.50,
    min_conf: float = 0.25,
    helmet_iou: float = DEFAULT_HELMET_IOU,
    helmet_cover: float = DEFAULT_HELMET_COVER,
) -> list[PersonDecision]:
    """Permissive association (v1) preserving links down to min_conf while deferring
    decided pairs when min(score(person), score(head)) < defer_tau (Table 1 control).
    """
    if scores is None:
        scores = [1.0] * len(boxes)
    fb: list[Box] = []
    fc: list[int] = []
    fs: list[float] = []
    for b, c, s in zip(boxes, classes, scores):
        if float(s) >= min_conf:
            fb.append(tuple(map(float, b)))
            fc.append(int(c))
            fs.append(float(s))
    base = associate_v1(fb, fc, helmet_iou=helmet_iou, helmet_cover=helmet_cover)
    p_scores = [s for c, s in zip(fc, fs) if c == CLS_PERSON]
    h_pairs = [(b, s) for b, c, s in zip(fb, fc, fs) if c == CLS_HEAD]
    out: list[PersonDecision] = []
    for pi, d in enumerate(base):
        if d.status != "unknown" and d.head is not None:
            hc = max((s for hb, s in h_pairs if hb == d.head), default=1.0)
            if min(p_scores[pi], hc) < defer_tau:
                out.append(PersonDecision(d.person_idx, d.person, d.head, "unknown", "low_pair_conf", CONFLICT_PRIORITY["low_pair_conf"]))
                continue
        out.append(d)
    return out


def hungarian_max_weight(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Dependency-free Kuhn-Munkres maximum-weight rectangular bipartite matching (positive edges only)."""
    n_rows = len(weights)
    if n_rows == 0:
        return []
    n_cols = len(weights[0])
    if n_cols == 0:
        return []
    mat = [list(map(float, row)) for row in weights]
    transposed = False
    if n_rows > n_cols:
        mat = [[mat[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    big = 1e6
    cost = [[-w if w > 0.0 else big for w in row] for row in mat]
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = p[j] - 1, j - 1
            if mat[r][c] > 0.0:
                pairs.append((c, r) if transposed else (r, c))
    return pairs


def associate_hungarian(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[int],
    helmet_iou: float = DEFAULT_HELMET_IOU,
    helmet_cover: float = DEFAULT_HELMET_COVER,
    eps: float = 1e-3,
) -> list[PersonDecision]:
    """Two-stage maximum-weight bipartite assignment defined in Eq. (2) (Table 1 baseline)."""
    persons = [tuple(map(float, b)) for b, c in zip(boxes, classes) if int(c) == CLS_PERSON]
    heads = [tuple(map(float, b)) for b, c in zip(boxes, classes) if int(c) == CLS_HEAD]
    helmets = [tuple(map(float, b)) for b, c in zip(boxes, classes) if int(c) == CLS_HELMET]

    assigned_head: list[Box | None] = [None] * len(persons)
    if persons and heads:
        r_boxes = [upper_central_proxy(p) for p in persons]
        w_ph = [
            [
                eps + box_iou(h, r_boxes[pi]) + 0.5 * cover_ratio(h, r_boxes[pi])
                if head_in_person(h, p) else 0.0
                for h in heads
            ]
            for pi, p in enumerate(persons)
        ]
        for pi, hi in hungarian_max_weight(w_ph):
            assigned_head[pi] = heads[hi]

    has_helmet = [False] * len(persons)
    matched_pis = [pi for pi, h in enumerate(assigned_head) if h is not None]
    if matched_pis and helmets:
        w_hk = [
            [
                eps + max(box_iou(assigned_head[pi], k), cover_ratio(assigned_head[pi], k))  # type: ignore[arg-type]
                if helmet_eligible(assigned_head[pi], k, helmet_iou, helmet_cover) else 0.0  # type: ignore[arg-type]
                for k in helmets
            ]
            for pi in matched_pis
        ]
        for r_i, _ki in hungarian_max_weight(w_hk):
            has_helmet[matched_pis[r_i]] = True

    out: list[PersonDecision] = []
    for pi, p in enumerate(persons):
        h = assigned_head[pi]
        if h is None:
            out.append(PersonDecision(pi, p, None, "unknown", "no_head", CONFLICT_PRIORITY["no_head"]))
        elif has_helmet[pi]:
            out.append(PersonDecision(pi, p, h, "compliant", "compliant", 0))
        else:
            out.append(PersonDecision(pi, p, h, "violation", "alert", 0))
    return out


def associate_v2(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[int],
    scores: Sequence[float] | None = None,
    *,
    mode: str = "sym",          # "sym" | "asym" | "hyst"
    tau_obj: float = 0.25,
    tau_evid_lo: float = 0.25,
    tau_evid_hi: float | None = None,
    helmet_iou: float = DEFAULT_HELMET_IOU,
    helmet_cover: float = DEFAULT_HELMET_COVER,
    queue=None,
    frame_id: str | int = 0,
) -> list[PersonDecision]:
    """Conservative three-state association (Algorithm 1) with optional evidence-asymmetric
    screening (mode='asym'), three-state hysteresis (mode='hyst'), and conflict-typed queue tags.
    """
    tau_hi = tau_obj if tau_evid_hi is None else tau_evid_hi
    if scores is None:
        scores = [1.0] * len(boxes)

    persons: list[Box] = []
    heads: list[Box] = []
    helmets: list[Box] = []
    helmet_scores: list[float] = []

    for b, c, s in zip(boxes, classes, scores):
        ci = int(c)
        sf = float(s)
        bt = tuple(map(float, b))
        if ci == CLS_PERSON and sf >= tau_obj:
            persons.append(bt)
        elif ci == CLS_HEAD and sf >= tau_obj:
            heads.append(bt)
        elif ci == CLS_HELMET:
            if (mode == "sym" and sf >= tau_obj) or (mode in ("asym", "hyst") and sf >= tau_evid_lo):
                helmets.append(bt)
                helmet_scores.append(sf)

    p_to_h = [[] for _ in persons]
    h_to_p = [[] for _ in heads]
    for pi, p in enumerate(persons):
        for hi, h in enumerate(heads):
            if head_in_person(h, p):
                p_to_h[pi].append(hi)
                h_to_p[hi].append(pi)

    h_to_k = [[] for _ in heads]
    k_to_h = [[] for _ in helmets]
    for hi, h in enumerate(heads):
        for ki, k in enumerate(helmets):
            if helmet_eligible(h, k, helmet_iou, helmet_cover):
                h_to_k[hi].append(ki)
                k_to_h[ki].append(hi)

    out: list[PersonDecision] = []
    for pi, p in enumerate(persons):
        assigned_head: Box | None = None
        cands = p_to_h[pi]
        if len(cands) == 0:
            status, reason = "unknown", "no_head"
        elif len(cands) > 1:
            status, reason = "unknown", "multi_head"
        else:
            hi = cands[0]
            if len(h_to_p[hi]) > 1:
                status, reason = "unknown", "shared_head"
            else:
                assigned_head = heads[hi]
                ks = h_to_k[hi]
                if not ks:
                    status, reason = "violation", "alert"
                elif mode in ("sym", "asym"):
                    if any(len(k_to_h[ki]) == 1 for ki in ks):
                        status, reason = "compliant", "compliant"
                    else:
                        status, reason = "unknown", "shared_helmet"
                else:  # hyst
                    strong_ks = [ki for ki in ks if helmet_scores[ki] >= tau_hi]
                    if any(len(k_to_h[ki]) == 1 for ki in strong_ks):
                        status, reason = "compliant", "compliant"
                    elif strong_ks:
                        status, reason = "unknown", "shared_helmet"
                    else:
                        status, reason = "unknown", "weak_helmet"
        prio = CONFLICT_PRIORITY.get(reason, 5)
        if status == "unknown" and queue is not None:
            queue.put_nowait((prio, frame_id, pi, p, reason))
        out.append(PersonDecision(pi, p, assigned_head, status, reason, prio))
    return out


def match_boxes(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    thr: float = 0.50,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Deterministic maximum-cardinality bipartite matching (IoU >= thr)."""
    gkey = lambda i: tuple(gt_boxes[i])
    pkey = lambda i: tuple(pred_boxes[i])
    adj = {}
    for gi, g in enumerate(gt_boxes):
        scored = [(box_iou(g, p), pi) for pi, p in enumerate(pred_boxes)]
        adj[gi] = [
            pi for score, pi in sorted(scored, key=lambda pair: (-pair[0], pkey(pair[1])))
            if score >= thr
        ]
    g_to_p: dict[int, int] = {}
    p_to_g: dict[int, int] = {}
    for start in sorted(range(len(gt_boxes)), key=gkey):
        q, seen_g, parent_p = deque([start]), {start}, {}
        end = None
        while q and end is None:
            gi = q.popleft()
            for pi in adj[gi]:
                if pi in parent_p:
                    continue
                parent_p[pi] = gi
                if pi not in p_to_g:
                    end = pi
                    break
                nxt = p_to_g[pi]
                if nxt not in seen_g:
                    seen_g.add(nxt)
                    q.append(nxt)
        if end is not None:
            pi = end
            while True:
                gi = parent_p[pi]
                old = g_to_p.get(gi)
                g_to_p[gi], p_to_g[pi] = pi, gi
                if old is None:
                    break
                pi = old
    matches = sorted(g_to_p.items(), key=lambda pair: gkey(pair[0]))
    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in g_to_p]
    unmatched_pred = [i for i in range(len(pred_boxes)) if i not in p_to_g]
    return matches, unmatched_gt, unmatched_pred


def positive_outcomes(
    gt_boxes: Sequence[Sequence[float]],
    gt_states: Sequence[str],
    decisions: Sequence[PersonDecision],
    external_head_unit: bool = False,
) -> dict[int, str]:
    """Map each positive reference index to {A, U, C, M}."""
    if external_head_unit:
        eval_boxes = [
            d.head if d.head is not None else upper_central_proxy(d.person)
            for d in decisions
        ]
    else:
        eval_boxes = [d.person for d in decisions]
    matches, _, _ = match_boxes(gt_boxes, eval_boxes, 0.50)
    matched_map = dict(matches)
    code = {"violation": "A", "unknown": "U", "compliant": "C"}
    out: dict[int, str] = {}
    for gi, st in enumerate(gt_states):
        if st != "violation":
            continue
        if gi not in matched_map:
            out[gi] = "M"
        else:
            out[gi] = code[decisions[matched_map[gi]].status]
    return out


def accumulate_transitions(
    outcomes_a: dict[int, str],
    outcomes_b: dict[int, str],
) -> Counter:
    """Count exact (state_a, state_b) transitions across identical positive reference indices."""
    assert set(outcomes_a.keys()) == set(outcomes_b.keys())
    return Counter((outcomes_a[k], outcomes_b[k]) for k in outcomes_a)


def face_score_in_head(
    kpts: Sequence[Sequence[float]],
    head: Sequence[float],
    kpt_conf: float = 0.45,
) -> float:
    """Confidence-weighted fraction of visible facial keypoints (indices 0..4) inside unexpanded head box."""
    hx1, hy1, hx2, hy2 = head[0], head[1], head[2], head[3]
    vis = [float(c) for (x, y, c) in kpts[:5] if float(c) >= kpt_conf]
    if not vis:
        return 0.0
    inside = [
        float(c) for (x, y, c) in kpts[:5]
        if float(c) >= kpt_conf and (hx1 <= float(x) <= hx2 and hy1 <= float(y) <= hy2)
    ]
    return sum(inside) / sum(vis)


def associate_v2_with_pose(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[int],
    scores: Sequence[float] | None = None,
    pose_dets: Sequence[dict] | None = None,
    *,
    mode: str = "hyst",
    tau_obj: float = 0.50,
    tau_evid_lo: float = 0.25,
    pose_iou_thr: float = 0.55,
    kpt_conf: float = 0.45,
    margin: float = 0.10,
    helmet_iou: float = DEFAULT_HELMET_IOU,
    helmet_cover: float = DEFAULT_HELMET_COVER,
) -> list[PersonDecision]:
    """Algorithm 1 (v2) extended with gated anatomical facial-keypoint disambiguation (Section 3.2)."""
    if scores is None:
        scores = [1.0] * len(boxes)

    persons, heads, helmets, helmet_scores = [], [], [], []
    for b, c, s in zip(boxes, classes, scores):
        ci, sf, bt = int(c), float(s), tuple(map(float, b))
        if ci == CLS_PERSON and sf >= tau_obj:
            persons.append(bt)
        elif ci == CLS_HEAD and sf >= tau_obj:
            heads.append(bt)
        elif ci == CLS_HELMET:
            if (mode == "sym" and sf >= tau_obj) or (mode in ("asym", "hyst") and sf >= tau_evid_lo):
                helmets.append(bt)
                helmet_scores.append(sf)

    p_to_h = [[] for _ in persons]
    h_to_p = [[] for _ in heads]
    for pi, p in enumerate(persons):
        for hi, h in enumerate(heads):
            if head_in_person(h, p):
                p_to_h[pi].append(hi)
                h_to_p[hi].append(pi)

    h_to_k = [[] for _ in heads]
    k_to_h = [[] for _ in helmets]
    for hi, h in enumerate(heads):
        for ki, k in enumerate(helmets):
            if helmet_eligible(h, k, helmet_iou, helmet_cover):
                h_to_k[hi].append(ki)
                k_to_h[ki].append(hi)

    p_pose: dict[int, Sequence[Sequence[float]]] = {}
    if pose_dets:
        pose_boxes = [tuple(map(float, pd["box"])) for pd in pose_dets]
        matched_pairs, _, _ = match_boxes(persons, pose_boxes, thr=pose_iou_thr)
        for pi, pdi in matched_pairs:
            p_pose[pi] = pose_dets[pdi]["kpts"]

    resolved_shared: dict[int, int] = {}
    for hi, claimants in enumerate(h_to_p):
        if len(claimants) > 1 and p_pose and all(pi in p_pose for pi in claimants):
            sc = sorted(
                [(face_score_in_head(p_pose[pi], heads[hi], kpt_conf), pi) for pi in claimants],
                key=lambda x: -x[0],
            )
            if sc[0][0] >= 0.50 and (sc[0][0] - sc[1][0]) >= margin:
                winner = sc[0][1]
                if len(p_to_h[winner]) == 1:
                    resolved_shared[winner] = hi

    def decide_helmet(hi: int) -> tuple[str, str]:
        ks = h_to_k[hi]
        if not ks:
            return "violation", "alert"
        if mode in ("sym", "asym"):
            return ("compliant", "compliant") if any(len(k_to_h[ki]) == 1 for ki in ks) else ("unknown", "shared_helmet")
        strong = [ki for ki in ks if helmet_scores[ki] >= tau_obj]
        if any(len(k_to_h[ki]) == 1 for ki in strong):
            return "compliant", "compliant"
        if strong:
            return "unknown", "shared_helmet"
        return "unknown", "weak_helmet"

    out: list[PersonDecision] = []
    for pi, p in enumerate(persons):
        cands = p_to_h[pi]
        assigned_head = None
        if len(cands) == 0:
            status, reason = "unknown", "no_head"
        elif len(cands) > 1:
            chosen_hi = None
            if pi in p_pose:
                sc = sorted(
                    [(face_score_in_head(p_pose[pi], heads[hi], kpt_conf), hi) for hi in cands],
                    key=lambda x: -x[0],
                )
                if sc[0][0] >= 0.50 and (sc[0][0] - sc[1][0]) >= margin:
                    cand_hi = sc[0][1]
                    rivals = [opi for opi in h_to_p[cand_hi] if opi != pi]
                    if not rivals:
                        chosen_hi = cand_hi
                    elif all(opi in p_pose for opi in rivals):
                        rival_max = max(face_score_in_head(p_pose[opi], heads[cand_hi], kpt_conf) for opi in rivals)
                        if (sc[0][0] - rival_max) >= margin:
                            chosen_hi = cand_hi
            if chosen_hi is not None:
                assigned_head = heads[chosen_hi]
                status, reason = decide_helmet(chosen_hi)
            else:
                status, reason = "unknown", "multi_head"
        else:
            hi = cands[0]
            if len(h_to_p[hi]) > 1:
                if resolved_shared.get(pi) == hi:
                    assigned_head = heads[hi]
                    status, reason = decide_helmet(hi)
                else:
                    status, reason = "unknown", "shared_head"
            else:
                assigned_head = heads[hi]
                status, reason = decide_helmet(hi)
        out.append(PersonDecision(pi, p, assigned_head, status, reason, CONFLICT_PRIORITY.get(reason, 5)))
    return out


class CausalTrackletConfirmer:
    """Strictly causal (zero future lookahead) online tracklet confirmer (Section 3.2)."""

    def __init__(self, window: int = 7, min_agree: int = 2, match_iou: float = 0.35, max_age: int = 10):
        self.window = window
        self.min_agree = min_agree
        self.match_iou = match_iou
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, dict] = {}

    def step(self, frame_idx: int, decisions: Sequence[PersonDecision]) -> list[tuple[int, PersonDecision, bool]]:
        """Return list of (track_id, confirmed_decision, resolved_by_temporal)."""
        stale = [tid for tid, t in self.tracks.items() if frame_idx - t["last_frame"] > self.max_age]
        for tid in stale:
            del self.tracks[tid]

        active_tids = list(self.tracks.keys())
        t_boxes = [self.tracks[tid]["box"] for tid in active_tids]
        d_boxes = [d.person for d in decisions]
        pairs, _, unmatched_d = (
            match_boxes(t_boxes, d_boxes, thr=self.match_iou)
            if active_tids and d_boxes
            else ([], [], list(range(len(d_boxes))))
        )
        det_to_tid = {di: active_tids[ti] for ti, di in pairs}
        for di in unmatched_d:
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"box": d_boxes[di], "last_frame": frame_idx, "hist": deque(maxlen=self.window)}
            det_to_tid[di] = tid

        out: list[tuple[int, PersonDecision, bool]] = []
        for di, d in enumerate(decisions):
            tid = det_to_tid[di]
            tr = self.tracks[tid]
            tr["box"] = d.person
            tr["last_frame"] = frame_idx
            resolved = False
            final_dec = d
            if d.status == "unknown":
                recent = [st for (fidx, st) in tr["hist"] if (frame_idx - fidx) <= self.window]
                n_v = sum(st == "violation" for st in recent)
                n_c = sum(st == "compliant" for st in recent)
                if n_v >= self.min_agree and n_c == 0:
                    final_dec = PersonDecision(d.person_idx, d.person, d.head, "violation", f"temporal_{d.reason}", 0)
                    resolved = True
                elif n_c >= self.min_agree and n_v == 0:
                    final_dec = PersonDecision(d.person_idx, d.person, d.head, "compliant", f"temporal_{d.reason}", 0)
                    resolved = True
            else:
                tr["hist"].append((frame_idx, d.status))
            out.append((tid, final_dec, resolved))
        return out
