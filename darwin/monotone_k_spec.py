import json
import os
import subprocess
from typing import List


def _sanitize_clauses(raw_clauses, n: int) -> List[List[int]]:
    clauses: List[List[int]] = []
    if not isinstance(raw_clauses, (list, tuple)):
        return clauses
    for clause in raw_clauses:
        if isinstance(clause, int):
            clause = [clause]
        if not isinstance(clause, (list, tuple)):
            continue
        cleaned: List[int] = []
        ok = True
        for idx in clause:
            if not isinstance(idx, int):
                ok = False
                break
            if idx < 0 or idx >= n:
                ok = False
                break
            cleaned.append(idx)
        if not ok:
            continue
        clauses.append(sorted(set(cleaned)))
    return clauses


def _prune_clauses(clauses: List[List[int]], max_clauses: int = 6) -> List[List[int]]:
    if not clauses:
        return []
    for clause in clauses:
        if len(clause) == 0:
            return [[]]

    seen = set()
    unique: List[List[int]] = []
    for clause in clauses:
        key = tuple(clause)
        if key in seen:
            continue
        seen.add(key)
        unique.append(list(clause))

    unique.sort(key=lambda c: (len(c), c))
    pruned: List[List[int]] = []
    for clause in unique:
        clause_set = set(clause)
        if any(clause_set.issuperset(set(prev)) for prev in pruned):
            continue
        pruned.append(clause)

    if len(pruned) > max_clauses:
        pruned = pruned[:max_clauses]

    return pruned


def _union_probability(clauses: List[List[int]]) -> float:
    if not clauses:
        return 0.0
    if any(len(c) == 0 for c in clauses):
        return 1.0

    masks = []
    for clause in clauses:
        mask = 0
        for idx in clause:
            mask |= 1 << idx
        masks.append(mask)

    total = 0.0
    m = len(masks)
    for subset in range(1, 1 << m):
        union_mask = 0
        bits = 0
        for i in range(m):
            if subset & (1 << i):
                union_mask |= masks[i]
                bits += 1
        term = 2.0 ** (-union_mask.bit_count())
        if bits % 2 == 1:
            total += term
        else:
            total -= term
    return max(0.0, min(1.0, total))


def _notify(payload: dict) -> None:
    email = os.environ.get("DARWIN_NOTIFY_EMAIL", "ayush.khaitan@rutgers.edu")
    if not email:
        return
    subject = "Darwin counterexample found"
    body = json.dumps(payload, indent=2)
    try:
        subprocess.run(["/usr/bin/mail", "-s", subject, email], input=body, text=True, check=False)
    except Exception:
        pass


def _record_found(payload: dict) -> None:
    base_path = os.environ.get("BASE_LOG_PATH", ".")
    path = os.path.join(base_path, "found.json")
    try:
        with open(path, "w") as handle:
            json.dump(payload, handle, indent=2)
    except Exception:
        pass
    _notify(payload)


def _index_set(clauses: List[List[int]]) -> set[int]:
    return {idx for clause in clauses for idx in clause}


def propose() -> dict:
    return {
        "n": 50,
        "f": [[0, 1, 2], [2, 3, 4], [4, 5]],
        "g": [[1, 2], [3, 4], [4, 6]],
        "h": [[2, 4], [1, 5], [0, 4]],
    }


def evaluate() -> float:
    cand = propose()
    if not isinstance(cand, dict):
        return 0.0

    n = int(cand.get("n", 0))
    if n <= 0 or n > 256:
        return 0.0

    f_clauses = _prune_clauses(_sanitize_clauses(cand.get("f", []), n))
    g_clauses = _prune_clauses(_sanitize_clauses(cand.get("g", []), n))
    h_clauses = _prune_clauses(_sanitize_clauses(cand.get("h", []), n))

    min_shared = int(os.environ.get("DARWIN_MIN_SHARED", "4"))
    min_pairwise = int(os.environ.get("DARWIN_MIN_PAIRWISE", "1"))
    f_set = _index_set(f_clauses)
    g_set = _index_set(g_clauses)
    h_set = _index_set(h_clauses)
    pairwise_min = min(len(f_set & g_set), len(f_set & h_set), len(g_set & h_set))
    shared = len((f_set & g_set) | (f_set & h_set) | (g_set & h_set))
    if pairwise_min < min_pairwise or shared < min_shared:
        return -1.0

    e_f = _union_probability(f_clauses)
    e_g = _union_probability(g_clauses)
    e_h = _union_probability(h_clauses)

    e_f_or_g = _union_probability(f_clauses + g_clauses)
    e_f_or_h = _union_probability(f_clauses + h_clauses)
    e_g_or_h = _union_probability(g_clauses + h_clauses)
    e_f_or_g_or_h = _union_probability(f_clauses + g_clauses + h_clauses)

    e_fg = e_f + e_g - e_f_or_g
    e_fh = e_f + e_h - e_f_or_h
    e_gh = e_g + e_h - e_g_or_h
    e_fgh = e_f_or_g_or_h - e_f - e_g - e_h + e_fg + e_fh + e_gh

    e_fg = max(0.0, min(1.0, e_fg))
    e_fh = max(0.0, min(1.0, e_fh))
    e_gh = max(0.0, min(1.0, e_gh))
    e_fgh = max(0.0, min(1.0, e_fgh))

    k_val = (
        2.0 * e_fgh
        - e_fg * e_h
        - e_fh * e_g
        - e_gh * e_f
        + e_f * e_g * e_h
    )

    score = -k_val

    if k_val < -0.1:
        _record_found(
            {
                "n": n,
                "f": f_clauses,
                "g": g_clauses,
                "h": h_clauses,
                "k": k_val,
                "score": score,
            }
        )

    return score
