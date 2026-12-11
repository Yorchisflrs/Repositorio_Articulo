"""Survey-weighted screening at a fixed outreach capacity."""
from __future__ import annotations

import numpy as np


def capacity_flags(score: np.ndarray, W: np.ndarray, share: float) -> np.ndarray:
    """Fraction flagged for every record and replicate when `share` of the weighted population is contacted
    in descending order of score; ties at the cut-off are flagged fractionally."""
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    starts = np.r_[0, np.nonzero(np.diff(s))[0] + 1]
    Ws = W[:, order]
    gw = np.add.reduceat(Ws, starts, axis=1)                         # weight of each tie group
    before = np.cumsum(gw, axis=1) - gw
    cap = share * Ws.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.clip((cap - before) / gw, 0.0, 1.0)
    frac = np.nan_to_num(frac)
    sizes = np.diff(np.r_[starts, len(s)])
    F = np.empty_like(Ws)
    F[:, order] = np.repeat(frac, sizes, axis=1)
    return F


def screening(y, area, F, W):
    out = {}
    tp = (W * F * y).sum(1)
    out["recall"] = tp / (W * y).sum(1)
    out["precision"] = tp / (W * F).sum(1)
    out["flagged_share"] = (W * F).sum(1) / W.sum(1)
    for alab in ("Rural", "Urban"):
        a = (area == alab).astype(float)
        out[f"recall_{alab.lower()}"] = (W * F * y * a).sum(1) / (W * y * a).sum(1)
        out[f"precision_{alab.lower()}"] = (W * F * y * a).sum(1) / (W * F * a).sum(1)
        out[f"flags_{alab.lower()}_share"] = (W * F * a).sum(1) / (W * F).sum(1)
        out[f"cases_{alab.lower()}_share"] = (W * y * a).sum(1) / (W * y).sum(1)
    return out
