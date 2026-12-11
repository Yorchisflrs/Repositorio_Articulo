"""Department-crossed sensitivity, not a certified reconstruction of INEI's full design.

Uses the full released roster PSU frame before adolescent/domain restrictions.
No silent singleton collapsing and no overwriting archived result files.
"""
import numpy as np
import pandas as pd
from src.validation.bootstrap import replicate_weights


def normalize_design(df):
    out = df[["year", "conglome", "ubigeo", "estrato"]].copy()
    if out.isna().any().any():
        raise ValueError("Missing sampling identifiers")
    out["dept"] = out.ubigeo.astype(str).str.zfill(6).str[:2]
    out["unit"] = out.dept + "_" + out.conglome.astype(str)
    out["stratum"] = out.dept + "_" + out.estrato.astype(int).astype(str)
    return out


def domain_replicates(df, frame, n_rep=1000, seed=2026):
    """Replicate factors on every sampled PSU, then restrict to domain individuals.

    For pooled years, repeated department/cluster codes share one draw and are
    assigned their earliest observed stratum. This pooling rule is an approximation.
    Singletons stop computation instead of borrowing an unrelated department.
    """
    f = normalize_design(frame).sort_values("year").drop_duplicates("unit")
    d = normalize_design(df)
    if not set(d.unit) <= set(f.unit):
        raise ValueError("Domain contains a PSU absent from the full survey frame")
    counts = f.groupby("stratum").unit.nunique()
    singletons = counts[counts < 2]
    if len(singletons):
        raise ValueError("Unresolved singleton strata in full frame: " + ", ".join(singletons.index))
    factors = replicate_weights(np.ones(len(f)), f.stratum.values, f.unit.values, n_rep, seed)
    pos = pd.Series(np.arange(len(f)), index=f.unit)
    take = d.unit.map(pos).to_numpy(dtype=int)
    w = df.factora07.to_numpy(dtype=float)
    if not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Weights must be finite and positive")
    return factors[:, take] * w[None, :]
