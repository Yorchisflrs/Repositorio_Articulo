"""Check XGBoost area recalibration on clusters absent from both fitting stages."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CFG, FEATURES, MET_DIR, N_BOOT, PROC_DIR, SEED, TRAIN_YEARS
from src.evaluation.metrics import citl
from src.modeling.models import fit_model, predict
from src.validation.bootstrap import replicate_weights


def interval(values, prefix):
    lo, hi = np.percentile(values[1:], [2.5, 97.5])
    return {prefix: float(values[0]), prefix + "_lo": float(lo), prefix + "_hi": float(hi)}


def area_citl(records, rural, positions, factors):
    area = records.loc[records.rural == rural]
    columns = area.conglome.map(positions)
    if columns.isna().any() or area.y.nunique() != 2:
        raise ValueError("The area requires mapped survey clusters and both outcome classes.")
    columns = columns.to_numpy(dtype=int)
    y, p, w = (area[k].to_numpy() for k in ("y", "prediction", "factora07"))
    return np.concatenate([
        citl(y, p, factors[i:i + 64, columns] * w[None, :])
        for i in range(0, len(factors), 64)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROC_DIR)
    args = parser.parse_args()
    data = pd.read_parquet(args.processed / "analytic.parquet")
    design = pd.read_parquet(args.processed / "survey_design_frame.parquet")
    design["conglome"] = design.conglome.astype(str).str.strip()
    rules = CFG["revision"]
    fit_years, test_years = rules["update_fit_years"], rules["update_eval_years"]
    train = data[data.year.isin(TRAIN_YEARS)]
    frozen_clusters = set(train.conglome)
    series = data[data.year.isin(fit_years + test_years) & ~data.conglome.isin(frozen_clusters)].copy()
    hp = json.loads((MET_DIR / "hyperparameters.json").read_text(encoding="utf-8"))["XGB_uw"]["final"]
    model = fit_model("XGB", hp, train[FEATURES], train.y)
    series["prediction"] = predict(model, series[FEATURES])
    calibration = series[series.year.isin(fit_years)]
    evaluation = series[series.year.isin(test_years)]
    overlaps = evaluation.conglome.isin(set(calibration.conglome))
    held_out = evaluation[~overlaps]
    assert set(held_out.conglome).isdisjoint(set(calibration.conglome) | frozen_clusters)

    frame = design[design.year.isin(fit_years + test_years)]
    frame = frame.sort_values(["year", "conglome"]).drop_duplicates("conglome")
    positions = pd.Series(np.arange(len(frame)), index=frame.conglome)
    factors = replicate_weights(np.ones(len(frame)), frame.estrato, frame.conglome, N_BOOT, SEED + 2200)

    def gap(records):
        return area_citl(records, 1, positions, factors) - area_citl(records, 0, positions, factors)

    # A separate logit offset for each area shifts its CITL by precisely that offset.
    # Refit both offsets on the calibration years in each shared cluster replicate.
    calibration_gap = gap(calibration)
    raw_gap = gap(held_out)
    updated_gap = raw_gap - calibration_gap
    full_gap = gap(series)
    summary = {
        "model": "XGB",
        "total_evaluation_n": len(evaluation),
        "overlap_n": int(overlaps.sum()),
        "overlap_weight_share": float(evaluation.factora07[overlaps].sum() / evaluation.factora07.sum()),
        "held_out_n": len(held_out),
        "held_out_cases": int(held_out.y.sum()),
        "held_out_rural_cases": int(held_out.loc[held_out.rural == 1, "y"].sum()),
        "held_out_urban_cases": int(held_out.loc[held_out.rural == 0, "y"].sum()),
        **interval(full_gap, "pooled_unseen_gap"),
        **interval(raw_gap, "held_out_frozen_gap"),
        **interval(updated_gap, "held_out_updated_gap"),
    }
    out = ROOT / "results" / "iciccds2027"
    pd.DataFrame([summary]).to_csv(out / "calibrator_overlap.csv", index=False)
    provenance = {"calibration_years": fit_years, "evaluation_years": test_years,
                  "training_years": TRAIN_YEARS, "seed": SEED + 2200, "replicates": N_BOOT,
                  "bootstrap": "Shared pooled cluster draws by first-appearance ESTRATO. XGB fixed, area intercepts refitted per draw."}
    (out / "calibrator_overlap_run.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
