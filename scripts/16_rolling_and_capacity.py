"""Evaluate rolling group-held-out recalibration and current-case screening budgets."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CFG, N_BOOT, PROC_DIR, SEED, TRAIN_YEARS  # noqa: E402
from src.evaluation.metrics import brier, citl_from_logits, expit, logit, summarize, wmean  # noqa: E402
from src.evaluation.screening import capacity_flags, screening  # noqa: E402
from src.validation.bootstrap import replicate_weights  # noqa: E402

RULES = CFG["revision"]
POOL = RULES["pooled_years"]
HISTORY = RULES["rolling_calibration_history"]
N_FOLDS = RULES["rolling_calibration_folds"]
CAPACITIES = sorted({RULES["capacity"], *RULES["outreach_sensitivity"]})
AREAS = {0: "Urban", 1: "Rural"}
SCORES = {"XGB": "p_XGB", "LR": "p_LR", "RF": "p_RF", "Age-grade distortion": "overage"}
OUT = ROOT / "results" / "iciccds2027"
BATCH = 48


def pooled_factors(design, years, seed):
    """Reuse a cluster's weight multiplier across all years, by its first released stratum."""
    frame = design.loc[design.year.isin(years)].sort_values(["year", "conglome"])
    first = frame.drop_duplicates("conglome")
    factors = replicate_weights(np.ones(len(first)), first.estrato, first.conglome, N_BOOT, seed)
    positions = pd.Series(np.arange(len(first)), index=first.conglome)
    return factors, positions


def fold_for_cluster(cluster):
    digest = hashlib.sha256(f"{SEED}:{cluster}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % N_FOLDS


def batches(records, factors, positions):
    columns = records.conglome.map(positions)
    if columns.isna().any():
        raise ValueError("An analysis cluster is missing from the survey frame.")
    columns = columns.to_numpy(dtype=int)
    base = records.factora07.to_numpy(dtype=float)
    for start in range(0, N_BOOT + 1, BATCH):
        yield factors[start:start + BATCH, columns] * base[None, :]


def summarize_batches(chunks):
    return summarize({key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]})


def calibration_partitions(records):
    years = records.year.to_numpy()
    clusters = records.conglome.to_numpy()
    areas = records.rural.to_numpy()
    folds = records.conglome.map({c: fold_for_cluster(c) for c in records.conglome.unique()}).to_numpy()
    visits = np.zeros(len(records), dtype=int)
    y = records.y.to_numpy()
    partitions = []
    for year in POOL:
        history = np.isin(years, range(year - HISTORY, year))
        for fold in range(N_FOLDS):
            for area, name in AREAS.items():
                train = np.flatnonzero(history & (folds != fold) & (areas == area))
                test = np.flatnonzero((years == year) & (folds == fold) & (areas == area))
                if not len(test) or y[train].sum() < RULES["min_events"] or np.unique(y[train]).size != 2:
                    raise ValueError(f"Insufficient data for year {year}, fold {fold}, {name}.")
                if not set(clusters[train]).isdisjoint(clusters[test]):
                    raise ValueError(f"Shared clusters for year {year}, fold {fold}, {name}.")
                visits[test] += 1
                parts = dict(year=year, fold=fold + 1, area=name, fit_years=f"{year-HISTORY}-{year-1}",
                             fit_n=len(train), fit_cases=int(y[train].sum()), test_n=len(test),
                             test_cases=int(y[test].sum()), cluster_overlap=0)
                partitions.append((train, test, parts))
    if not np.array_equal(visits, np.isin(years, POOL).astype(int)):
        raise ValueError("Every eligible test record must receive exactly one out-of-fold update.")
    return partitions


def rolling_recalibration(records, design):
    years = sorted(records.year.unique().tolist())
    factors, positions = pooled_factors(design, years, SEED + 2600)
    y, area = records.y.to_numpy(), records.rural.to_numpy()
    logits = logit(records.p_XGB.to_numpy())
    frozen = expit(logits)
    partitions = calibration_partitions(records)
    annual = {str(year): [year] for year in POOL}
    recent = RULES["update_eval_years"]
    periods = {**annual, f"{POOL[0]}-{POOL[-1]}": POOL, f"{recent[0]}-{recent[-1]}": recent}
    domains = {(label, name): np.flatnonzero(records.year.isin(ys).to_numpy() & (area == code))
               for label, ys in periods.items() for code, name in AREAS.items()}
    area_chunks, gap_chunks = defaultdict(list), defaultdict(list)
    for batch_index, W in enumerate(batches(records, factors, positions)):
        adjusted_logits = np.empty_like(W)
        for train, test, labels in partitions:
            W_fit = W[:, train]
            case_weight = W_fit @ y[train]
            noncase_weight = W_fit.sum(1) - case_weight
            if np.any((case_weight <= 0) | (noncase_weight <= 0)):
                raise ValueError(f"An intercept-fit replicate is missing an outcome class: {labels}")
            update = citl_from_logits(y[train], logits[train], W_fit)
            adjusted_logits[:, test] = logits[test] + update[:, None]
            if batch_index == 0:
                labels["intercept"] = float(update[0])

        current = {}
        for key, take in domains.items():
            outcome, weights = y[take], W[:, take]
            adjusted = expit(adjusted_logits[:, take])
            raw_intercept = citl_from_logits(outcome, logits[take], weights)
            updated_intercept = citl_from_logits(outcome, adjusted_logits[:, take], weights)
            raw_brier = brier(outcome, frozen[take], weights)
            updated_brier = brier(outcome, adjusted, weights)
            current[key] = (raw_intercept, updated_intercept)
            area_chunks[key].append(dict(
                frozen_citl=raw_intercept, updated_citl=updated_intercept,
                absolute_citl_reduction=np.abs(raw_intercept) - np.abs(updated_intercept),
                observed=wmean(outcome, weights), frozen_mean=wmean(frozen[take], weights),
                updated_mean=wmean(adjusted, weights), frozen_brier=raw_brier, updated_brier=updated_brier,
                brier_reduction=raw_brier - updated_brier,
            ))
        for period in periods:
            rural_before, rural_after = current[(period, "Rural")]
            urban_before, urban_after = current[(period, "Urban")]
            before = rural_before - urban_before
            after = rural_after - urban_after
            gap_chunks[period].append(dict(frozen_gap=before, updated_gap=after, signed_change=after-before,
                                           absolute_gap_reduction=np.abs(before) - np.abs(after)))

    area_rows = [dict(period=label, area=name, n=len(take), cases=int(y[take].sum()),
                      **summarize_batches(area_chunks[label, name]))
                 for (label, name), take in domains.items()]
    gap_rows = []
    for label in periods:
        rural, urban = domains[label, "Rural"], domains[label, "Urban"]
        gap_rows.append(dict(period=label, n=len(rural) + len(urban),
                             cases_rural=int(y[rural].sum()), cases_urban=int(y[urban].sum()),
                             **summarize_batches(gap_chunks[label])))
    pd.DataFrame(gap_rows).to_csv(OUT / "rolling_recalibration.csv", index=False)
    pd.DataFrame(area_rows).to_csv(OUT / "rolling_recalibration_area.csv", index=False)
    pd.DataFrame([labels for _, _, labels in partitions]).to_csv(OUT / "rolling_recalibration_folds.csv", index=False)
    print("Rolling calibration complete.", flush=True)


def capacity_sensitivity(records, design):
    factors, positions = pooled_factors(design, POOL, SEED + 2200)
    y = records.y.to_numpy(dtype=float)
    area = np.where(records.rural.to_numpy() == 1, "Rural", "Urban")
    scores = {name: records[col].to_numpy(dtype=float) for name, col in SCORES.items()}
    chunks, contrasts = defaultdict(list), defaultdict(list)
    for W in batches(records, factors, positions):
        for capacity in CAPACITIES:
            estimates = {}
            for name, score in scores.items():
                flags = capacity_flags(score, W, capacity)
                result = screening(y, area, flags, W)
                for label in ("rural", "urban"):
                    result[f"yield_{label}"] = result[f"precision_{label}"] * result[f"flags_{label}_share"]
                estimates[name] = result
                chunks[capacity, name].append(result)
            for baseline in ("Age-grade distortion", "LR"):
                contrasts[capacity, baseline].append({
                    metric: estimates["XGB"][metric] - estimates[baseline][metric]
                    for metric in ("recall", "precision", "recall_rural", "recall_urban", "yield_rural", "yield_urban")
                })
    rows = [dict(capacity=capacity, score=name, n=len(records), cases=int(y.sum()), **summarize_batches(values))
            for (capacity, name), values in chunks.items()]
    differences = [dict(capacity=capacity, contrast=f"XGB - {baseline}", **summarize_batches(values))
                   for (capacity, baseline), values in contrasts.items()]
    pd.DataFrame(rows).to_csv(OUT / "capacity_sensitivity.csv", index=False)
    pd.DataFrame(differences).to_csv(OUT / "capacity_sensitivity_gaps.csv", index=False)
    print("Outreach capacity sensitivity complete.", flush=True)


def main():
    data = pd.read_parquet(PROC_DIR / "analytic.parquet")
    scores = pd.read_parquet(PROC_DIR / "frozen_predictions.parquet")
    if not scores.index.equals(data.index):
        raise ValueError("The frozen scores must align with the analytic sample from step 12.")
    data = data.join(scores)
    design = pd.read_parquet(PROC_DIR / "survey_design_frame.parquet")
    design["conglome"] = design.conglome.astype(str).str.strip()
    seen = set(data.loc[data.year.isin(TRAIN_YEARS), "conglome"])
    if not data.conglome.isin(seen).equals(data.seen_cluster):
        raise ValueError("The analytic and prediction files disagree about training clusters.")
    records = data.loc[data.year.between(POOL[0]-HISTORY, POOL[-1]) & ~data.seen_cluster]
    rolling_recalibration(records, design)
    capacity_sensitivity(records[records.year.isin(POOL)], design)
    metadata = dict(
        training_years=TRAIN_YEARS, rolling_test_years=POOL, calibration_history=HISTORY, folds=N_FOLDS,
        fold_rule="First eight bytes of SHA-256 of seed:CONGLOME, big endian, modulo folds.",
        bootstrap_replicates=N_BOOT, rolling_seed=SEED + 2600, capacity_seed=SEED + 2200,
        bootstrap="Pooled Rao-Wu factors by first-appearance stratum. Frozen models held fixed. "
                  "Rolling intercepts and capacity thresholds recomputed in every replicate.",
        capacity_years=POOL, capacities=CAPACITIES,
    )
    (OUT / "rolling_and_capacity_run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
