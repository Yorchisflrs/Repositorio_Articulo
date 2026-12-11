"""Step 13 - Rural-urban calibration, outcome types and fixed-capacity screening in unseen clusters.

Reads the frozen 2017-2019 predictions written by step 12 and never refits a model. Every analysis is
evaluated on survey years 2020-2025 and, where stated, only on records whose CONGLOME code is absent from
the 2017-2019 training data ("unseen" clusters).

Pre-specified rules (configs/config.json, key "revision"):
  * area: rural = ESTRATO 6-8 (population centres with fewer than 2,000 inhabitants and rural enumeration
    areas), urban = ESTRATO 1-5;
  * a cell is evaluated only with both classes and at least `min_events` events; the calibration slope and
    average precision are flagged as unstable below `min_events_stable` events;
  * replicate weights: annual estimates reuse exactly the Rao-Wu replicates of step 12 (same frame, same
    seed), so area results are paired with the overall results; pooled estimates treat a CONGLOME code
    revisited in several years as one PSU, assigned to the stratum of its first appearance;
  * pooled estimand: Hajek ratio over the pooled records with FACTORA07, i.e. the population-weighted
    average of the annual populations;
  * fixed contact capacity: `capacity` (share of the weighted evaluation population) contacted in
    descending order of score; ties at the cut-off are included fractionally, which equals the expected
    value of random tie-breaking. The cut-off is recomputed in every replicate.

Outputs (results/iciccds2027/):
  area_metrics.csv            year x domain x area x model metrics with 95% intervals
  area_gaps.csv               rural - urban paired differences (annual and pooled 2022-2025)
  area_reliability.csv        decile reliability table by area (pooled 2022-2025, unseen clusters)
  outcome_types.csv           persistent / incident / next-year outcomes, AUC and AP
  outcome_type_gaps.csv       persistent - incident paired AUC difference
  capacity_screening.csv      recall and precision at the fixed contact capacity, by area
  capacity_gaps.csv           paired differences between scores at the fixed capacity
  intercept_update.csv        frozen vs global vs area-specific intercepts (fit 2022-2023, test 2024-2025)
  panel_linkage.csv           person-panel linkage audit for the next-year outcome
  sample_by_year.csv          annual sample, events and weighted prevalence, 2017-2025
  area_run.json               rules, counts, seeds and package versions
"""
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import recalibration as rc  # noqa: E402
from src.config import CFG, PROC_DIR, ROOT, SEED, TEST_YEARS, TRAIN_YEARS  # noqa: E402
from src.evaluation.metrics import all_metrics, summarize  # noqa: E402
from src.evaluation.screening import capacity_flags, screening  # noqa: E402
from src.validation.bootstrap import paired_diff, replicate_weights  # noqa: E402

RULES = CFG["revision"]
R = CFG["bootstrap"]["replicates"]
OUT = ROOT / "results" / "iciccds2027"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["LR", "RF", "XGB"]
SCORES = {"XGB": "p_XGB", "LR": "p_LR", "RF": "p_RF", "Age-grade distortion": "overage"}
METRICS = ["prev", "mean_pred", "oe", "auc", "prauc", "brier", "citl", "slope"]

d = pd.read_parquet(PROC_DIR / "analytic.parquet")
pr = pd.read_parquet(PROC_DIR / "frozen_predictions.parquet")
assert len(pr) == len(d) and (pr.index == d.index).all(), "run step 12 first"
d = d.join(pr)
frame = pd.read_parquet(PROC_DIR / "survey_design_frame.parquet")
frame["conglome"] = frame.conglome.astype(str).str.strip()
train_clusters = set(d.loc[d.year.isin(TRAIN_YEARS), "conglome"])
d["unseen"] = ~d.conglome.isin(train_clusters)
assert (d.unseen == ~d.seen_cluster).all()
d["area"] = np.where(d.estrato >= 6, "Rural", "Urban")
assert d.estrato.between(1, 8).all()


# ----------------------------------------------------------------------------------------------- helpers
def annual_factors(year: int) -> tuple[np.ndarray, pd.Series]:
    """Replicate factors of step 12 for one year: (R+1, n_clusters) and the cluster position index."""
    cur = frame.loc[frame.year == year, ["conglome", "estrato"]].drop_duplicates()
    if cur.conglome.duplicated().any() or cur.estrato.isna().any():
        raise ValueError(f"Ambiguous annual cluster design codes in {year}")
    factor = replicate_weights(np.ones(len(cur)), cur.estrato, cur.conglome, R, SEED + year)
    return factor, pd.Series(np.arange(len(cur)), index=cur.conglome.values)


def pooled_factors(years: list[int], offset: int) -> tuple[np.ndarray, pd.Series]:
    """Replicate factors over a pooled frame: one PSU per CONGLOME code, stratum of its first appearance."""
    cur = frame.loc[frame.year.isin(years), ["year", "conglome", "estrato"]].sort_values(["year", "conglome"])
    first = cur.drop_duplicates("conglome")
    factor = replicate_weights(np.ones(len(first)), first.estrato, first.conglome, R, SEED + offset)
    return factor, pd.Series(np.arange(len(first)), index=first.conglome.values)


def weights_for(g: pd.DataFrame, factor: np.ndarray, pos: pd.Series) -> np.ndarray:
    take = g.conglome.map(pos)
    if take.isna().any():
        raise ValueError("record cluster missing from the replicate frame")
    return factor[:, take.to_numpy(dtype=int)] * g.factora07.to_numpy(dtype=float)[None, :]


def evaluable(y: np.ndarray) -> bool:
    return np.unique(y).size == 2 and int(y.sum()) >= RULES["min_events"]


def cell_row(g, m, W, score, labels, year_weight_area):
    y = g.y.to_numpy()[m]; p = g[score].to_numpy(dtype=float)[m]; Wm = W[:, m]; w = Wm[0]
    row = dict(labels, n=int(m.sum()), events=int(y.sum()), clusters=int(g.conglome[m].nunique()),
               weight_share_of_area=float(w.sum() / year_weight_area) if year_weight_area else np.nan)
    if not evaluable(y):
        row["status"] = "not evaluated (fewer than %d events or one class)" % RULES["min_events"]
        return row, None
    met = all_metrics(y, p, Wm)
    out = summarize({k: met[k] for k in METRICS})
    row.update(out)
    row["valid_replicates_citl"] = int(np.isfinite(met["citl"][1:]).sum())
    row["status"] = "evaluated" if y.sum() >= RULES["min_events_stable"] else "evaluated; slope and AP unstable"
    return row, met


def gap_rows(store, a, b, labels, metrics=("citl", "oe", "auc", "prauc", "brier", "slope")):
    rows = []
    if store.get(a) is None or store.get(b) is None:
        return rows
    for k in metrics:
        r = paired_diff(store[b][k], store[a][k]); r.update(labels, contrast=f"{b[-1]} - {a[-1]}", metric=k)
        rows.append(r)
    return rows


# --------------------------------------------- A. area x domain x year (annual) and pooled 2022-2025
area_rows, gaps = [], []
areas = {"All": None, "Rural": "Rural", "Urban": "Urban"}
for year in TEST_YEARS:
    g = d[d.year == year].reset_index(drop=True)
    factor, pos = annual_factors(year)
    W = weights_for(g, factor, pos)
    w0 = g.factora07.to_numpy(dtype=float)
    store = {}
    for domain in ("all", "unseen"):
        dm = np.ones(len(g), dtype=bool) if domain == "all" else g.unseen.to_numpy()
        for alab, aval in areas.items():
            am = np.ones(len(g), dtype=bool) if aval is None else (g.area == aval).to_numpy()
            m = dm & am
            for model in MODELS:
                row, met = cell_row(g, m, W, f"p_{model}", dict(period=str(year), year=year, domain=domain, area=alab, model=model),
                                    w0[am].sum())
                area_rows.append(row); store[(domain, model, alab)] = met
    for domain in ("all", "unseen"):
        for model in MODELS:
            gaps += gap_rows(store, (domain, model, "Urban"), (domain, model, "Rural"), dict(period=str(year), domain=domain, model=model))
    # does the restriction change the area-specific CITL? (unseen - all, same replicates)
    for model in MODELS:
        for alab in ("Rural", "Urban", "All"):
            a, b = store.get(("all", model, alab)), store.get(("unseen", model, alab))
            if a is not None and b is not None:
                r = paired_diff(b["citl"], a["citl"]); r.update(period=str(year), domain="unseen - all", model=model, contrast=f"{alab}: unseen - all", metric="citl")
                gaps.append(r)
    print(f"{year}: area cells done", flush=True)

POOL = RULES["pooled_years"]
pool = d[d.year.isin(POOL)].reset_index(drop=True)
factor, pos = pooled_factors(POOL, offset=2200)
Wp = weights_for(pool, factor, pos)
store = {}
plab = f"{POOL[0]}-{POOL[-1]}"
for domain in ("all", "unseen"):
    dm = np.ones(len(pool), dtype=bool) if domain == "all" else pool.unseen.to_numpy()
    for alab, aval in areas.items():
        am = np.ones(len(pool), dtype=bool) if aval is None else (pool.area == aval).to_numpy()
        for model in MODELS:
            row, met = cell_row(pool, dm & am, Wp, f"p_{model}", dict(period=plab, year=np.nan, domain=domain, area=alab, model=model),
                                pool.factora07.to_numpy()[am].sum())
            area_rows.append(row); store[(domain, model, alab)] = met
for domain in ("all", "unseen"):
    for model in MODELS:
        gaps += gap_rows(store, (domain, model, "Urban"), (domain, model, "Rural"), dict(period=plab, domain=domain, model=model))
area_metrics = pd.DataFrame(area_rows)
area_metrics.to_csv(OUT / "area_metrics.csv", index=False)
gaps = pd.DataFrame(gaps)[["period", "domain", "model", "contrast", "metric", "diff", "lo", "hi", "se", "p_boot"]]
gaps.to_csv(OUT / "area_gaps.csv", index=False)
print("pooled area cells done", flush=True)

# reliability by area (pooled years, unseen clusters, frozen XGB and LR): weighted deciles of predicted risk
rel = []
for model in ("XGB", "LR"):
    for alab in ("Rural", "Urban"):
        g = pool[pool.unseen & (pool.area == alab)]
        t = rc.reliability_table(g.y.values, g[f"p_{model}"].values, g.factora07.values, bins=RULES["reliability_bins"])
        rel.append(t.assign(model=model, area=alab, period=plab, domain="unseen"))
pd.concat(rel, ignore_index=True).to_csv(OUT / "area_reliability.csv", index=False)


# ------------------------------------------------------------------- B. fixed-capacity screening
CAP = RULES["capacity"]
cap_rows, cap_gaps = [], []


def run_capacity(g, W, labels):
    y = g.y.to_numpy(dtype=float); area = g.area.to_numpy()
    res = {}
    for sname, col in SCORES.items():
        F = capacity_flags(g[col].to_numpy(dtype=float), W, CAP)
        res[sname] = screening(y, area, F, W)
        cap_rows.append(dict(labels, score=sname, capacity=CAP, n=len(g), events=int(y.sum()), **summarize(res[sname])))
    for a, b in (("XGB", "Age-grade distortion"), ("XGB", "LR"), ("LR", "Age-grade distortion")):
        for k in ("recall", "precision", "recall_rural", "recall_urban"):
            r = paired_diff(res[a][k], res[b][k]); r.update(labels, contrast=f"{a} - {b}", metric=k); cap_gaps.append(r)
    for sname in SCORES:
        r = paired_diff(res[sname]["recall_rural"], res[sname]["recall_urban"]); r.update(labels, contrast=f"{sname}: rural - urban", metric="recall")
        cap_gaps.append(r)


for year in TEST_YEARS:
    g = d[(d.year == year) & d.unseen].reset_index(drop=True)
    factor, pos = annual_factors(year)
    run_capacity(g, weights_for(g, factor, pos), dict(outcome="Current non-enrollment", period=str(year), domain="unseen"))
g = pool[pool.unseen].reset_index(drop=True)
run_capacity(g, weights_for(g, *pooled_factors(POOL, offset=2200)), dict(outcome="Current non-enrollment", period=plab, domain="unseen"))
print("capacity (current status) done", flush=True)

# ---------------------------------------------- C. outcome types: persistent, incident, next year
type_rows, type_gaps = [], []
TY = RULES["outcome_type_years"]           # P303 was not recorded in the 2020 telephone interviews
t = d[d.year.isin(TY) & d.unseen & d.p303.notna()].reset_index(drop=True)
t["kind"] = np.select([(t.y == 1) & (t.p303 == 1), (t.y == 1) & (t.p303 == 2)], ["incident", "persistent"], "enrolled")
Wt = weights_for(t, *pooled_factors(TY, offset=2100))
tlab = f"{TY[0]}-{TY[-1]}"
for sname, col in SCORES.items():
    store = {}
    for contrast, keep in (("Current non-enrollment", t.kind.isin(["incident", "persistent", "enrolled"])),
                           ("Persistent", t.kind.isin(["persistent", "enrolled"])),
                           ("Incident", t.kind.isin(["incident", "enrolled"]))):
        m = keep.to_numpy(); y = t.y.to_numpy()[m]
        met = all_metrics(y, t[col].to_numpy(dtype=float)[m], Wt[:, m])
        store[contrast] = met
        type_rows.append(dict(outcome=contrast, period=tlab, domain="unseen", score=sname, n=int(m.sum()), events=int(y.sum()),
                              **summarize({k: met[k] for k in ("prev", "auc", "prauc")})))
    for k in ("auc", "prauc"):
        r = paired_diff(store["Persistent"][k], store["Incident"][k]); r.update(period=tlab, score=sname, contrast="Persistent - Incident", metric=k)
        type_gaps.append(r)
comp = t[t.y == 1].groupby("year").kind.value_counts().unstack(fill_value=0)

# next-year outcome on the person panel (P201P), baseline 2020-2024, frozen status score at baseline
h = pd.read_parquet(PROC_DIR / "harmonized_10_18.parquet",
                    columns=["year", "p201p", "conglome", "p207", "p208a", "p204", "p205", "m300", "p301a", "p306", "mes"])
link, pairs = [], []
for yr in range(TEST_YEARS[0], TEST_YEARS[-1]):
    b = d[(d.year == yr) & (d.y == 0) & (d.age <= RULES["panel_max_baseline_age"])]
    f = h[h.year == yr + 1].drop(columns="year").drop_duplicates("p201p", keep=False)
    m = b.merge(f, on="p201p", how="left", suffixes=("", "_f"), indicator=True)
    found = (m._merge == "both").to_numpy()
    ok = found & (m.p207 == m.p207_f).to_numpy() & (m.p208a_f - m.p208a).between(0, 2).to_numpy()
    valid = ok & (m.m300_f == 1).to_numpy() & m.p306_f.notna().to_numpy() & (m.mes_f >= 4).to_numpy() \
        & (m.p204_f == 1).to_numpy() & (m.p205_f != 1).to_numpy()
    v = m[valid].copy()
    v["y_next"] = ((v.p306_f == 2) & (v.p301a_f < 6)).astype(int)
    pairs.append(v)
    link.append(dict(baseline_year=yr, enrolled_baseline=len(b), code_found_next_year=int(found.sum()),
                     sex_age_consistent=int(ok.sum()), valid_followup=int(valid.sum()), next_year_cases=int(v.y_next.sum()),
                     same_cluster_share=float((m.conglome == m.conglome_f)[found].mean())))
pairs = pd.concat(pairs, ignore_index=True)
pd.DataFrame(link).to_csv(OUT / "panel_linkage.csv", index=False)
pairs["y"] = pairs.y_next
plab_panel = f"baseline {TEST_YEARS[0]}-{TEST_YEARS[-2]}"
Wpp = weights_for(pairs, *pooled_factors(list(range(TEST_YEARS[0], TEST_YEARS[-1])), offset=2300))
for domain in ("all", "unseen"):
    m = np.ones(len(pairs), dtype=bool) if domain == "all" else pairs.unseen.to_numpy()
    for sname, col in SCORES.items():
        y = pairs.y.to_numpy()[m]
        met = all_metrics(y, pairs[col].to_numpy(dtype=float)[m], Wpp[:, m])
        type_rows.append(dict(outcome="Next-year non-enrollment (panel)", period=plab_panel, domain=domain, score=sname, n=int(m.sum()),
                              events=int(y.sum()), clusters=int(pairs.conglome[m].nunique()),
                              repeated_persons=int(pairs.p201p[m].duplicated().sum()),
                              **summarize({k: met[k] for k in ("prev", "auc", "prauc")})))
g = pairs[pairs.unseen].reset_index(drop=True)
run_capacity(g, Wpp[:, pairs.unseen.to_numpy()], dict(outcome="Next-year non-enrollment (panel)", period=plab_panel, domain="unseen"))
pd.DataFrame(type_rows).to_csv(OUT / "outcome_types.csv", index=False)
pd.DataFrame(type_gaps)[["period", "score", "contrast", "metric", "diff", "lo", "hi", "se", "p_boot"]].to_csv(OUT / "outcome_type_gaps.csv", index=False)
pd.DataFrame(cap_rows).to_csv(OUT / "capacity_screening.csv", index=False)
pd.DataFrame(cap_gaps)[["outcome", "period", "domain", "contrast", "metric", "diff", "lo", "hi", "se", "p_boot"]].to_csv(OUT / "capacity_gaps.csv", index=False)
print("outcome types, panel and capacity done", flush=True)

# --------------------------------- D. area-specific intercept update: fit 2022-2023, test 2024-2025
FIT, EVAL = RULES["update_fit_years"], RULES["update_eval_years"]
fit = d[d.year.isin(FIT) & d.unseen]
ev = d[d.year.isin(EVAL) & d.unseen].reset_index(drop=True)
Wev = weights_for(ev, *pooled_factors(EVAL, offset=2400))
upd = []
for model in ("XGB", "LR"):
    col = f"p_{model}"
    a_glob = rc.fit_intercept(fit.y.values, fit[col].values, fit.factora07.values)
    a_area = {a: rc.fit_intercept(fit.y.values[fit.area == a], fit[col].values[fit.area == a], fit.factora07.values[fit.area == a])
              for a in ("Rural", "Urban")}
    variants = {"Frozen": ev[col].to_numpy(), "Global intercept": rc.apply(ev[col].to_numpy(), a_glob),
                "Area-specific intercepts": rc.apply(ev[col].to_numpy(), ev.area.map(a_area).to_numpy())}
    store = {}
    for vlab, p in variants.items():
        for alab in ("All", "Rural", "Urban"):
            m = np.ones(len(ev), dtype=bool) if alab == "All" else (ev.area == alab).to_numpy()
            met = all_metrics(ev.y.to_numpy()[m], p[m], Wev[:, m]); store[(vlab, alab)] = met
            upd.append(dict(model=model, variant=vlab, area=alab, fit_years=f"{FIT[0]}-{FIT[-1]}", eval_years=f"{EVAL[0]}-{EVAL[-1]}",
                            n=int(m.sum()), events=int(ev.y.to_numpy()[m].sum()), intercept_global=a_glob,
                            intercept_rural=a_area["Rural"], intercept_urban=a_area["Urban"],
                            **summarize({k: met[k] for k in ("citl", "oe", "auc", "prauc", "brier")})))
        r = paired_diff(store[(vlab, "Rural")]["citl"], store[(vlab, "Urban")]["citl"])
        upd.append(dict(model=model, variant=vlab, area="Rural - Urban (CITL gap)", fit_years=f"{FIT[0]}-{FIT[-1]}",
                        eval_years=f"{EVAL[0]}-{EVAL[-1]}", citl=r["diff"], citl_lo=r["lo"], citl_hi=r["hi"], citl_se=r["se"]))
pd.DataFrame(upd).to_csv(OUT / "intercept_update.csv", index=False)

# ------------------------------------------- E. annual sample and weighted prevalence, 2017-2025
from src.evaluation.metrics import wmean  # noqa: E402

samp = []
for year in sorted(d.year.unique()):
    g = d[d.year == year].reset_index(drop=True)
    factor, pos = annual_factors(year)
    W = weights_for(g, factor, pos)
    prev = summarize({"prev": wmean(g.y.to_numpy(), W)})
    rural = summarize({"rural_share": wmean((g.area == "Rural").to_numpy(), W)})
    samp.append(dict(year=int(year), role="training" if year in TRAIN_YEARS else "evaluation", n=len(g), events=int(g.y.sum()),
                     clusters=int(g.conglome.nunique()), telephone_share=float(np.average(g.telephone, weights=g.factora07)),
                     p303_missing=int(g.p303.isna().sum()), **prev, **rural))
pd.DataFrame(samp).to_csv(OUT / "sample_by_year.csv", index=False)

meta = dict(python=sys.version.split()[0], seed=SEED, replicates=R, rules=RULES,
            train_years=TRAIN_YEARS, test_years=TEST_YEARS, train_clusters=len(train_clusters),
            rural_definition="ESTRATO 6-8 (population centres < 2,000 inhabitants and rural enumeration areas); urban ESTRATO 1-5",
            outcome_type_cases=comp.reset_index().to_dict(orient="records"),
            panel_pairs=int(len(pairs)), panel_cases=int(pairs.y.sum()),
            versions={n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scikit-learn", "xgboost-cpu", "pyreadstat", "pyarrow")})
(OUT / "area_run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
print("done", flush=True)
