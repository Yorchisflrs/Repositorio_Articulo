"""Step 14 - Tables, figures, RESULTS.md and the number registry of the ICICCDS 2027 paper.

Reads only aggregate files in results/iciccds2027/ (written by steps 12, 13, 15 and 16), so it runs without the
microdata. Every number printed in the paper comes from results/iciccds2027/manuscript_numbers.json, which
this script writes together with the source file of each number (manuscript_numbers_sources.csv).

Outputs: results/iciccds2027/tables/table_*.csv, figures/figure_*.{pdf,png}, manuscript_numbers.json,
         manuscript_numbers_sources.csv and RESULTS.md (repository root).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CFG  # noqa: E402

RES = ROOT / "results" / "iciccds2027"
TAB = RES / "tables"; FIG = RES / "figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
RULES = CFG["revision"]
MINUS = "−"

sample = pd.read_csv(RES / "sample_by_year.csv")
dsample = pd.read_csv(RES / "disjoint_sample.csv")
dm = pd.read_csv(RES / "disjoint_metrics.csv")
dd = pd.read_csv(RES / "disjoint_paired_differences.csv")
am = pd.read_csv(RES / "area_metrics.csv", dtype={"period": str})
ag = pd.read_csv(RES / "area_gaps.csv", dtype={"period": str})
ot = pd.read_csv(RES / "outcome_types.csv", dtype={"period": str})
og = pd.read_csv(RES / "outcome_type_gaps.csv", dtype={"period": str})
cs = pd.read_csv(RES / "capacity_screening.csv", dtype={"period": str})
cg = pd.read_csv(RES / "capacity_gaps.csv", dtype={"period": str})
up = pd.read_csv(RES / "intercept_update.csv")
rel = pd.read_csv(RES / "area_reliability.csv", dtype={"period": str})
link = pd.read_csv(RES / "panel_linkage.csv")
run12 = json.loads((RES / "disjoint_run.json").read_text())
run13 = json.loads((RES / "area_run.json").read_text())
POOL = f"{RULES['pooled_years'][0]}-{RULES['pooled_years'][-1]}"
TYPES = f"{RULES['outcome_type_years'][0]}-{RULES['outcome_type_years'][-1]}"
TEST_YEARS = CFG["years"]["test"]


def f(x, d=3, sign=False):
    if pd.isna(x):
        return "n/a"
    if round(x, d) == 0:
        x = 0.0  # avoid "-0.000"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", MINUS)


def ci(lo, hi, d=3):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def n(x):
    return f"{int(x):,}"


NUM, SRC = {}, []


def put(key, value, source, note=""):
    if key in NUM and NUM[key] != value:
        raise KeyError(f"duplicate number key {key}")
    NUM[key] = value
    SRC.append(dict(key=key, value=value, source=f"results/iciccds2027/{source}", note=note))


def one(df, **kw):
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    if len(r) != 1:
        raise ValueError(f"expected one row for {kw}, found {len(r)}")
    return r.iloc[0]


# ======================================================================================= numbers
tot = sample.agg({"n": "sum", "events": "sum"})
put("n_total", n(tot.n), "sample_by_year.csv"); put("events_total", n(tot.events), "sample_by_year.csv")
put("train_n", n(run12["train_n"]), "disjoint_run.json"); put("train_events", n(run12["train_events"]), "disjoint_run.json")
put("train_clusters", n(run12["train_clusters"]), "disjoint_run.json")
put("replicates", n(run12["replicates"]), "disjoint_run.json")
put("min_events", str(RULES["min_events"]), "area_run.json"); put("min_events_stable", str(RULES["min_events_stable"]), "area_run.json")
put("capacity_pct", f"{100 * RULES['capacity']:.0f}%", "area_run.json")
for y in TEST_YEARS:
    a, u = one(dsample, year=y, domain="all"), one(dsample, year=y, domain="unseen")
    put(f"cov{y}", pct(u.weight_share), "disjoint_sample.csv", "share of the year's expansion weight in unseen clusters")
    put(f"unseen_n{y}", n(u.n), "disjoint_sample.csv"); put(f"all_n{y}", n(a.n), "disjoint_sample.csv")
    put(f"unseen_ev{y}", n(u.events), "disjoint_sample.csv")
    for model in ("XGB", "LR", "RF"):
        for dom in ("all", "unseen"):
            r = one(dm, year=y, domain=dom, model=model)
            for met in ("auc", "ap", "citl", "brier"):
                put(f"{model}_{dom}_{met}{y}", f(r[met], 4 if met == "brier" else 3), "disjoint_metrics.csv")
            put(f"{model}_{dom}_citl_ci{y}", ci(r.citl_lo, r.citl_hi), "disjoint_metrics.csv")
            put(f"{model}_{dom}_auc_ci{y}", ci(r.auc_lo, r.auc_hi), "disjoint_metrics.csv")
        d = one(dd, year=y, model=model)
        put(f"{model}_dauc{y}", f(d.auc, sign=True), "disjoint_paired_differences.csv")
        put(f"{model}_dauc_ci{y}", ci(d.auc_lo, d.auc_hi), "disjoint_paired_differences.csv")
        put(f"{model}_dcitl{y}", f(d.citl, sign=True), "disjoint_paired_differences.csv")
        put(f"{model}_dcitl_ci{y}", ci(d.citl_lo, d.citl_hi), "disjoint_paired_differences.csv")

# area metrics (unseen clusters, all models), annual and pooled
for period in [str(y) for y in TEST_YEARS] + [POOL]:
    p = period.replace("-", "_")
    for model in ("XGB", "LR", "RF"):
        for area in ("Rural", "Urban", "All"):
            r = one(am, period=period, domain="unseen", area=area, model=model)
            k = f"{model}_{area.lower()}_{p}"
            put(f"{k}_n", n(r.n), "area_metrics.csv"); put(f"{k}_ev", n(r.events), "area_metrics.csv")
            if r.status.startswith("evaluated"):
                for met, d in (("citl", 3), ("auc", 3), ("prauc", 3), ("slope", 2), ("oe", 2), ("brier", 4), ("prev", 4), ("mean_pred", 4)):
                    put(f"{k}_{met}", f(r[met], d), "area_metrics.csv")
                put(f"{k}_citl_ci", ci(r.citl_lo, r.citl_hi), "area_metrics.csv")
                put(f"{k}_slope_ci", ci(r.slope_lo, r.slope_hi, 2), "area_metrics.csv")
                put(f"{k}_prev_pct", pct(r.prev), "area_metrics.csv"); put(f"{k}_meanpred_pct", pct(r.mean_pred), "area_metrics.csv")
            put(f"{k}_wshare", pct(r.weight_share_of_area), "area_metrics.csv")
            if model == "XGB" and period == POOL and area != "All":
                # expected cases (sum of predicted risks) relative to observed cases: O/E = prev / mean_pred
                gap = (r.mean_pred - r.prev) / r.prev
                put(f"plan_{area.lower()}_{'over' if gap > 0 else 'short'}", pct(abs(gap), 0), "area_metrics.csv",
                    "|mean predicted - observed| / observed, pooled unseen clusters")
        for metric in ("citl", "auc", "slope", "oe"):
            g = ag[(ag.period == period) & (ag.domain == "unseen") & (ag.model == model) & (ag.contrast == "Rural - Urban") & (ag.metric == metric)]
            if len(g) == 1:
                g = g.iloc[0]
                put(f"{model}_gap_{metric}_{p}", f(g["diff"], 2 if metric in ("slope", "oe") else 3, sign=True), "area_gaps.csv")
                put(f"{model}_gap_{metric}_ci_{p}", ci(g.lo, g.hi, 2 if metric in ("slope", "oe") else 3), "area_gaps.csv")
        g = ag[(ag.period == period) & (ag.domain == "all") & (ag.model == model) & (ag.contrast == "Rural - Urban") & (ag.metric == "citl")]
        if len(g) == 1:
            put(f"{model}_gapall_citl_{p}", f(g.iloc[0]["diff"], sign=True), "area_gaps.csv")
            put(f"{model}_gapall_citl_ci_{p}", ci(g.iloc[0].lo, g.iloc[0].hi), "area_gaps.csv")

# outcome types and panel
for _, r in ot.iterrows():
    tag = {"Current non-enrollment": "cur", "Persistent": "pers", "Incident": "inc", "Next-year non-enrollment (panel)": "next"}[r.outcome]
    if tag == "next" and r.domain != "unseen":
        tag = "nextall"
    s = {"XGB": "XGB", "LR": "LR", "RF": "RF", "Age-grade distortion": "AGD"}[r.score]
    put(f"{tag}_{s}_auc", f(r.auc), "outcome_types.csv"); put(f"{tag}_{s}_auc_ci", ci(r.auc_lo, r.auc_hi), "outcome_types.csv")
    put(f"{tag}_{s}_ap", f(r.prauc), "outcome_types.csv")
    put(f"{tag}_{s}_n", n(r.n), "outcome_types.csv"); put(f"{tag}_{s}_ev", n(r.events), "outcome_types.csv")
    put(f"{tag}_{s}_prev_pct", pct(r.prev), "outcome_types.csv")
for _, r in og.iterrows():
    s = {"XGB": "XGB", "LR": "LR", "RF": "RF", "Age-grade distortion": "AGD"}[r.score]
    put(f"pers_inc_{s}_{r.metric}", f(r["diff"], sign=True), "outcome_type_gaps.csv")
    put(f"pers_inc_{s}_{r.metric}_ci", ci(r.lo, r.hi), "outcome_type_gaps.csv")
put("panel_pairs", n(run13["panel_pairs"]), "area_run.json"); put("panel_cases", n(run13["panel_cases"]), "area_run.json")
put("panel_found_pct", pct(link.code_found_next_year.sum() / link.enrolled_baseline.sum()), "panel_linkage.csv")
put("panel_consistent_pct", pct(link.sex_age_consistent.sum() / link.code_found_next_year.sum()), "panel_linkage.csv")
oc = pd.DataFrame(run13["outcome_type_cases"])
put("types_incident", n(oc.incident.sum()), "area_run.json"); put("types_persistent", n(oc.persistent.sum()), "area_run.json")
put("types_persistent_share", pct(oc.persistent.sum() / (oc.incident.sum() + oc.persistent.sum()), 0), "area_run.json")

# capacity
for _, r in cs.iterrows():
    tag = "next" if r.outcome.startswith("Next") else "cur"
    s = {"XGB": "XGB", "LR": "LR", "RF": "RF", "Age-grade distortion": "AGD"}[r.score]
    per = r.period.replace("-", "_").replace(" ", "_")
    if tag == "cur" and r.period != POOL:
        continue
    for met in ("recall", "precision", "recall_rural", "recall_urban", "flags_rural_share", "cases_rural_share", "precision_rural", "precision_urban"):
        put(f"cap_{tag}_{s}_{met}", pct(r[met]), "capacity_screening.csv")
        put(f"cap_{tag}_{s}_{met}_ci", f"[{pct(r[met + '_lo'])}, {pct(r[met + '_hi'])}]", "capacity_screening.csv")
for _, r in cg.iterrows():
    tag = "next" if r.outcome.startswith("Next") else "cur"
    if tag == "cur" and r.period != POOL:
        continue
    key = r.contrast.replace("Age-grade distortion", "AGD").replace(" - ", "_minus_").replace(": ", "_").replace(" ", "_")
    put(f"capgap_{tag}_{key}_{r.metric}", f"{100 * r['diff']:+.1f} pp".replace("-", MINUS), "capacity_gaps.csv")
    put(f"capgap_{tag}_{key}_{r.metric}_ci", f"[{100 * r.lo:.1f}, {100 * r.hi:.1f}]".replace("-", MINUS), "capacity_gaps.csv")

# intercept update (2022-2023 -> 2024-2025)
for _, r in up.iterrows():
    v = {"Frozen": "frozen", "Global intercept": "global", "Area-specific intercepts": "area"}[r.variant]
    a = {"All": "all", "Rural": "rural", "Urban": "urban", "Rural - Urban (CITL gap)": "gap"}[r.area]
    put(f"upd_{r.model}_{v}_{a}_citl", f(r.citl, sign=(a == "gap")), "intercept_update.csv")
    put(f"upd_{r.model}_{v}_{a}_citl_ci", ci(r.citl_lo, r.citl_hi), "intercept_update.csv")
    if a == "all":
        put(f"upd_{r.model}_{v}_all_auc", f(r.auc), "intercept_update.csv")

# ======================================================================================= tables
rows = []
for _, r in sample.iterrows():
    y = int(r.year)
    if y in TEST_YEARS:
        u = one(dsample, year=y, domain="unseen")
        unseen = [n(u.n), n(u.events), ">99.9" if 0.999 < u.weight_share < 1 else f"{100 * u.weight_share:.1f}"]
    else:
        unseen = ["training", "", ""]
    rows.append([str(y), n(r.n), n(r.events), f"{100 * r.prev:.2f} [{100 * r.prev_lo:.2f}, {100 * r.prev_hi:.2f}]", *unseen])
rows.append(["Total", n(sample.n.sum()), n(sample.events.sum()), "", "", "", ""])
pd.DataFrame(rows, columns=["Year", "n", "Cases", "Prevalence, % [95% CI]", "Unseen n", "Unseen cases", "Weight kept (%)"]).to_csv(TAB / "table_1_sample.csv", index=False)

rows = []
for y in TEST_YEARS:
    xa, xu, lu = one(dm, year=y, domain="all", model="XGB"), one(dm, year=y, domain="unseen", model="XGB"), one(dm, year=y, domain="unseen", model="LR")
    d = one(dd, year=y, model="XGB")
    same = int(one(dsample, year=y, domain="all").n) == int(one(dsample, year=y, domain="unseen").n)
    ws = one(dsample, year=y, domain="unseen").weight_share
    kept = ">99.9" if 0.999 < ws < 1 else f"{100 * ws:.1f}"
    rows.append([str(y), kept, f(xa.auc), f(xu.auc), "identical samples" if same else f"{f(d.auc, sign=True)} {ci(d.auc_lo, d.auc_hi)}",
                 f(lu.auc), f(xu.ap), f(xu.citl)])
temporal = pd.DataFrame(rows, columns=["Year", "Weight kept, %", "AUC XGB, all", "AUC XGB, unseen", "ΔAUC, unseen − all [95% CI]",
                                       "AUC LR, unseen", "AP XGB, unseen", "CITL XGB, unseen"])
temporal.to_csv(TAB / "table_2_temporal.csv", index=False)
temporal.drop(columns=["AUC LR, unseen"]).rename(columns=lambda c: c.replace(" XGB", "")).to_csv(
    TAB / "paper_table_1_transfer.csv", index=False)  # the paper caption names XGBoost

rows = []
for period in [str(y) for y in TEST_YEARS] + [POOL]:
    r_, u_ = one(am, period=period, domain="unseen", area="Rural", model="XGB"), one(am, period=period, domain="unseen", area="Urban", model="XGB")
    g = one(ag[ag.metric == "citl"], period=period, domain="unseen", model="XGB", contrast="Rural - Urban")
    gl = one(ag[ag.metric == "citl"], period=period, domain="unseen", model="LR", contrast="Rural - Urban")
    rows.append([(POOL[:5].replace("-", "–") + POOL[-2:]) if period == POOL else period, f"{n(r_.n)} ({n(r_.events)})", f"{n(u_.n)} ({n(u_.events)})",
                 f(r_.citl), f(u_.citl), f"{f(g['diff'], sign=True)} {ci(g.lo, g.hi)}", f"{f(gl['diff'], sign=True)}"])
pd.DataFrame(rows, columns=["Period", "Rural n (cases)", "Urban n (cases)", "CITL rural", "CITL urban",
                            "Gap XGB [95% CI]", "Gap LR"]).to_csv(TAB / "table_3_area.csv", index=False)

rows = []
label = {"cur": f"Current, {TYPES.replace('-', '–')}", "pers": "   persistent", "inc": "   incident", "next": "Next year (panel)"}
for tag, outcome in (("cur", "Current non-enrollment"), ("pers", "Persistent"), ("inc", "Incident"), ("next", "Next-year non-enrollment (panel)")):
    sub = ot[(ot.outcome == outcome) & (ot.domain == "unseen")]
    x, a, l_ = one(sub, score="XGB"), one(sub, score="Age-grade distortion"), one(sub, score="LR")
    rows.append([label[tag], n(x.n), n(x.events), f"{f(x.auc)} {ci(x.auc_lo, x.auc_hi)}", f(l_.auc), f(a.auc), f(x.prauc), f(a.prauc)])
pd.DataFrame(rows, columns=["Outcome (unseen clusters)", "n", "Cases", "AUC XGB [95% CI]", "AUC LR", "AUC AGD", "AP XGB", "AP AGD"]).to_csv(TAB / "table_4_outcomes.csv", index=False)

rows = []
for tag, outcome, period in (("cur", "Current non-enrollment", POOL), ("next", "Next-year non-enrollment (panel)", None)):
    sub = cs[(cs.outcome == outcome)]
    if period:
        sub = sub[sub.period == period]
    head = (f"Current non-enrollment, {POOL.replace('-', '–')}" if tag == "cur"
            else f"Next-year non-enrollment, baseline {sub.period.iloc[0].split()[-1].replace('-', '–')}")
    rows.append(["§" + head, "", "", "", "", "", ""])  # group row (printed in italics by paper/build_paper.py)
    for score in ("XGB", "LR", "Age-grade distortion"):
        r = one(sub, score=score)
        rows.append([score, f"{100 * r.recall:.1f} [{100 * r.recall_lo:.1f}, {100 * r.recall_hi:.1f}]", f"{100 * r.precision:.1f}",
                     f"{100 * r.recall_rural:.1f}", f"{100 * r.recall_urban:.1f}", f"{100 * r.flags_rural_share:.1f}",
                     f"{100 * r.cases_rural_share:.1f}"])
pd.DataFrame(rows, columns=["Score", "Recall, % [95% CI]", "Precision, %", "Recall, rural, %", "Recall, urban, %",
                            "Contacts in rural areas, %", "Cases in rural areas, %"]).to_csv(TAB / "table_5_capacity.csv", index=False)

# ======================================================================================= figures
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e2e2e2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 7, "axes.titleweight": "bold", "lines.linewidth": 1.2, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})  # reproducible bytes
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


yrs = np.array(TEST_YEARS)
W = 117 / 25.4                                   # text width of the Springer template, so fonts print at true size
YEARLAB = [f"{y % 100:02d}" for y in yrs]


def style(a):
    a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(length=2, pad=1.5)


fig, ax = plt.subplots(1, 3, figsize=(W, 1.7), gridspec_kw=dict(wspace=0.45))
cov = [one(dsample, year=y, domain="unseen").weight_share * 100 for y in yrs]
ax[0].bar(yrs, cov, width=0.62, color=BLUE)
for x, v in zip(yrs, cov):
    ax[0].text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.2, color=INK)
ax[0].set_ylim(0, 115); ax[0].set_yticks([0, 25, 50, 75, 100])
ax[0].set_title("(a) Weight kept (%)", loc="left")
for k, (met, title) in enumerate((("auc", "(b) ROC-AUC"), ("citl", "(c) Calibration intercept")), start=1):
    for dom, color, mk, off, lab in (("all", BLUE, "o", -0.1, "All clusters"), ("unseen", ORANGE, "s", 0.1, "Unseen clusters")):
        r = dm[(dm.model == "XGB") & (dm.domain == dom)].set_index("year").loc[yrs]
        ax[k].errorbar(yrs + off, r[met], yerr=[r[met] - r[f"{met}_lo"], r[f"{met}_hi"] - r[met]], color=color, marker=mk, ms=3.6,
                       mfc="white", mew=1.1, lw=1.2, elinewidth=0.8, capsize=1.4, label=lab)
    ax[k].set_title(title, loc="left")
ax[2].axhline(0, color=INK2, lw=0.7, zorder=0)
for a in ax:
    a.set_xticks(yrs); a.set_xticklabels(YEARLAB); style(a)
ax[1].set_xlabel("Survey year (2020–2025), XGBoost")
h, l_ = ax[1].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, handlelength=1.6, columnspacing=1.5)
save(fig, "figure_1_temporal")

fig, ax = plt.subplots(1, 2, figsize=(W, 1.85), gridspec_kw=dict(wspace=0.32, width_ratios=[1.6, 1]))
periods = [str(y) for y in TEST_YEARS] + [POOL]
xs = np.arange(len(periods)) + np.r_[np.zeros(len(TEST_YEARS)), [0.5]]
for area, color, mk, off in (("Rural", ORANGE, "s", 0.11), ("Urban", BLUE, "o", -0.11)):
    r = am[(am.model == "XGB") & (am.domain == "unseen") & (am.area == area)].set_index("period").loc[periods]
    ax[0].errorbar(xs + off, r.citl, yerr=[r.citl - r.citl_lo, r.citl_hi - r.citl], color=color, marker=mk, ms=3.6, mfc="white",
                   mew=1.1, lw=0, elinewidth=0.9, capsize=1.5, label=area)
    ax[0].plot(xs[:len(TEST_YEARS)] + off, r.citl.iloc[:len(TEST_YEARS)], color=color, lw=1.1)
ax[0].axhline(0, color=INK2, lw=0.7, zorder=0)
ax[0].axvline(len(TEST_YEARS) - 0.25, color=GRID, lw=0.8)
ax[0].set_xticks(xs); ax[0].set_xticklabels(YEARLAB + ["22–25"])
ax[0].set_xlabel("Survey year (pooled at right)")
ax[0].set_ylabel("CITL (above 0: under-predicted)", fontsize=6.2)
ax[0].set_title("(a) Calibration intercept, unseen clusters", loc="left")
ax[0].legend(loc="upper right", bbox_to_anchor=(0.86, 1.0), frameon=False, handlelength=1.4, ncol=2, columnspacing=1.2)
for i, (area, color) in enumerate((("Rural", ORANGE), ("Urban", BLUE))):
    r = one(am, period=POOL, domain="unseen", area=area, model="XGB")
    for j, (val, lo, hi, lab) in enumerate(((r.mean_pred, r.mean_pred_lo, r.mean_pred_hi, "Predicted"), (r.prev, r.prev_lo, r.prev_hi, "Observed"))):
        x = i + (j - 0.5) * 0.36
        ax[1].bar(x, 100 * val, width=0.32, color=color if j else "white", edgecolor=color, lw=1.1, label=lab if i == 0 else None)
        ax[1].errorbar(x, 100 * val, yerr=[[100 * (val - lo)], [100 * (hi - val)]], color=INK, elinewidth=0.7, capsize=1.4, lw=0)
        ax[1].text(x, 100 * hi + 0.15, f"{100 * val:.1f}", ha="center", va="bottom", fontsize=5.8, color=INK)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Rural", "Urban"])
ax[1].set_ylim(0, 6.6); ax[1].set_ylabel("Non-enrollment, %")
ax[1].set_title(f"(b) Predicted vs observed, {POOL.replace('-', '–')}", loc="left")
hb = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, lw=1.0), plt.Rectangle((0, 0), 1, 1, facecolor=INK2)]
ax[1].legend(hb, ["Predicted", "Observed"], loc="upper right", frameon=False, handlelength=1.1, fontsize=6.2)
for a in ax:
    style(a)
save(fig, "figure_2_area_calibration")

overlap_source = "calibrator_overlap.csv"
overlap = one(pd.read_csv(RES / overlap_source), model="XGB")
put("overlap_update_weight", pct(overlap.overlap_weight_share), overlap_source)
put("update_held_n", n(overlap.held_out_n), overlap_source)
put("update_held_cases", n(overlap.held_out_cases), overlap_source)
for label, field in (("raw", "held_out_frozen_gap"), ("adjusted", "held_out_updated_gap")):
    put(f"update_strict_{label}", f(overlap[field], sign=True), overlap_source)
    put(f"update_strict_{label}_ci", ci(overlap[f"{field}_lo"], overlap[f"{field}_hi"]), overlap_source)

rolling_source = "rolling_recalibration.csv"
rolling_area_source = "rolling_recalibration_area.csv"
rolling = pd.read_csv(RES / rolling_source, dtype={"period": str})
rolling_area = pd.read_csv(RES / rolling_area_source, dtype={"period": str})
pooled = one(rolling, period=POOL)
put("rolling_n", n(pooled.n), rolling_source)
put("rolling_cases", n(pooled.cases_rural + pooled.cases_urban), rolling_source)
for metric in ("frozen_gap", "updated_gap", "absolute_gap_reduction"):
    put(f"rolling_{metric}", f(pooled[metric], sign=True), rolling_source)
    put(f"rolling_{metric}_value", f(pooled[metric]), rolling_source)
    put(f"rolling_{metric}_ci", ci(pooled[f"{metric}_lo"], pooled[f"{metric}_hi"]), rolling_source)
for label in ("Rural", "Urban"):
    row = one(rolling_area, period=POOL, area=label)
    put(f"rolling_{label.lower()}_updated_citl", f(row.updated_citl), rolling_area_source)
    put(f"rolling_{label.lower()}_updated_citl_ci", ci(row.updated_citl_lo, row.updated_citl_hi), rolling_area_source)

rows = []
for row in rolling.itertuples(index=False):
    rows.append([row.period.replace("-", "–"), n(row.cases_rural + row.cases_urban),
                 f(row.frozen_gap, sign=True), f"{f(row.updated_gap, sign=True)} {ci(row.updated_gap_lo, row.updated_gap_hi)}",
                 f"{f(row.absolute_gap_reduction, sign=True)} "
                 f"{ci(row.absolute_gap_reduction_lo, row.absolute_gap_reduction_hi)}"])
rolling_table = pd.DataFrame(rows, columns=["Test year(s)", "Cases", "Initial gap", "Adjusted gap [95% CI]",
                                           "Reduction in magnitude [95% CI]"])
rolling_table.to_csv(TAB / "table_6_rolling_recalibration.csv", index=False)
# The paper shows the four test years and the pooled period; the fixed 2024–2025 split stays in the repository.
rolling_table[rolling_table["Test year(s)"] != "–".join(map(str, (RULES["update_eval_years"][0], RULES["update_eval_years"][-1])))].to_csv(
    TAB / "paper_table_2_recalibration.csv", index=False)

capacity_source = "capacity_sensitivity.csv"
capacity_gaps_source = "capacity_sensitivity_gaps.csv"
sensitivity = pd.read_csv(RES / capacity_source)
capacity_gaps = pd.read_csv(RES / capacity_gaps_source)
rows = []
for capacity in sorted(sensitivity.capacity.unique()):
    xgb = one(sensitivity, capacity=capacity, score="XGB")
    agd = one(sensitivity, capacity=capacity, score="Age-grade distortion")
    delta = one(capacity_gaps, capacity=capacity, contrast="XGB - Age-grade distortion")
    lr_delta = one(capacity_gaps, capacity=capacity, contrast="XGB - LR")
    label = str(round(100 * capacity))
    put(f"budget_{label}_precision_xgb", pct(xgb.precision), capacity_source)
    put(f"budget_{label}_precision_agd", pct(agd.precision), capacity_source)
    put(f"budget_{label}_gain_per_100", f(100 * delta.precision, d=1), capacity_gaps_source)
    put(f"budget_{label}_recall_gain", f(100 * delta.recall, d=1, sign=True), capacity_gaps_source)
    put(f"budget_{label}_recall_gain_ci", ci(100 * delta.recall_lo, 100 * delta.recall_hi, d=1), capacity_gaps_source)
    put(f"budget_{label}_lr_gain", f(100 * lr_delta.recall, d=1, sign=True), capacity_gaps_source)
    rows.append([pct(capacity, d=0), f(100 * xgb.recall, d=1), f(100 * agd.recall, d=1),
                 f"{NUM[f'budget_{label}_recall_gain']} {NUM[f'budget_{label}_recall_gain_ci']}",
                 f(100 * delta.precision, d=1, sign=True),
                 f(100 * delta.yield_rural, d=1, sign=True), f(100 * delta.yield_urban, d=1, sign=True)])
pd.DataFrame(rows, columns=["Capacity", "XGB recall, %", "AGD recall, %", "Δ recall, pp [95% CI]",
                            "Additional cases per 100 contacts", "Rural", "Urban"]).to_csv(
    TAB / "table_7_capacity_sensitivity.csv", index=False)

# ======================================================================================= registry and RESULTS.md
(RES / "manuscript_numbers.json").write_text(json.dumps(NUM, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
pd.DataFrame(SRC).to_csv(RES / "manuscript_numbers_sources.csv", index=False)


def md_table(path):
    t = pd.read_csv(path, dtype=str).fillna("")
    head = "| " + " | ".join(t.columns) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(t.columns))) + "|\n"
    cells = lambda r: [f"*{v[1:]}*" if v.startswith("§") else v.strip() for v in r]  # noqa: E731
    return head + "".join("| " + " | ".join(cells(r)) + " |\n" for r in t.itertuples(index=False))


tmpl = (ROOT / "docs" / "RESULTS_template.md").read_text(encoding="utf-8")
for i, name in enumerate(["table_1_sample", "table_2_temporal", "table_3_area", "table_4_outcomes", "table_5_capacity",
                          "table_6_rolling_recalibration", "table_7_capacity_sensitivity"], start=1):
    tmpl = tmpl.replace(f"{{{{table{i}}}}}", md_table(TAB / f"{name}.csv"))
import re  # noqa: E402

missing = sorted(set(re.findall(r"\{\{([^}]+)\}\}", tmpl)) - set(NUM))
if missing:
    raise KeyError(f"RESULTS template uses unknown numbers: {missing}")
(ROOT / "RESULTS.md").write_text(re.sub(r"\{\{([^}]+)\}\}", lambda m: NUM[m[1]], tmpl), encoding="utf-8")
print(f"{len(NUM)} numbers, 7 tables, 2 figures and RESULTS.md written")
