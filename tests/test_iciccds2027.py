"""The ICICCDS 2027 paper checked against its result files (results/iciccds2027/).

These tests need no microdata. They check that
  * every number the paper prints exists in the number registry and every citation has a reference,
  * the registry agrees with the result files, and
  * each qualitative sentence of the paper (quoted in the docstrings) is still true of the results.
If a re-run changes a result so that a sentence is no longer true, a test fails and the text must be revised.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "iciccds2027"
PAPER = ROOT / "paper"
pytestmark = pytest.mark.skipif(not (RES / "manuscript_numbers.json").exists(), reason="run scripts/14_iciccds_outputs.py first")


def csv(name):
    return pd.read_csv(RES / name, dtype={"period": str})


@pytest.fixture(scope="module")
def numbers():
    return json.loads((RES / "manuscript_numbers.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text():
    return (PAPER / "manuscript.md").read_text(encoding="utf-8")


def excludes_zero(lo, hi):
    return lo > 0 or hi < 0


# ------------------------------------------------------------------------------------------- paper sources
def test_every_placeholder_has_a_number(text, numbers):
    keys = set(re.findall(r"\{\{([^}]+)\}\}", text))
    assert keys and not keys - set(numbers), sorted(keys - set(numbers))


def test_no_hand_typed_decimals(text):
    """Statistics enter the text only through placeholders."""
    body = re.sub(r"\{\{[^}]+\}\}", "", text)
    body = "\n".join(l for l in body.splitlines() if not l.startswith("#"))   # section numbers such as 4.1
    assert not re.findall(r"(?<![\w.])\d+\.\d+", body)


def test_citations_and_references_match(text):
    refs = {r["id"] for r in json.loads((PAPER / "references.json").read_text(encoding="utf-8"))}
    cited = {k.strip() for g in re.findall(r"\[@([^\]]+)\]", text) for k in g.split(",")}
    assert cited == refs, (sorted(cited - refs), sorted(refs - cited))


def test_authors_and_orcid():
    meta = json.loads((PAPER / "authors.json").read_text(encoding="utf-8"))
    names = [a["name"] for a in meta["authors"]]
    assert names[0] == "Jorge Luis Flores Turpo" and meta["authors"][0]["orcid"] == "0009-0003-6228-4168"
    assert {"Renato Quispe Vargas": "0009-0005-2367-7852"}.items() <= {a["name"]: a.get("orcid") for a in meta["authors"]}.items()
    assert len(names) == len(set(names))


def test_abstract_length(text, numbers):
    abstract = text.split(":::abstract", 1)[1].split(":::keywords", 1)[0]
    abstract = re.sub(r"\{\{([^}]+)\}\}", lambda m: numbers[m[1]], abstract)
    assert 150 <= len(abstract.split()) <= 250


def test_tables_and_figures_exist():
    for spec in json.loads((PAPER / "tables.json").read_text(encoding="utf-8")).values():
        t = pd.read_csv(RES / "tables" / spec["file"])
        assert len(t.columns) == len(spec["widths"]) and abs(sum(spec["widths"]) - 117) < 1e-9
    for spec in json.loads((PAPER / "figures.json").read_text(encoding="utf-8")).values():
        assert (RES / "figures" / spec["file"]).exists()


# ------------------------------------------------------------------------------------------- registry vs files
def test_sample_totals(numbers):
    s = csv("sample_by_year.csv")
    assert numbers["n_total"] == f"{s.n.sum():,}" == "84,502"
    assert numbers["events_total"] == f"{s.events.sum():,}" == "3,607"


def test_unseen_sample_is_a_subset():
    d = csv("disjoint_sample.csv")
    a, u = d[d.domain == "all"].set_index("year"), d[d.domain == "unseen"].set_index("year")
    assert (u.n <= a.n).all() and (u.events <= a.events).all() and (u.weight_share <= 1 + 1e-12).all()
    assert u.weight_share.is_monotonic_increasing, "coverage grows as training clusters rotate out"


def test_registry_sources_exist():
    src = pd.read_csv(RES / "manuscript_numbers_sources.csv")
    for f in src.source.unique():
        assert (ROOT / f).exists(), f


# ------------------------------------------------------------------------------------------- sentences
def test_overlap_contrasts_compatible_with_zero():
    """'removing them changed discrimination and calibration by amounts compatible with zero'"""
    dd = csv("disjoint_paired_differences.csv")
    d = dd[dd.year.isin([2020, 2021, 2022, 2023])]
    assert ((d.auc_lo < 0) & (d.auc_hi > 0)).all()
    assert ((d.citl_lo < 0) & (d.citl_hi > 0)).all()


def test_under_prediction_2020_2021_and_near_zero_later():
    """'risk was under-predicted in 2020–2021 in both samples' / 'national CITL was close to zero from 2022 to 2025'"""
    m = csv("disjoint_metrics.csv")
    x = m[m.model == "XGB"]
    assert (x[x.year.isin([2020, 2021])].citl_lo > 0).all()
    assert (x[x.year >= 2022].citl.abs() < 0.1).all()


def test_rural_urban_gap_every_year_2022_2025_all_learners():
    """'positive, with an interval excluding zero, in each year from 2022 to 2025' / 'not specific to one learner'"""
    g = csv("area_gaps.csv")
    g = g[(g.domain == "unseen") & (g.contrast == "Rural - Urban") & (g.metric == "citl")]
    yearly = g[(g.model == "XGB") & g.period.isin(["2022", "2023", "2024", "2025"])]
    assert len(yearly) == 4 and (yearly.lo > 0).all()
    pooled = g[g.period == "2022-2025"]
    assert len(pooled) == 3 and (pooled.lo > 0).all()


def test_opposite_signs_and_similar_discrimination():
    """'rural risk was under-predicted and urban risk over-predicted' / 'Discrimination did not differ in the same way'"""
    a = csv("area_metrics.csv")
    a = a[(a.domain == "unseen") & (a.period == "2022-2025") & (a.model == "XGB")].set_index("area")
    assert a.loc["Rural", "citl_lo"] > 0 and a.loc["Urban", "citl_hi"] < 0
    g = csv("area_gaps.csv")
    auc = g[(g.domain == "unseen") & (g.period == "2022-2025") & (g.model == "XGB") & (g.contrast == "Rural - Urban") & (g.metric == "auc")].iloc[0]
    assert auc.lo < 0 < auc.hi


def test_2020_gap_reversed_but_uncertain():
    """'in 2020 urban risk was the more under-predicted ... although its interval included zero'"""
    g = csv("area_gaps.csv")
    r = g[(g.domain == "unseen") & (g.period == "2020") & (g.model == "XGB") & (g.contrast == "Rural - Urban") & (g.metric == "citl")].iloc[0]
    assert r["diff"] < 0 and r.lo < 0 < r.hi
    r21 = g[(g.domain == "unseen") & (g.period == "2021") & (g.model == "XGB") & (g.contrast == "Rural - Urban") & (g.metric == "citl")].iloc[0]
    assert r21.lo < 0 < r21.hi, "'the gap was absent in 2020–2021'"


def test_area_intercept_gap_estimate():
    """The updated area gap interval includes zero and the global update barely shifts the estimate."""
    u = csv("intercept_update.csv")
    gap = u[(u.model == "XGB") & (u.area == "Rural - Urban (CITL gap)")].set_index("variant")
    assert gap.loc["Frozen", "citl_lo"] > 0 and gap.loc["Global intercept", "citl_lo"] > 0
    assert gap.loc["Area-specific intercepts", "citl_lo"] < 0 < gap.loc["Area-specific intercepts", "citl_hi"]
    assert abs(gap.loc["Global intercept", "citl"] - gap.loc["Frozen", "citl"]) < 0.01


def test_persistent_ranked_better_than_incident():
    """'ranked persistent cases almost perfectly ... but incident cases much less well'"""
    g = csv("outcome_type_gaps.csv")
    r = g[(g.score == "XGB") & (g.metric == "auc")].iloc[0]
    assert r.lo > 0


def test_capacity_current_vs_next_year():
    """'XGB minus rule ... for current status' excludes zero; 'did not outperform the one-variable rule' next year"""
    c = csv("capacity_gaps.csv")
    cur = c[(c.outcome == "Current non-enrollment") & (c.period == "2022-2025") & (c.contrast == "XGB - Age-grade distortion") & (c.metric == "recall")].iloc[0]
    nxt = c[c.outcome.str.startswith("Next") & (c.contrast == "XGB - Age-grade distortion") & (c.metric == "recall")].iloc[0]
    assert cur.lo > 0 and nxt.lo < 0 < nxt.hi
    area = c[(c.outcome == "Current non-enrollment") & (c.period == "2022-2025") & (c.contrast == "XGB: rural - urban") & (c.metric == "recall")].iloc[0]
    assert area.lo < 0 < area.hi, "'Recall was similar in rural and urban areas'"


def test_rolling_partitions_cover_unseen_cases():
    folds = csv("rolling_recalibration_folds.csv")
    totals = folds.groupby("year")[["test_n", "test_cases"]].sum()
    unseen = csv("disjoint_sample.csv").query("domain == 'unseen'").set_index("year").loc[totals.index]
    assert (totals.test_n == unseen.n).all() and (totals.test_cases == unseen.events).all()
    assert (folds.cluster_overlap == 0).all()
    assert (folds.fit_years.str.split("-").str[-1].astype(int) == folds.year - 1).all()


def test_rolling_pooled_gap_and_paired_reduction():
    r = csv("rolling_recalibration.csv").set_index("period").loc["2022-2025"]
    assert abs(r.absolute_gap_reduction - (abs(r.frozen_gap) - abs(r.updated_gap))) < 1e-12
    assert r.absolute_gap_reduction_lo > 0
    first = csv("rolling_recalibration.csv").set_index("period").loc["2022"]
    assert first.absolute_gap_reduction < 0


def test_outreach_capacity_preserves_benchmark_and_area_yields():
    summary = csv("capacity_sensitivity.csv")
    ten = summary[summary.capacity.eq(0.10)].set_index("score")
    original = csv("capacity_screening.csv").query("period == '2022-2025'").set_index("score")
    for metric in ("recall", "precision", "recall_lo", "recall_hi"):
        assert (ten[metric] - original[metric]).abs().max() < 1e-12
    assert (summary.yield_rural + summary.yield_urban - summary.precision).abs().max() < 1e-12
    differences = csv("capacity_sensitivity_gaps.csv").query("contrast == 'XGB - Age-grade distortion'")
    assert (differences.recall_lo > 0).all()
