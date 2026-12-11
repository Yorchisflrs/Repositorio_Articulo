# Changelog

## 3.0.0 - 2026-12-11

Version submitted to ICICCDS 2027 (Track 3, Data Science & Big Data Analytics).

### New analyses
- Cluster-disjoint temporal validation (`scripts/12_disjoint_temporal.py`): the frozen 2017-2019 models are
  evaluated in 2020-2025 on all records and on records from clusters (CONGLOME) never seen in training, with
  the share of population weight kept and paired unseen-minus-all differences on shared bootstrap replicates.
- Rural-urban calibration in unseen clusters (`scripts/13_area_calibration_unseen.py`): annual and pooled
  2022-2025 metrics by area, paired rural-minus-urban gaps for every model, reliability deciles, an area-specific
  intercept update (fit 2022-2023, evaluated 2024-2025), persistent vs incident outcome (2021-2025), next-year
  outcome on the person panel, and screening at a fixed capacity of 10% against an age-grade distortion rule.
- Analysis rules fixed in `configs/config.json` (`revision`) before the area analysis.

### Reproducibility
- `bash run_all.sh` runs the whole study; `scripts/00_download_enaho.py` downloads the 45 ENAHO archives and
  verifies each Stata file against `data/DATA_MANIFEST.csv`; `--outputs` rebuilds tables, figures and
  `RESULTS.md` without microdata.
- `scripts/14_iciccds_outputs.py` writes the tables, figures, `RESULTS.md` and the number registry
  (`results/iciccds2027/manuscript_numbers.json` with the source of every number).
- Step 12 reproduces the cluster-disjoint results of the review round of November 2026 to within 1e-15.
- Requirements pinned for Python 3.12 (`requirements.txt`); the pins of the archived pipeline are kept in
  `requirements-archived-pipeline.txt`.

### Paper
- New manuscript in `paper/` (Springer T1-book Word template), built with `python paper/build_paper.py --pdf`
  from `manuscript.md`, `references.json` and `authors.json`. The IEEE manuscript of version 2 was removed.
- Author list and ORCID iDs updated (`CITATION.cff`, `paper/authors.json`).

## 2.0.0 - 2026-11-16

Full reconstruction of the analysis. The original project is kept unchanged in `legacy/`.

### Scope of the claims
- The outcome is now described as current non-enrollment (a prevalent condition), not as dropout or early
  warning. Item P303 shows that about two in three non-enrolled adolescents were already out of school the
  year before.
- New outcome-validity analysis: persistent and incident non-enrollment evaluated separately, a model
  trained on the incident outcome, and a prospective outcome one year ahead built with the person panel code.

### Statistical design
- Rao-Wu rescaled bootstrap with 1,000 replicates, clusters resampled within strata, for every metric
  (the original resampled clusters ignoring strata, 200 replicates, discrimination metrics only).
- All comparisons between models, strategies and groups are paired on the same replicate weights.
- Nested grouped cross-validation (5 outer, 3 inner folds); groups are cluster codes pooled across years.
- Flagging threshold taken from out-of-fold predictions (the original used in-sample predictions).
- Each model trained with and without survey weights and compared.
- Same-year reference model to separate a harder year from a stale model.
- Updating experiment with a common fitting set (2022-2024) and a rolling-origin design.
- Subgroup audit with intervals, paired gaps, a minimum of 50 events per group and three periods.
- SHAP by predictor family with stability over 30 cluster-bootstrap refits and permutation importance.
- Ablation with explicitly defined predictor sets and a single-variable benchmark.
- Two-sided bootstrap p-values are undefined (not 2.0) when two metrics are identical by construction.

### Data
- Pipeline starts from the household roster; join audit and sample-flow table written to disk.
- Expenditure quintiles computed with weights within year and a stable ordering (3 of 84,502 values differ
  from the original).
- Validation tables: value labels by year, month artefact, internet item, interview mode, design structure,
  overlap of test years with the training period through the panel.

### Engineering
- Code organised as a package (`src/`) with ten numbered scripts, one configuration file, relative paths,
  pinned requirements and unit tests.
- One seed with per-script offsets; no shared global random state.
- Tables, figures and every number of the manuscript are generated from result files
  (`scripts/10_generate_outputs.py`, `paper/generated/numbers.tex`, `results/tables/manuscript_numbers.csv`).

### Manuscript
- Rewritten around the new results; random forest reported next to the other two models with the same
  metrics; references moved to BibTeX and limited to verified entries.

## 1.1.0 - 2026-11 (previous review)
- Three rounding errors fixed in the text; reference list completed and two mis-attributed citations
  corrected; Spanish version aligned with the English one.

## 1.0.0 - original project
- Nine scripts, seven result tables, five figures and the first manuscript (kept in `legacy/`).
