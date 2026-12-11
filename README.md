# Cluster-disjoint temporal validation of school non-enrollment models in Peru

Code, aggregate results and manuscript source for the paper

> **Cluster-Disjoint Temporal Validation Reveals a Rural–Urban Calibration Gap in School Non-Enrollment
> Prediction in Peru.** Jorge Luis Flores Turpo ([ORCID 0009-0003-6228-4168](https://orcid.org/0009-0003-6228-4168)),
> Milton Flores Flores, Renato Quispe Vargas ([ORCID 0009-0005-2367-7852](https://orcid.org/0009-0005-2367-7852)),
> Nelson Catunta Huisa, Kemelly Shanell Ilaquita Pariapaza and Eva Ruth Mamani Josec. Universidad Nacional del
> Altiplano, Puno, Peru. Prepared for ICICCDS 2027, Track 3 (Data Science & Big Data Analytics).

Models of adolescent school non-enrollment trained on Peru's National Household Survey (ENAHO) 2017–2019 are
frozen and evaluated in every year from 2020 to 2025, both on all records and on records from sampling clusters
never seen in training. Intervals use 1,000 shared Rao–Wu cluster bootstrap replicates within strata for paired comparisons.

## Results at a glance

**[RESULTS.md](RESULTS.md)** contains the seven tables and two figures, with supplementary results for the
eight-page manuscript.

![Figure 1](results/iciccds2027/figures/figure_1_temporal.png)
![Figure 2](results/iciccds2027/figures/figure_2_area_calibration.png)

1. Excluding training clusters retained 48.3% of the 2020 evaluation weight. The paired change in XGBoost
   ROC-AUC was −0.019 (95% CI [−0.056, 0.018]).
2. From 2022 to 2025, overall calibration masked rural underprediction and urban overprediction. Rolling, held-out cluster updates reduced the pooled gap, with different results across years. The fixed update sensitivity used fewer cases and had wide intervals.
3. XGBoost reached more current cases than the age-grade distortion rule at 5%, 10% and 20% contact capacity. Its comparative advantage for next-year non-enrollment at 10% remained uncertain.

## Reproduce everything in three steps

```bash
git clone https://github.com/Yorchisflrs/Repositorio_Articulo.git && cd Repositorio_Articulo
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt   # Python 3.12
bash run_all.sh
```

`run_all.sh` downloads the 45 public ENAHO files from INEI, checks each Stata file against the SHA-256 in
`data/DATA_MANIFEST.csv`, rebuilds the sample, refits the frozen models, runs every analysis, writes the tables,
the figures, [RESULTS.md](RESULTS.md) and the number registry of the paper, and runs the tests. It takes about
20 minutes on a 4-core machine (the bootstrap of step 13 takes most of it).

| Command | What it does | Needs microdata | Time |
|---|---|---|---|
| `bash run_all.sh` | full pipeline, downloading ENAHO from INEI | downloads it | ~20 min |
| `bash run_all.sh --offline` | full pipeline from zips already in `data/zips/` (if the INEI site is slow) | yes | ~20 min |
| `bash run_all.sh --outputs` | tables, figures, `RESULTS.md` and tests from the committed result files | no | < 1 min |
| `python paper/build_paper.py --pdf` | the paper (Word, and PDF with LibreOffice) from the result files | no | < 1 min |

To check a single number of the paper, look it up in `results/iciccds2027/manuscript_numbers.json`; the file
`results/iciccds2027/manuscript_numbers_sources.csv` gives the result file it comes from.

## What each step does

| Step | Script | Output |
|---|---|---|
| 0 | `scripts/00_download_enaho.py` | `data/raw/<year>/*.dta`, verified against the manifest |
| 1 | `scripts/01_prepare_data.py` | five ENAHO modules joined per year (person level, kept local) |
| 2 | `scripts/02_harmonize_data.py` | harmonised predictors and the analytic sample: 84,502 person-years, 3,607 cases |
| 12 | `scripts/12_disjoint_temporal.py` | frozen models; coverage and metrics in all vs unseen clusters, 2020–2025 |
| 13 | `scripts/13_area_calibration_unseen.py` | rural–urban calibration, intercept update, outcome types, panel, fixed capacity |
| 15 | `scripts/15_calibrator_overlap.py` | sensitivity excluding clusters from both model training and recalibration |
| 16 | `scripts/16_rolling_and_capacity.py` | rolling cluster-held-out recalibration and capacity sensitivity |
| 14 | `scripts/14_iciccds_outputs.py` | tables, figures, `RESULTS.md`, `manuscript_numbers.json` |

The analysis rules (minimum of 20 cases per evaluated cell, 50 for stable slopes, rural definition, pooled years,
contact capacities, update and evaluation years) are fixed in `configs/config.json` under `revision` and are
documented in [docs/methodology.md](docs/methodology.md).

## Repository layout

```
run_all.sh                  one command for the whole study
configs/config.json         years, seed, grids, bootstrap replicates and the pre-specified analysis rules
src/                        package: data access, features, models, validation, calibration, metrics
scripts/00-02, 12-16        the pipeline of the paper (above)
scripts/03-10               the earlier analysis of the same data (archived, see below)
results/iciccds2027/        every aggregate result of the paper, its tables/ and figures/
paper/                      manuscript.md, references.json, authors.json, build_paper.py, Springer template
paper/build/                the compiled paper (.docx and .pdf)
tests/                      unit tests and checks that the paper and RESULTS.md match the result files
data/                       README_DATA.md and DATA_MANIFEST.csv only: no microdata in the repository
docs/                       methodology, data dictionary, harmonisation, reproducibility
legacy/                     the original project scripts and tables, unchanged
```

## Traceability

The paper contains no hand-typed statistics. `paper/manuscript.md` prints every number through a `{{key}}`
placeholder that `paper/build_paper.py` fills from `results/iciccds2027/manuscript_numbers.json`; the build stops
if a key is missing, if a citation has no reference or if a reference is never cited. `tests/` checks that the
committed tables, figures, number registry and RESULTS.md agree with the result files.

## Earlier analysis (archived)

Scripts `03`–`10` and the files in `results/metrics/`, `results/tables/` and `results/figures/` belong to an
earlier version of this study (nested grouped cross-validation, recalibration, subgroup audit, SHAP, ablation).
The hyperparameters selected there are the ones refitted in step 12. They are kept for transparency and can be
rerun with `requirements-archived-pipeline.txt`; the paper does not depend on them.

## Data and ethics

ENAHO microdata are public and free at <https://proyectos.inei.gob.pe/microdatos/> (modules 100, 200, 300,
612 and Sumaria, 2017–2025). They are released by INEI without names or direct identifiers and are not
redistributed here; `.gitignore` keeps raw files and every person-level derivative out of version control.
Only aggregate results are published. See [data/README_DATA.md](data/README_DATA.md).

## Citation and license

Cite the paper as in [CITATION.cff](CITATION.cff). The license is pending ([LICENSE_PENDING.md](LICENSE_PENDING.md)).
