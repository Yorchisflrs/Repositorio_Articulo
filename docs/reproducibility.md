# Reproducibility

Every number, table and figure of the ICICCDS 2027 paper is produced by `bash run_all.sh`. No statistic in the
paper is typed by hand: `scripts/14_iciccds_outputs.py` writes `results/iciccds2027/manuscript_numbers.json`
(with the source file of each number in `manuscript_numbers_sources.csv`) and `paper/build_paper.py` fills the
`{{key}}` placeholders of `paper/manuscript.md` from it.

## Environment

The results were obtained with Python 3.12 on Linux x86-64 (4 cores, 16 GB of memory) and the package versions
pinned in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`environment.yml` creates the same environment with conda. Building the PDF of the paper also needs
LibreOffice (`soffice`); without it, open `paper/build/*.docx` in Word and export it.

## Data

`python scripts/00_download_enaho.py` downloads the 45 ENAHO archives listed in `data/DATA_MANIFEST.csv`,
extracts the Stata files to `data/raw/<year>/` and verifies their SHA-256. If the INEI portal refuses scripted
downloads, save the zips with a browser into `data/zips/` and use `--offline` (see `data/README_DATA.md`).

## Running the pipeline

```bash
bash run_all.sh               # or, step by step:
python scripts/00_download_enaho.py          # download and verify the microdata
python scripts/01_prepare_data.py            # read and join the five modules; persons aged 10-18
python scripts/02_harmonize_data.py          # harmonise variables; analytic sample (84,502 person-years)
python scripts/12_disjoint_temporal.py       # frozen models; all vs unseen clusters, 2020-2025
python scripts/13_area_calibration_unseen.py # area calibration, update, outcome types, panel, capacity
python scripts/15_calibrator_overlap.py      # area update on clusters held out from both fitting stages
python scripts/16_rolling_and_capacity.py   # annual rolling fits and pooled outreach capacity sensitivity
python scripts/14_iciccds_outputs.py         # tables, figures, RESULTS.md, manuscript numbers
python -m pytest -q tests                    # unit tests and consistency checks
python paper/build_paper.py --pdf            # the paper (Word and PDF)
```

Approximate run times on the machine above: steps 00-02 about 2 minutes (plus the download), step 12 about
1 minute, step 13 about 15 minutes and step 16 about a minute. Step 14 and the paper build take a few seconds.

Without the microdata, `bash run_all.sh --outputs` rebuilds the tables, figures, `RESULTS.md` and the number
registry from the committed result files and runs the tests.

## Determinism

One seed (`configs/config.json`, `seed = 2026`) drives every random step. The bootstrap of each test year uses
seed 2026 + year, and each pooled period its own fixed offset, so the replicate weights are identical across
runs and shared by all models, samples and areas. With the pinned versions the outputs are identical between
runs on the same machine (two complete runs from the raw files agreed to within 4e-16, i.e. floating-point rounding; only bootstrap
p-values of differences that are zero by construction, such as unseen minus all in 2024, can change). Across
machines, tree ensembles can differ in the last decimals; the conclusions do not depend on them.

## Earlier analysis

Scripts `03`-`10` reproduce the earlier analysis of the same data (nested cross-validation, recalibration,
subgroup audit, SHAP, ablation), whose aggregate results are kept in `results/metrics/`, `results/tables/` and
`results/figures/`. They were run with Python 3.13 and the pins in `requirements-archived-pipeline.txt`. Step 12
reuses the hyperparameters selected there (`results/metrics/hyperparameters.json`).

## Known limits of reproducibility

INEI occasionally republishes microdata files. If a checksum differs from the manifest, step 00 stops and names
the file; small differences in counts are then possible. The microdata cannot be redistributed with this
repository; they are public and free of charge at the INEI portal.
