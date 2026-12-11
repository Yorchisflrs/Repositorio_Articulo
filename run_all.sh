#!/usr/bin/env bash
# Reproduce every result, table and figure of the ICICCDS 2027 paper from the INEI microdata.
#
#   bash run_all.sh            # download + verify ENAHO, rebuild sample, refit, evaluate, tables, figures, tests
#   bash run_all.sh --offline  # same, using zips already placed in data/zips/ (see data/README_DATA.md)
#   bash run_all.sh --outputs  # no microdata needed: rebuild tables, figures, RESULTS.md and the paper from results/
#
# Time on a 4-core machine: about 2 minutes for steps 01-02 (plus the download), 1 minute for step 12, 15 minutes for step 13.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1

if [[ "${1:-}" != "--outputs" ]]; then
  python scripts/00_download_enaho.py ${1:+$1}   # verifies the 45 Stata files against data/DATA_MANIFEST.csv
  python scripts/01_prepare_data.py              # read and join the five ENAHO modules per year
  python scripts/02_harmonize_data.py            # harmonise variables; analytic sample (84,502 person-years)
  python scripts/12_disjoint_temporal.py         # frozen 2017-2019 models; full vs unseen clusters, 2020-2025
  python scripts/13_area_calibration_unseen.py   # rural-urban calibration, outcome types, panel, fixed capacity
  python scripts/15_calibrator_overlap.py        # sensitivity excluding clusters used at either fit stage
  python scripts/16_rolling_and_capacity.py      # rolling recalibration and multiple outreach capacities
fi
python scripts/14_iciccds_outputs.py             # tables, figures, RESULTS.md, manuscript numbers
python -m pytest -q tests                        # unit tests and paper-vs-results consistency checks
if command -v soffice >/dev/null 2>&1; then      # the paper: Word always, PDF when LibreOffice is installed
  python paper/build_paper.py --pdf
else
  python paper/build_paper.py
fi
echo "Done. Open RESULTS.md, results/iciccds2027/ and paper/build/."
