"""Step 12 - Fit frozen 2017-2019 models and compare later surveys with and without shared clusters.

The three models are refitted once on 2017-2019 with the hyper-parameters selected by nested grouped
cross-validation in that period (results/metrics/hyperparameters.json); tuning is not repeated. Every year
2020-2025 is evaluated in full and in its subset of CONGLOME codes absent from training ("unseen").
Replicate weights: Rao-Wu rescaled bootstrap over the annual frame of released clusters grouped by ESTRATO,
shared by both evaluation samples (paired differences), conditional on the fitted models.

Outputs: <output>/disjoint_sample.csv, disjoint_metrics.csv, disjoint_paired_differences.csv, disjoint_run.json
         data/processed/frozen_predictions.parquet (person-level, local only, read by step 13)
"""
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FEATURES, MET_DIR, PROC_DIR, SEED, TEST_YEARS, TRAIN_YEARS
from src.evaluation.metrics import auc_ap, brier, citl, summarize, wmean
from src.modeling.models import MODELS, fit_model, predict
from src.validation.bootstrap import replicate_weights


def metrics(y, predictions, weights):
    auc, ap = auc_ap(y, predictions, weights, chunk=100)
    intercepts = np.concatenate([citl(y, predictions, weights[i:i + 100])
                                 for i in range(0, len(weights), 100)])
    return dict(auc=auc, ap=ap, citl=intercepts, brier=brier(y, predictions, weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=Path(__file__).resolve().parents[1] / 'results' / 'iciccds2027')
    parser.add_argument('--replicates', type=int, default=1000)
    args = parser.parse_args()
    d = pd.read_parquet(PROC_DIR / 'analytic.parquet')
    frame = pd.read_parquet(PROC_DIR / 'survey_design_frame.parquet')
    settings = json.loads((MET_DIR / 'hyperparameters.json').read_text())
    train = d[d.year.isin(TRAIN_YEARS)]
    seen = set(train.conglome)
    frozen = {name: fit_model(name, settings[name + '_uw']['final'], train[FEATURES], train.y)
              for name in MODELS}
    print('Frozen models fitted', flush=True)
    preds = pd.DataFrame({f'p_{name}': predict(model, d[FEATURES]) for name, model in frozen.items()}, index=d.index)
    preds['seen_cluster'] = d.conglome.isin(seen).to_numpy()
    preds.to_parquet(PROC_DIR / 'frozen_predictions.parquet')
    rows, samples, deltas = [], [], []
    for year in TEST_YEARS:
        g = d[d.year == year]
        current = frame.loc[frame.year == year, ['conglome', 'estrato']].drop_duplicates()
        current = current.assign(conglome=current.conglome.astype(str).str.strip())
        if current.conglome.duplicated().any() or current.estrato.isna().any():
            raise ValueError(f'Ambiguous annual cluster design codes in {year}')
        if current.groupby('estrato').size().min() < 2:
            raise ValueError(f'Singleton stratum in {year}')
        pos = pd.Series(np.arange(len(current)), index=current.conglome)
        take = g.conglome.map(pos).to_numpy(dtype=int)
        factor = replicate_weights(np.ones(len(current)), current.estrato, current.conglome,
                                   args.replicates, SEED + year)
        weights = g.factora07.to_numpy(dtype=float)
        y = g.y.to_numpy()
        W = factor[:, take] * weights[None, :]
        unseen = (~g.conglome.isin(seen)).to_numpy()
        assert set(g.loc[unseen, 'conglome']).isdisjoint(seen)
        assert unseen.any() and np.unique(y[unseen]).size == 2
        domains = {'all': np.ones(len(g), dtype=bool), 'unseen': unseen}
        sample_by_domain = {}
        for domain, m in domains.items():
            sample = dict(year=year, domain=domain, n=int(m.sum()), events=int(y[m].sum()),
                          clusters=int(g.loc[m, 'conglome'].nunique()), weight_share=weights[m].sum() / weights.sum(),
                          prevalence=float(wmean(y[m], weights[m])[0]), rural_share=float(wmean(g.rural.to_numpy()[m], weights[m])[0]))
            samples.append(sample)
            sample_by_domain[domain] = sample
        for name, model in frozen.items():
            p = predict(model, g[FEATURES])
            series = {}
            for domain, m in domains.items():
                series[domain] = metrics(y[m], p[m], W[:, m])
                rows.append(dict(sample_by_domain[domain], model=name, **summarize(series[domain])))
            deltas.append(dict(year=year, model=name, **summarize({
                metric: series['unseen'][metric] - series['all'][metric] for metric in series['all']})))
        print(f'{year}: {int(unseen.sum())}/{len(g)} observations retained; {int(y[unseen].sum())} events', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / 'disjoint_metrics.csv', index=False)
    pd.DataFrame(samples).to_csv(args.output / 'disjoint_sample.csv', index=False)
    pd.DataFrame(deltas).to_csv(args.output / 'disjoint_paired_differences.csv', index=False)
    meta = dict(python=sys.version.split()[0], train_n=len(train), train_events=int(train.y.sum()), train_clusters=len(seen),
                analytic_n=len(d), analytic_events=int(d.y.sum()), seed=SEED, replicates=args.replicates,
                parameters={k: settings[k + '_uw']['final'] for k in MODELS},
                versions={name: importlib.metadata.version(name) for name in
                          ('numpy', 'pandas', 'pyreadstat', 'pyarrow', 'scikit-learn', 'xgboost-cpu')})
    (args.output / 'disjoint_run.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
