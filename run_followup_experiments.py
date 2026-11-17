"""Evaluate time-only and prior-score forecasts on the fixed patient folds.

The prior-score model requires clinical history unavailable to the Kaggle API.
Run: python run_followup_experiments.py PATH_TO_COMPETITION_DATA
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = [f'updrs_{i}' for i in range(1, 5)]
HORIZONS = [0, 6, 12, 24]


def load_forecasts(data_dir, fold_file):
    keys = ['patient_id', 'visit_month']
    samples = pd.read_csv(data_dir / 'train_proteins.csv', usecols=keys).drop_duplicates()
    clinical = pd.read_csv(data_dir / 'train_clinical_data.csv', usecols=keys + TARGETS)
    if fold_file is not None:
        folds = pd.read_csv(fold_file)
    else:
        patients = sorted(map(int, clinical.patient_id.unique()))
        random.Random(4486).shuffle(patients)
        folds = pd.DataFrame({'patient_id': patients,
                              'validation_fold': [i % 5 + 1 for i in range(len(patients))]})
    assert folds.patient_id.is_unique and set(folds.patient_id) == set(clinical.patient_id)
    samples = samples.sort_values(keys)
    positive_month = samples.visit_month.where(samples.visit_month.gt(0), np.inf)
    # The first observable positive month remains unknown until a visit occurs.
    first = positive_month.groupby(samples.patient_id).cummin()
    assert (first >= 0).all()
    assert (first[np.isfinite(first)] <= samples.visit_month[np.isfinite(first)]).all()
    samples['timing'] = np.select([first.lt(12), first.eq(12)], ['early', 'annual'], default='unknown')
    samples = samples.merge(folds, on='patient_id', validate='many_to_one')
    forecasts = pd.concat(
        [samples.assign(horizon=h, target_month=samples.visit_month + h) for h in HORIZONS],
        ignore_index=True,
    )
    return forecasts.merge(clinical.rename(columns={'visit_month': 'target_month'}),
                           on=['patient_id', 'target_month'], validate='many_to_one')


def loss(y, p):
    p = np.maximum(p, 0)
    return 200 * np.abs(y - p) / (y + p + 2)

def distance(train, test, column, scale):
    diff = test[column].to_numpy()[:, None] - train[column].to_numpy()
    if scale is None:
        return (diff != 0).astype(float)
    return np.abs(diff) / scale

def add_prior_scores(data, clinical):
    visits = data[['patient_id', 'visit_month']].drop_duplicates()
    visits = visits.sort_values('visit_month')
    for target in TARGETS:
        history = clinical[['patient_id', 'visit_month', target]].dropna().rename(
            columns={'visit_month': f'last_month_{target}', target: f'prior_{target}'})
        month = f'last_month_{target}'
        visits = pd.merge_asof(visits, history.sort_values(month), left_on='visit_month', right_on=month,
                               by='patient_id', allow_exact_matches=False)
        known = visits[month].notna()
        assert (visits.loc[known, month] < visits.loc[known, 'visit_month']).all()
        visits[f'prior_gap_{target}'] = visits.visit_month - visits[month]
    return data.merge(visits, on=['patient_id', 'visit_month'], validate='many_to_one')

def evaluate(data):
    rows = []
    for fold in range(1, 6):
        train, valid = data.loc[data.validation_fold.ne(fold)], data.loc[data.validation_fold.eq(fold)]
        assert not set(train.patient_id) & set(valid.patient_id)
        for target in TARGETS:
            fit = train.dropna(subset=[target]).reset_index(drop=True)
            test = valid.dropna(subset=[target]).reset_index(drop=True)
            feature = f'prior_{target}'
            y, truth = fit[target].to_numpy(), test[target].to_numpy()
            choices = np.arange(int(y.max()) + 1)
            matrix = loss(y[:, None], choices)
            d = distance(fit, test, 'target_month', 18) + distance(fit, test, 'target_offyear', None)
            fallback = choices[(np.exp(-4 * d) @ matrix).argmin(axis=1)]
            for h in HORIZONS:
                selected = test.horizon.eq(h).to_numpy()
                rows.append(('Target calendar only', fold, target, h, selected.sum(),
                             loss(truth[selected], fallback[selected]).sum(), 0))
            known_train = fit[feature].notna().to_numpy()
            known_test = test[feature].notna().to_numpy()
            ft = fit.loc[known_train]
            tt = test.loc[known_test]
            gap = f'prior_gap_{target}'
            temporal = (distance(ft, tt, 'horizon', 12) + distance(ft, tt, gap, 18)
                        + 0.25 * distance(ft, tt, 'target_offyear', None))
            scale = [2, 2, 6, 1][TARGETS.index(target)]
            previous = distance(ft, tt, feature, scale)
            decay = 4
            pred = fallback.copy()
            weights = np.exp(-decay * (previous + temporal))
            pred[known_test] = choices[(weights @ matrix[known_train]).argmin(axis=1)]
            for h in HORIZONS:
                selected = test.horizon.eq(h).to_numpy()
                rows.append(('Prior UPDRS weighted forecast', fold, target, h, selected.sum(),
                             loss(truth[selected], pred[selected]).sum(), known_test[selected].sum()))
            pred = fallback.copy()
            pred[known_test] = tt[feature]
            for h in HORIZONS:
                selected = test.horizon.eq(h).to_numpy()
                rows.append(('Prior UPDRS carry-forward', fold, target, h, selected.sum(),
                             loss(truth[selected], pred[selected]).sum(), known_test[selected].sum()))
    return pd.DataFrame(rows, columns=['model', 'fold', 'target', 'horizon', 'n', 'error', 'history_n'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--folds', type=Path, help='Optional existing patient fold assignments.')
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    forecasts = load_forecasts(args.data, args.folds)
    forecasts['target_offyear'] = forecasts.target_month.mod(12).ne(0).astype(int)
    clinical = pd.read_csv(args.data / 'train_clinical_data.csv')
    detail = evaluate(add_prior_scores(forecasts, clinical))
    args.out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.out / 'followup_cv_breakdown.csv', index=False)
    summary = detail.groupby('model', sort=False)[['n', 'error', 'history_n']].sum()
    summary['smape_plus_1'] = summary.error / summary.n
    summary.to_csv(args.out / 'followup_cv_summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
