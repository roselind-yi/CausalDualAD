"""Fixed full-test statistical controls; independent of legacy neural scoring."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .data import load_mv_dataset


def main():
    root = Path('results/bachelor_statistics_v2')
    root.mkdir(parents=True, exist_ok=True)
    for name in ('MSL', 'PSM'):
        train, test, labels = load_mv_dataset(name, 'data')
        assert len(test) == len(labels) and set(np.unique(labels)) <= {0, 1}
        n = len(train)
        fit_end, val_end = int(n * .70), int(n * .85)
        fit = np.where(np.isfinite(train[:fit_end]), train[:fit_end], np.nan)
        median = np.nanmedian(fit, axis=0)
        if not np.isfinite(median).all():
            raise ValueError('Nonfinite training median')
        def fill(x):
            return np.where(np.isfinite(x), x, median).astype(np.float64)
        fit = fill(fit)
        mean, std = fit.mean(axis=0), fit.std(axis=0)
        std = np.where(std < 1e-8, 1., std)
        cal_z = (fill(train[val_end:]) - mean) / std
        test_z = (fill(test) - mean) / std
        hashes = {}
        for path in sorted((Path('data') / name).iterdir()):
            if path.is_file() and path.suffix in ('.npy', '.csv'):
                hashes[path.name] = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        for method in ('mean_squared_z', 'max_squared_z'):
            reduce = np.mean if method.startswith('mean') else np.max
            cal_scores = reduce(cal_z ** 2, axis=1)
            scores = reduce(test_z ** 2, axis=1)
            assert np.isfinite(scores).all() and np.isfinite(cal_scores).all()
            threshold = float(np.quantile(cal_scores, .99))
            pred = scores > threshold
            p, r, f, _ = precision_recall_fscore_support(labels, pred, average='binary', zero_division=0)
            fp = int(((labels == 0) & pred).sum())
            record = dict(dataset=name, method=method, fit=[0, fit_end], validation=[fit_end, val_end],
                          calibration=[val_end, n], test=[0, len(test)], threshold=threshold,
                          threshold_rule='calibration quantile .99; strict greater than',
                          precision=float(p), recall=float(r), f1=float(f), false_positives=fp,
                          false_negatives=int(((labels == 1) & ~pred).sum()),
                          false_positive_rate=fp / int((labels == 0).sum()),
                          auroc=float(roc_auc_score(labels, scores)), ap=float(average_precision_score(labels, scores)),
                          anomaly_ratio=float(labels.mean()), training_missing=int((~np.isfinite(train)).sum()),
                          imputation_median=median.tolist(), mean=mean.tolist(), std=std.tolist(), sha256=hashes)
            out = root / f'{name}_{method}'
            out.mkdir(exist_ok=True)
            (out / 'result.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
            np.savez_compressed(out / 'scores.npz', scores=scores, labels=labels, predicted=pred, calibration_scores=cal_scores)
            print(name, method, 'F1=', f, 'AUROC=', record['auroc'], flush=True)


if __name__ == '__main__':
    main()
