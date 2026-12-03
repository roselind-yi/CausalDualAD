"""Checkpoint-fixed scoring sensitivity, not model or threshold selection."""
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from .ablation import AblationDualPathModel
from .data import load_mv_dataset


def aggregate_windows(values, starts, length, mode):
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int64)
    for row, start in zip(values, starts):
        stop = start + len(row)
        total[start:stop] += row if mode == 'pointwise' else row.max()
        count[start:stop] += 1
    return total, count


@torch.no_grad()
def score(model, data):
    totals = {key: np.zeros(len(data)) for key in ('pointwise', 'max_full')}
    count = np.zeros(len(data), dtype=np.int64)
    starts = np.arange(len(data) - 63)
    for offset in range(0, len(starts), 256):
        indices = starts[offset:offset + 256]
        x = torch.from_numpy(np.stack([data[s:s + 64] for s in indices]))
        values = model(x)['fused_score'].numpy()
        assert np.isfinite(values).all()
        for mode in totals:
            sums, counts = aggregate_windows(values, indices, len(data), mode)
            totals[mode] += sums
        count += counts
    assert (count > 0).all()
    return {key: value / count for key, value in totals.items()}


def main():
    torch.set_num_threads(4)
    root = Path('results/bachelor_scoring_diagnostic_v2')
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ('MSL', 'PSM'):
        source = Path('results/bachelor_reconstruction_v2') / name
        record = json.loads((source / 'result.json').read_text(encoding='utf-8'))
        train, test, labels = load_mv_dataset(name, 'data')
        prep = record['preprocessing']
        def transform(x):
            filled = np.where(np.isfinite(x), x, np.array(prep['median']))
            return np.clip((filled - prep['mean']) / prep['std'], -5, 5).astype(np.float32)
        model = AblationDualPathModel(record['config']).eval()
        checkpoint = torch.load(source / 'model.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state'])
        cal = score(model, transform(train[record['calibration'][0]:]))
        scores = score(model, transform(test))
        original = np.load(source / 'scores.npz')
        replay_error = float(np.max(np.abs(scores['max_full'] - original['scores'])))
        calibration_error = float(np.max(np.abs(cal['max_full'] - original['calibration_scores'])))
        assert replay_error == 0 and calibration_error == 0
        for mode in scores:
            threshold = float(np.quantile(cal[mode], .99))
            pred = scores[mode] > threshold
            p, r, f, _ = precision_recall_fscore_support(labels, pred, average='binary', zero_division=0)
            row = dict(dataset=name, mode=mode, threshold=threshold, precision=float(p), recall=float(r),
                       f1=float(f), auroc=float(roc_auc_score(labels, scores[mode])),
                       ap=float(average_precision_score(labels, scores[mode])),
                       false_positives=int(((labels == 0) & pred).sum()),
                       false_negatives=int(((labels == 1) & ~pred).sum()),
                       max_full_replay_error=replay_error, calibration_replay_error=calibration_error)
            rows.append(row)
            np.savez_compressed(root / f'{name}_{mode}.npz', scores=scores[mode], labels=labels,
                                predicted=pred, calibration_scores=cal[mode])
            print(json.dumps(row), flush=True)
    (root / 'summary.json').write_text(json.dumps(dict(
        purpose='scoring sensitivity only; no test-based deployment rule selection',
        rows=rows), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
