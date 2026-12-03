"""Bounded reconstruction experiment v2, with checkpoint score replay."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .ablation import AblationDualPathModel
from .config import default_config
from .data import load_mv_dataset
from .trainer import UCRTrainer


def main():
    torch.set_num_threads(4)
    root = Path('results/bachelor_reconstruction_v2')
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(datasets=['MSL', 'PSM'], split=[.70, .85, 1.], test='full',
                    seed=42, epochs=15, patience=5, window=64, hidden=48,
                    max_train_windows=6000, max_validation_windows=2000,
                    imputation='fit channel median', normalization='fit mean/std; clip [-5,5]',
                    score='raw reconstruction; max pool; full assignment',
                    threshold='calibration quantile .99; strict greater-than',
                    scope='local converted data; provenance and entity boundaries unverified')
    manifest = root / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Protocol changed; use new output directory')
    manifest.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for name in protocol['datasets']:
        out = root / name
        if (out / 'result.json').exists():
            continue
        train, test, y = load_mv_dataset(name, 'data')
        assert len(test) == len(y) and set(np.unique(y)) == {0, 1}
        a, b = int(len(train) * .7), int(len(train) * .85)
        raw_fit = np.where(np.isfinite(train[:a]), train[:a], np.nan)
        median = np.nanmedian(raw_fit, axis=0)
        assert np.isfinite(median).all()
        def fill(x):
            return np.where(np.isfinite(x), x, median).astype(np.float64)
        filled = fill(raw_fit)
        mean, std = filled.mean(axis=0), filled.std(axis=0)
        std = np.where(std < 1e-8, 1., std)
        def transform(x):
            return np.clip((fill(x) - mean) / std, -5, 5).astype(np.float32)
        fit, val, cal, x = transform(train[:a]), transform(train[a:b]), transform(train[b:]), transform(test)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        config = default_config()
        config['model_params'].update(n_features=fit.shape[1], window_size=64, hidden_dim=48,
            num_layers=1, temporal_prototypes=True, prototype_scales=[1], prototypes_per_scale=8,
            disable_prototype=True, disable_uncertainty_loss=True, use_fixed_weights=True,
            decoder_activation='linear')
        trainer = UCRTrainer(AblationDualPathModel(config), device='cpu')
        losses, validation = trainer.train(fit, epochs=15, batch_size=128, window_size=64,
            val_data=val, patience=5, max_train_windows=6000, max_val_windows=2000)
        out.mkdir(exist_ok=True)
        trainer.save_model(str(out / 'model.pth'))
        cal_scores = trainer.detect_anomalies(cal, window_size=64)
        scores = trainer.detect_anomalies(x, window_size=64)
        assert np.isfinite(scores).all() and np.isfinite(cal_scores).all()
        threshold = float(np.quantile(cal_scores, .99))
        pred = scores > threshold
        p, r, f, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
        restored = UCRTrainer(AblationDualPathModel(config), device='cpu')
        restored.load_model(str(out / 'model.pth'))
        replay = restored.detect_anomalies(x, window_size=64)
        replay_cal = restored.detect_anomalies(cal, window_size=64)
        error = float(np.max(np.abs(replay - scores)))
        cal_error = float(np.max(np.abs(replay_cal - cal_scores)))
        assert error == 0 and cal_error == 0
        np.savez_compressed(out / 'scores.npz', scores=scores, labels=y, predicted=pred, calibration_scores=cal_scores)
        fp = int(((y == 0) & pred).sum())
        result = dict(dataset=name, method='reconstruction', protocol=protocol, config=config,
            fit=[0, a], validation=[a, b], calibration=[b, len(train)], test=[0, len(test)],
            preprocessing=dict(median=median.tolist(), mean=mean.tolist(), std=std.tolist()),
            threshold=threshold, precision=float(p), recall=float(r), f1=float(f),
            false_positives=fp, false_negatives=int(((y == 1) & ~pred).sum()),
            false_positive_rate=fp / int((y == 0).sum()), anomaly_ratio=float(y.mean()),
            auroc=float(roc_auc_score(y, scores)), ap=float(average_precision_score(y, scores)),
            train_losses=losses, validation_losses=validation,
            replay_max_error=error, replay_calibration_max_error=cal_error)
        (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(name, 'F1=', f, 'AUROC=', result['auroc'], 'replay=', error, flush=True)


if __name__ == '__main__':
    main()
