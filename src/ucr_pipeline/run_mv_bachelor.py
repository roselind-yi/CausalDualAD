"""Bounded local application experiment, not an official entity benchmark."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from .data import load_mv_dataset, preprocess_ucr
from .config import default_config
from .ablation import AblationDualPathModel
from .trainer import UCRTrainer
from .run_ucr_pilot import calibrate


def main():
    torch.set_num_threads(4)
    root = Path('results/mv_bachelor_v1')
    root.mkdir(parents=True, exist_ok=True)
    protocol = {'datasets': ['SMAP', 'MSL'], 'fit': [0, 4000],
                'validation': [4000, 5000], 'calibration': [5000, 6000],
                'test': [0, 20000], 'seed': 42, 'epochs': 15,
                'threshold': 'calibration score quantile 0.99; strict greater-than',
                'decoder': 'linear', 'window': 64, 'pool': 'max', 'assignment': 'full',
                'scope': 'developmental fixed prefixes; previously inspected datasets; boundaries unverified'}
    manifest = root / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError('Protocol differs; use another directory')
    manifest.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for name in protocol['datasets']:
        train, test, labels = load_mv_dataset(name, 'data')
        if len(test) != len(labels) or len(train) < 6000 or len(test) < 20000:
            raise ValueError('Invalid data lengths')
        fit, normalized, scaler = preprocess_ucr(train[:4000], np.concatenate([train[4000:6000], test[:20000]]))
        val, cal, x = normalized[:1000], normalized[1000:2000], normalized[2000:]
        shared = None
        for method, scales, count in [('reconstruction', [1], 8), ('single8', [1], 8), ('single24', [1], 24), ('multi24', [1, 2, 4], 8)]:
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            config = default_config()
            config['model_params'].update(n_features=fit.shape[1], window_size=64, hidden_dim=48,
                num_layers=1, temporal_prototypes=True, prototype_scales=scales,
                prototypes_per_scale=count, disable_prototype=method == 'reconstruction',
                disable_uncertainty_loss=True, use_fixed_weights=True)
            config['model_params']['decoder_activation'] = 'linear'
            model = AblationDualPathModel(config)
            if shared is None:
                shared = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('prototype_path.')}
            state = model.state_dict(); state.update(shared); model.load_state_dict(state)
            out = root / f'{name}_{method}'
            if (out / 'result.json').exists():
                continue
            torch.manual_seed(42)
            trainer = UCRTrainer(model, device='cpu')
            losses, validation = trainer.train(fit, epochs=15, batch_size=128, window_size=64, val_data=val, patience=5)
            config['model_params']['score_calibration'] = calibrate(model, fit)
            cal_scores = trainer.detect_anomalies(cal, window_size=64, pool='max', assign_mode='full')
            threshold = float(np.quantile(cal_scores, .99))
            scores = trainer.detect_anomalies(x, window_size=64, pool='max', assign_mode='full')
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite scores')
            y = labels[:20000]; predicted = scores > threshold
            precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, average='binary', zero_division=0)
            out.mkdir(exist_ok=True)
            trainer.save_model(str(out / 'model.pth'))
            np.savez_compressed(out / 'scores.npz', scores=scores, labels=y, predicted=predicted, calibration_scores=cal_scores)
            record = {'dataset': name, 'method': method, 'protocol': protocol, 'config': config,
                      'scaler': scaler, 'threshold': threshold, 'precision': float(precision),
                      'recall': float(recall), 'f1': float(f1), 'train_losses': losses, 'validation_losses': validation,
                      'false_positives': int(((y == 0) & predicted).sum()),
                      'false_negatives': int(((y == 1) & ~predicted).sum()),
                      'auroc': float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
                      'ap': float(average_precision_score(y, scores)) if len(np.unique(y)) == 2 else None}
            (out / 'result.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
            print(name, method, 'F1', f1, flush=True)


if __name__ == '__main__':
    main()
