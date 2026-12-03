"""Matched visible/hidden-center reconstruction control, local development only."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .ablation import AblationDualPathModel
from .data import load_mv_dataset
from .trainer import UCRTrainer


def hide_center(x):
    masked = x.clone()
    masked[:, 28:36] = 0
    return masked


class CenterModel(AblationDualPathModel):
    def forward(self, x):
        inputs = hide_center(x) if self.config['model_params'].get('hide_center') else x
        output = super().forward(inputs)
        output['target'] = x
        return output

    def compute_loss(self, output, x):
        loss = torch.nn.functional.mse_loss(output['reconstruction'][:, 28:36], x[:, 28:36])
        return dict(total_loss=loss, recon_loss=loss, match_loss=loss.new_zeros(()))


@torch.no_grad()
def detect_center(model, data):
    model.eval()
    if len(data) < 8:
        raise ValueError('Sequence shorter than target block')
    padded = np.pad(data, ((28, 28), (0, 0)), mode='constant')
    starts = np.unique(np.append(np.arange(0, len(data) - 7, 8), len(data) - 8))
    total, count = np.zeros(len(data)), np.zeros(len(data), dtype=int)
    for offset in range(0, len(starts), 256):
        ids = starts[offset:offset+256]
        x = torch.from_numpy(np.stack([padded[s:s+64] for s in ids]))
        residual = abs(x[:, 28:36] - model(x)['reconstruction'][:, 28:36]).max(dim=2).values.numpy()
        for s, row in zip(ids, residual):
            total[s:s+8] += row
            count[s:s+8] += 1
    assert (count > 0).all()
    return total / count


def main():
    torch.set_num_threads(4)
    root = Path('results/masked_control_v1')
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(datasets=['MSL', 'PSM'], methods=['visible_center', 'hidden_center'], seed=42,
        epochs=15, patience=5, train_windows=6000, validation_windows=2000,
        window=64, target=[28, 36], loss='target block MSE only for BOTH methods',
        masking='hidden: all channels of target zeroed BEFORE FFT and encoder; visible: unchanged',
        score='target-block max-channel absolute error; stride8 plus final block; overlap mean',
        boundary='28 zero-context points each side; target always original data',
        preprocessing='reuse v2 fit-only imputation and scaling; clip +/-5',
        threshold='each method calibration quantile .99; strict greater-than',
        scope='offline development comparison; no new-method or generalization claim')
    manifest = root / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Protocol changed')
    manifest.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    test_csv, label_csv = pd.read_csv('data/PSM/test.csv'), pd.read_csv('data/PSM/test_label.csv')
    assert np.array_equal(test_csv.iloc[:, 0], label_csv.iloc[:, 0])
    assert (np.diff(test_csv.iloc[:, 0]) == 1).all()
    (root / 'alignment_audit.json').write_text(json.dumps(dict(
        psm_test_rows=len(test_csv), psm_label_rows=len(label_csv), exact_timestamp_match=True,
        test_timestamp_unit_steps=True, msl_entity_boundaries='unknown; only arrays available',
        limitation='timestamp alignment does not establish correctness of anomaly semantics'), indent=2), encoding='utf-8')
    for name in protocol['datasets']:
        source = json.loads((Path('results/bachelor_reconstruction_v2') / name / 'result.json').read_text(encoding='utf-8'))
        train, test, labels = load_mv_dataset(name, 'data')
        assert len(test) == len(labels)
        prep = source['preprocessing']
        def transform(x):
            return np.clip((np.where(np.isfinite(x), x, prep['median']) - prep['mean']) / prep['std'], -5, 5).astype(np.float32)
        a, b = source['fit'][1], source['calibration'][0]
        fit, val, cal, test = transform(train[:a]), transform(train[a:b]), transform(train[b:]), transform(test)
        for method in protocol['methods']:
            out = root / f'{name}_{method}'
            if (out / 'result.json').exists():
                continue
            out.mkdir(exist_ok=True)
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            config = json.loads(json.dumps(source['config']))
            config['model_params']['hide_center'] = method == 'hidden_center'
            model = CenterModel(config)
            trainer = UCRTrainer(model, device='cpu')
            print(name, method, 'training', flush=True)
            losses, validation = trainer.train(fit, epochs=15, batch_size=128, window_size=64,
                val_data=val, patience=5, max_train_windows=6000, max_val_windows=2000)
            trainer.save_model(str(out / 'model.pth'))
            scores, cal_scores = detect_center(model, test), detect_center(model, cal)
            assert np.isfinite(scores).all() and np.isfinite(cal_scores).all()
            restored = CenterModel(config).eval()
            restored.load_state_dict(torch.load(out / 'model.pth', map_location='cpu', weights_only=False)['model_state'])
            replay = detect_center(restored, test)
            replay_cal = detect_center(restored, cal)
            np.testing.assert_array_equal(scores, replay)
            np.testing.assert_array_equal(cal_scores, replay_cal)
            threshold = float(np.quantile(cal_scores, .99))
            pred = scores > threshold
            p, r, f, _ = precision_recall_fscore_support(labels, pred, average='binary', zero_division=0)
            fp = int(((labels == 0) & pred).sum())
            result = dict(dataset=name, method=method, protocol=protocol, config=config, preprocessing=prep,
                fit=[0, a], validation=[a, b], calibration=[b, len(train)], test=[0, len(test)],
                precision=float(p), recall=float(r), f1=float(f), auroc=float(roc_auc_score(labels, scores)),
                ap=float(average_precision_score(labels, scores)), threshold=threshold,
                false_positives=fp, false_negatives=int(((labels == 1) & ~pred).sum()),
                false_positive_rate=fp / int((labels == 0).sum()), train_losses=losses,
                validation_losses=validation, test_replay_max_error=0., calibration_replay_max_error=0.)
            np.savez_compressed(out / 'scores.npz', scores=scores, labels=labels, predicted=pred, calibration_scores=cal_scores)
            (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(name, method, 'F1', f, 'AUROC', result['auroc'], flush=True)


if __name__ == '__main__':
    main()
