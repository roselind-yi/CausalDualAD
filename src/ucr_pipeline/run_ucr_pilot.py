"""Reproducible bounded UCR pilot; results are developmental, not final."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from .audit_ucr import audit_dataset
from .ablation import AblationDualPathModel
from .config import default_config
from .data import load_ucr_dataset, preprocess_ucr
from .trainer import UCRTrainer
from .model import create_dataloader


@torch.no_grad()
def calibrate(model, train):
    model.eval()
    values = {'recon': [], 'proto': []}
    loader = create_dataloader(train, 64, batch_size=128, shuffle=False)
    for batch in loader:
        output = model(batch)
        values['recon'].append(output['recon_error'].numpy().reshape(-1))
        values['proto'].append(output['prototype_score'].numpy().reshape(-1))
    result = {}
    for key, parts in values.items():
        array = np.concatenate(parts)
        q25, median, q75 = np.quantile(array, [.25, .5, .75])
        result[key] = {'median': float(median), 'scale': float(max(q75-q25, 1e-6))}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-ids', nargs='+', type=int, default=[4])
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--capacity-control', action='store_true')
    p.add_argument('--decision-suite', action='store_true')
    p.add_argument('--output', default='results/ucr_pilot_v2')
    args = p.parse_args()
    torch.set_num_threads(4)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'stage': 'developmental_pipeline_check', 'ids': args.dataset_ids,
                'epochs': args.epochs, 'seed': args.seed, 'window': 64,
                'pool': 'max', 'assignment': 'full', 'fusion': 'train_median_iqr_equal',
                'initialization': 'shared_parameters_identical',
                'capacity_control': args.capacity_control,
                'decision_suite': args.decision_suite,
                'limitation': 'developmental experiment; not a final benchmark'}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for ds in args.dataset_ids:
        audit = audit_dataset(Path('data'), ds)
        if audit['status'] == 'error':
            raise ValueError(audit['errors'])
        train, test, labels = load_ucr_dataset(ds, 'data')
        train, test, scaler = preprocess_ucr(train, test)
        labels = labels.reshape(-1)
        shared_state = None
        variants = [('reconstruction_only', [1]), ('single_scale', [1]), ('multi_scale', [1, 2, 4])]
        if args.capacity_control:
            variants = [('single_scale_24', [1]), ('multi_scale', [1, 2, 4])]
        if args.decision_suite:
            variants = [('reconstruction_only', [1]), ('single_scale', [1]), ('single_scale_24', [1]), ('multi_scale', [1, 2, 4])]
        for variant, scales in variants:
            existing = root / f'UCR_{ds}_{variant}_seed{args.seed}' / 'result.json'
            if existing.exists():
                saved = json.loads(existing.read_text(encoding='utf-8'))
                if saved['protocol'] != manifest:
                    raise ValueError('Existing run protocol differs; use a new output directory')
                print(f'Skip completed: {existing}', flush=True)
                continue
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            config = default_config()
            config['model_params'].update(window_size=64, hidden_dim=48, num_layers=1,
                temporal_prototypes=True, prototype_scales=scales, use_fixed_weights=True,
                disable_prototype=variant == 'reconstruction_only', disable_uncertainty_loss=True)
            config['model_params']['prototypes_per_scale'] = 24 if variant == 'single_scale_24' else 8
            config['train_params'].update(epochs=args.epochs, batch_size=128)
            config['data_params'].update(ucr_path='data', dataset_ids=[ds])
            model = AblationDualPathModel(config)
            if shared_state is None:
                shared_state = {k: v.clone() for k, v in model.state_dict().items()
                                if not k.startswith('prototype_path.')}
            state = model.state_dict()
            state.update(shared_state)
            model.load_state_dict(state)
            torch.manual_seed(args.seed)
            trainer = UCRTrainer(model, device='cpu')
            losses, _ = trainer.train(train, epochs=args.epochs, batch_size=128, window_size=64)
            config['model_params']['score_calibration'] = calibrate(model, train)
            scores = trainer.detect_anomalies(test, window_size=64, pool='max', assign_mode='full')
            if not np.isfinite(scores).all() or len(scores) != len(labels):
                raise ValueError('Invalid point scores')
            out = root / f'UCR_{ds}_{variant}_seed{args.seed}'
            out.mkdir(exist_ok=True)
            trainer.save_model(str(out / 'model.pth'))
            np.save(out / 'scores.npy', scores)
            np.save(out / 'labels.npy', labels)
            result = {'dataset_id': ds, 'variant': variant, 'seed': args.seed,
                'auroc': float(roc_auc_score(labels, scores)),
                'ap': float(average_precision_score(labels, scores)),
                'top_1_strict': int(labels[np.argmax(scores)] == 1),
                'config': config, 'scaler': scaler, 'train_losses': losses,
                'data_hashes': {k: v for k, v in audit.items() if k.endswith('sha256')},
                'protocol': manifest}
            (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(f'UCR_{ds} {variant}: AUROC={result["auroc"]:.4f}, AP={result["ap"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
