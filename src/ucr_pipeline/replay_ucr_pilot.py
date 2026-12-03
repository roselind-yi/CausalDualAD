"""Independently replay saved UCR pilot checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .ablation import AblationDualPathModel
from .trainer import UCRTrainer
from .audit_ucr import audit_dataset

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='results/ucr_pilot_v2')
    args = p.parse_args()
    torch.set_num_threads(4)
    rows = []
    for path in sorted(Path(args.root).glob('*/result.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        audit = audit_dataset(Path('data'), record['dataset_id'])
        for key, value in record['data_hashes'].items():
            if audit[key] != value:
                raise ValueError(f'Data changed: {path}: {key}')
        data = np.load(f"data/UCR_{record['dataset_id']}_test.npy", allow_pickle=False).astype(np.float32)
        scaler = record['scaler']
        data = np.clip((data - scaler['mean']) / scaler['std'], -5, 5)
        trainer = UCRTrainer(AblationDualPathModel(record['config']), device='cpu')
        trainer.load_model(str(path.parent / 'model.pth'))
        scores = trainer.detect_anomalies(data, window_size=64, pool='max', assign_mode='full')
        expected = np.load(path.parent / 'scores.npy', allow_pickle=False)
        error = float(np.max(np.abs(scores - expected)))
        rows.append({'run': path.parent.name, 'max_error': error, 'passed': bool(np.allclose(scores, expected, atol=1e-6, rtol=1e-6))})
    if not rows:
        raise ValueError('No runs found')
    output = Path(args.root) / 'replay_verification.json'
    output.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))
    if not all(row['passed'] for row in rows):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
