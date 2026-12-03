"""Read-only raw multivariate audit; never repairs labels or data."""
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(root, name):
    arrays, files = {}, {}
    for role, suffix in [('train', 'train'), ('test', 'test'), ('label', 'test_label')]:
        path = root / name / f'{name}_{suffix}.npy'
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        x = np.load(path, allow_pickle=False, mmap_mode='r')
        arrays[role] = x
        files[role] = {'path': str(path), 'sha256': digest.hexdigest(),
                       'shape': list(x.shape), 'dtype': str(x.dtype),
                       'nonfinite': int((~np.isfinite(x)).sum())}
    train, test, label = arrays['train'], arrays['test'], arrays['label']
    errors = []
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        errors.append('feature shape mismatch')
    if label.ndim != 1 or len(label) != len(test):
        errors.append('label shape/length mismatch')
    if not np.isin(label, [0, 1]).all():
        errors.append('nonbinary labels')
    if any(f['nonfinite'] for f in files.values()):
        errors.append('nonfinite raw values')
    return {'dataset': name, 'files': files, 'errors': errors,
            'anomaly_count': int((label == 1).sum()),
            'anomaly_ratio': float((label == 1).mean()),
            'constant_train_channels': np.flatnonzero(np.std(train, axis=0) < 1e-8).tolist(),
            'status': 'fail' if errors else 'structure_pass',
            'provenance': 'not independently verified',
            'sequence_boundaries': 'not provided; do not claim per-entity benchmark or cross-boundary-safe windows'}


def main():
    root = Path('data')
    rows = [audit(root, name) for name in ['SMAP', 'MSL', 'SMD']]
    out = Path('results/data_audit/mv_data_manifest.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
