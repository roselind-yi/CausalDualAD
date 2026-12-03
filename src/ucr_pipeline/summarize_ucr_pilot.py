"""Summarize complete or partial preregistered UCR experiments."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='results/ucr_decision_v3')
    args = parser.parse_args()
    root = Path(args.root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    variants = ['reconstruction_only', 'single_scale', 'single_scale_24', 'multi_scale']
    records = {}
    for path in root.glob('*/result.json'):
        row = json.loads(path.read_text(encoding='utf-8'))
        if row['protocol'] != manifest:
            raise ValueError(f'Protocol mismatch: {path}')
        records[(row['dataset_id'], row['variant'])] = row
    missing = [[ds, v] for ds in manifest['ids'] for v in variants if (ds, v) not in records]
    summary = {'completed': len(records), 'expected': len(manifest['ids'])*4, 'missing': missing, 'methods': {}, 'paired': {}}
    for variant in variants:
        rows = [r for (ds,v),r in records.items() if v == variant]
        if rows:
            summary['methods'][variant] = {metric: {'mean': float(np.mean([r[metric] for r in rows])), 'median': float(np.median([r[metric] for r in rows]))} for metric in ['auroc','ap']}
    for baseline in variants[:-1]:
        ids = [ds for ds in manifest['ids'] if (ds, baseline) in records and (ds,'multi_scale') in records]
        if ids:
            summary['paired'][baseline] = {}
            for metric in ['auroc','ap']:
                delta = np.array([records[(ds,'multi_scale')][metric]-records[(ds,baseline)][metric] for ds in ids])
                summary['paired'][baseline][metric] = {'n':len(ids), 'mean_delta':float(delta.mean()), 'median_delta':float(np.median(delta)), 'wins':int((delta>1e-8).sum()), 'ties':int((np.abs(delta)<=1e-8).sum()), 'losses':int((delta < -1e-8).sum())}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
