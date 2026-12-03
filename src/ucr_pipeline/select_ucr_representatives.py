"""Select fixed UCR representatives from current replayable results."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/ucr_decision_v3'
OUT = ROOT / 'results/ucr_evidence_inventory'


def main():
    grouped = defaultdict(list)
    for path in SOURCE.glob('UCR_*_*/result.json'):
        item = json.loads(path.read_text(encoding='utf-8'))
        grouped[int(item['dataset_id'])].append(item)
    rows = []
    for dataset_id, items in sorted(grouped.items()):
        rows.append(dict(dataset_id=dataset_id, mean_auroc=float(np.mean([x['auroc'] for x in items])),
                         mean_ap=float(np.mean([x['ap'] for x in items])),
                         best_auroc=float(max(x['auroc'] for x in items)),
                         best_ap=float(max(x['ap'] for x in items)), n_methods=len(items)))
    # Fixed before any future UI demonstration; no label-based selection.
    selected = {99: 'good_high_ap', 30: 'good_high_auroc_low_ap', 175: 'good_reconstruction',
                130: 'middle_high_auroc', 112: 'middle_near_random', 16: 'middle_near_random',
                40: 'bad_zero_signal', 36: 'bad_below_random', 115: 'bad_low_ap'}
    for row in rows:
        row['role'] = selected.get(row['dataset_id'], '')
    with (OUT / 'representative_ucr.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    chosen = [row for row in rows if row['role']]
    (OUT / 'representative_ucr.json').write_text(json.dumps(dict(
        selection_rule='fixed roles from current replayable 12-subset result summary; no later retuning',
        roles={'good':'99, 30, 175', 'middle':'130, 112, 16', 'bad':'40, 36, 115'},
        rows=chosen), indent=2), encoding='utf-8')
    print(json.dumps(chosen, indent=2))


if __name__ == '__main__': main()
