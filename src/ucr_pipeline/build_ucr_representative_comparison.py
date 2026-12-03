"""Build a fixed-method comparison for registered UCR representatives."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDS = [99, 30, 175, 130, 112, 16, 40, 36, 115]
SOURCE = ROOT / 'results/ucr_decision_v3'
OUT = ROOT / 'results/ucr_evidence_inventory'


def main():
    rows = []
    for dataset_id in IDS:
        methods = {}
        for path in SOURCE.glob(f'UCR_{dataset_id}_*/result.json'):
            item = json.loads(path.read_text(encoding='utf-8'))
            methods[item['variant']] = item
        required = {'reconstruction_only', 'single_scale', 'single_scale_24', 'multi_scale'}
        if set(methods) != required:
            raise ValueError(f'UCR_{dataset_id} methods mismatch: {sorted(methods)}')
        base = methods['reconstruction_only']
        multi = methods['multi_scale']
        best_auroc = max(methods, key=lambda key: methods[key]['auroc'])
        best_ap = max(methods, key=lambda key: methods[key]['ap'])
        rows.append(dict(dataset_id=dataset_id,
            reconstruction_auroc=base['auroc'], single_scale_auroc=methods['single_scale']['auroc'],
            capacity24_auroc=methods['single_scale_24']['auroc'], multi_scale_auroc=multi['auroc'],
            reconstruction_ap=base['ap'], single_scale_ap=methods['single_scale']['ap'],
            capacity24_ap=methods['single_scale_24']['ap'], multi_scale_ap=multi['ap'],
            best_auroc_method=best_auroc, best_auroc=methods[best_auroc]['auroc'],
            best_ap_method=best_ap, best_ap=methods[best_ap]['ap'],
            multi_delta_auroc=multi['auroc'] - base['auroc'], multi_delta_ap=multi['ap'] - base['ap'],
            multi_top1=multi['top_1_strict'], reconstruction_top1=base['top_1_strict']))
    fields = list(rows[0])
    with (OUT / 'representative_method_comparison.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    summary = dict(dataset_count=len(rows), multi_wins_auroc=sum(r['multi_delta_auroc'] > 0 for r in rows),
                   multi_wins_ap=sum(r['multi_delta_ap'] > 0 for r in rows),
                   mean_multi_delta_auroc=sum(r['multi_delta_auroc'] for r in rows) / len(rows),
                   mean_multi_delta_ap=sum(r['multi_delta_ap'] for r in rows) / len(rows), rows=rows)
    (OUT / 'representative_method_comparison.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
