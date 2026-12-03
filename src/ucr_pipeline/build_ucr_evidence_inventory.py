"""Build a transparent inventory of historical and replayable UCR evidence."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / 'archive/external_reference/DualPrototypeAD_github_20261016/results/ucr_evaluation_results.json'
HISTORY_ANALYSIS = ROOT / 'archive/external_reference/DualPrototypeAD_github_20261016/results/ucr_dataset_analysis.json'
CURRENT = ROOT / 'results/ucr_decision_v3'
LEGACY = ROOT / 'results/reproduced_dualpath_seed42'
OUT = ROOT / 'results/ucr_evidence_inventory'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    historical = json.loads(HISTORY.read_text(encoding='utf-8')) if HISTORY.exists() else {}
    analysis = json.loads(HISTORY_ANALYSIS.read_text(encoding='utf-8')) if HISTORY_ANALYSIS.exists() else []
    # The repository's compact metric JSON contains only a small sample; the
    # dataset analysis file is the source that enumerates the 250-subset run.
    analysis_ids = {int(item['dataset_id']) for item in analysis if 'dataset_id' in item}
    for key, item in historical.items():
        dataset_id = int(key.split('_')[1])
        rows[dataset_id] = dict(dataset_id=dataset_id, historical_status='historical_summary',
            historical_f1=item.get('f1'), historical_precision=item.get('precision'),
            historical_recall=item.get('recall'), historical_vus_roc=item.get('vus_roc'),
            historical_vus_pr=item.get('vus_pr'), historical_threshold=item.get('threshold'),
            historical_metric_note='legacy report; threshold/evaluation implementation must be checked',
            current_replay_methods='', current_replay_status='not_found', legacy_status='not_found')
    for dataset_id in sorted(analysis_ids):
        rows.setdefault(dataset_id, dict(dataset_id=dataset_id, historical_status='historical_dataset_analysis',
            historical_f1=None, historical_precision=None, historical_recall=None,
            historical_vus_roc=None, historical_vus_pr=None, historical_threshold=None,
            historical_metric_note='dataset inventory only; compact metric JSON/checkpoint not present',
            current_replay_methods='', current_replay_status='not_found', legacy_status='not_found'))
    for path in CURRENT.glob('UCR_*_*/result.json'):
        item = json.loads(path.read_text(encoding='utf-8'))
        dataset_id = int(item['dataset_id'])
        row = rows.setdefault(dataset_id, dict(dataset_id=dataset_id))
        methods = [x for x in row.get('current_replay_methods', '').split(',') if x]
        methods.append(item['variant'])
        row['current_replay_methods'] = ','.join(sorted(set(methods)))
        row['current_replay_status'] = 'replayable_current'
    for path in LEGACY.glob('*_baseline_seed42.json'):
        item = json.loads(path.read_text(encoding='utf-8'))
        dataset_id = {'SMAP': None, 'MSL': None}.get(item.get('dataset'))
        # Legacy files are multivariate named data, not UCR IDs.
        if dataset_id is None:
            continue
    fields = ['dataset_id', 'historical_status', 'historical_f1', 'historical_precision',
              'historical_recall', 'historical_vus_roc', 'historical_vus_pr', 'historical_threshold',
              'historical_metric_note', 'current_replay_methods', 'current_replay_status', 'legacy_status']
    rows_list = [rows[key] for key in sorted(rows)]
    with (OUT / 'ucr_evidence_inventory.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows_list)
    summary = dict(source_history=str(HISTORY.relative_to(ROOT)), source_dataset_analysis=str(HISTORY_ANALYSIS.relative_to(ROOT)),
                   historical_metric_file_count=len(historical), historical_dataset_count=len(analysis_ids),
                   current_replayable_dataset_count=len({int(p.parent.name.split('_')[1]) for p in CURRENT.glob('UCR_*_*/result.json')}),
                   current_replayable_result_count=len(list(CURRENT.glob('UCR_*_*/result.json'))),
                   historical_metric_note='Historical F1/VUS fields are not directly comparable to current AUROC/AP protocol until evaluation code and threshold policy are verified.',
                   evidence_levels={'historical_summary':'GitHub summary only; no local checkpoint',
                                    'replayable_current':'local result.json + scores.npy + model.pth; independent replay available'},
                   current_replay_ids=sorted({int(p.parent.name.split('_')[1]) for p in CURRENT.glob('UCR_*_*/result.json')}))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
