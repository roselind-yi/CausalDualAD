"""Read-only model/data diagnostics; no parameter or threshold optimization."""
import json
from pathlib import Path

import numpy as np
import torch

from .ablation import AblationDualPathModel
from .data import load_mv_dataset


def distribution(values):
    values = np.asarray(values)
    if not values.size:
        return dict(count=0)
    q = np.quantile(values, [0, .5, .9, .99, 1])
    return dict(count=int(values.size), mean=float(values.mean()),
                minimum=float(q[0]), median=float(q[1]), p90=float(q[2]), p99=float(q[3]), maximum=float(q[4]))


def main():
    torch.set_num_threads(4)
    root = Path('results/bachelor_failure_diagnostic_v1')
    root.mkdir(parents=True, exist_ok=True)
    for name in ('MSL', 'PSM'):
        source = Path('results/bachelor_reconstruction_v2') / name
        record = json.loads((source / 'result.json').read_text(encoding='utf-8'))
        train, test, labels = load_mv_dataset(name, 'data')
        prep = record['preprocessing']
        mean, std, median = (np.asarray(prep[key]) for key in ('mean', 'std', 'median'))
        def z(x):
            return (np.where(np.isfinite(x), x, median) - mean) / std
        def transform(x):
            return np.clip(z(x), -5, 5).astype(np.float32)
        a, b = record['fit'][1], record['calibration'][0]
        data_stats = {}
        for key, values in [('fit', train[:a]), ('validation', train[a:b]),
                            ('calibration', train[b:]), ('test', test)]:
            normalized = z(values)
            filled = np.where(np.isfinite(values), values, median)
            data_stats[key] = dict(length=len(values), missing=int((~np.isfinite(values)).sum()),
                cell_clip_fraction=float((abs(normalized) > 5).mean()),
                point_clip_fraction=float((abs(normalized) > 5).any(axis=1).mean()),
                constant_channels=int((np.ptp(filled, axis=0) < 1e-8).sum()),
                mean_abs_z_by_channel=abs(normalized).mean(axis=0).tolist())
        model = AblationDualPathModel(record['config']).eval()
        model.load_state_dict(torch.load(source / 'model.pth', map_location='cpu', weights_only=False)['model_state'])
        # Actual training-loss graph: test whether Transformer receives gradients.
        x = torch.from_numpy(transform(train[:64])[None])
        output = model(x)
        model.compute_loss(output, x)['total_loss'].backward()
        transformer_params = list(model.transformer.parameters())
        architecture = dict(transformer_parameter_count=sum(p.numel() for p in transformer_params),
                            transformer_parameters_with_gradient=sum(p.grad is not None for p in transformer_params),
                            reconstruction_uses='local_feature, not Transformer global_feature',
                            current_point_visible_to_encoder=True,
                            inference_context='whole 64-point window, includes future context; offline detection')
        model.zero_grad(set_to_none=True)
        sampled = {}
        with torch.no_grad():
            for key, values in [('fit', train[:a]), ('validation', train[a:b]), ('calibration', train[b:])]:
                transformed = transform(values)
                starts = np.linspace(0, len(values) - 64, 256, dtype=int)
                parts = []
                for offset in range(0, len(starts), 128):
                    batch = torch.from_numpy(np.stack([transformed[s:s+64] for s in starts[offset:offset+128]]))
                    parts.append(model(batch)['fused_score'].numpy())
                sampled[key] = distribution(np.concatenate(parts))
        saved = np.load(Path('results/bachelor_scoring_diagnostic_v2') / f'{name}_pointwise.npz')
        scores, predicted, cal = saved['scores'], saved['predicted'], saved['calibration_scores']
        np.testing.assert_array_equal(saved['labels'], labels)
        threshold = float(np.quantile(cal, .99))
        np.testing.assert_array_equal(predicted, scores > threshold)
        groups = dict(calibration=distribution(cal), normal=distribution(scores[labels == 0]),
                      anomaly=distribution(scores[labels == 1]),
                      false_positive=distribution(scores[(labels == 0) & predicted]),
                      false_negative=distribution(scores[(labels == 1) & ~predicted]))
        blocks = []
        for index, ids in enumerate(np.array_split(np.arange(len(test)), 10)):
            y, pred = labels[ids], predicted[ids]
            blocks.append(dict(block=index, start=int(ids[0]), stop=int(ids[-1] + 1),
                anomalies=int(y.sum()), alerts=int(pred.sum()),
                false_positives=int(((y == 0) & pred).sum()),
                false_negatives=int(((y == 1) & ~pred).sum()), median_score=float(np.median(scores[ids]))))
        normal = labels == 0
        result = dict(dataset=name, purpose='failure diagnosis only; unchanged model and threshold',
            threshold=threshold, calibration_exceedance=float((cal > threshold).mean()),
            test_normal_exceedance=float(predicted[normal].mean()),
            test_anomaly_exceedance=float(predicted[~normal].mean()),
            input_distribution=data_stats, score_distribution=groups,
            sampled_window_scores=sampled,
            sampling_note='256 uniformly spaced windows per training split; raw window-point values, not overlap-averaged full-split scores',
            architecture=architecture, test_blocks=blocks)
        (root / f'{name}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(name, json.dumps({key: result[key] for key in ('threshold', 'calibration_exceedance', 'test_normal_exceedance', 'test_anomaly_exceedance', 'architecture')}), flush=True)
        print('input_clip', {key: value['point_clip_fraction'] for key, value in data_stats.items()}, flush=True)
        print('score_medians', {key: value['median'] for key, value in groups.items()}, flush=True)
        print('sampled_window_p99', {key: value['p99'] for key, value in sampled.items()}, flush=True)


if __name__ == '__main__':
    main()
