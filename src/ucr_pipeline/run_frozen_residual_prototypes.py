"""Developmental frozen residual controls; no joint reconstruction training."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from threadpoolctl import threadpool_limits

from .ablation import AblationDualPathModel
from .data import load_mv_dataset


METHODS = {'single8': ([1], 8), 'single24': ([1], 24), 'multi24': ([1, 2, 4], 8)}


def pooled_residual(residual, scale):
    # Window 64 is divisible by every registered scale.
    b, w, c = residual.shape
    return residual.reshape(b, w // scale, scale, c).mean(axis=2).repeat(scale, axis=1)


def nearest_distance(values, centers):
    result = np.empty_like(values)
    for c in range(values.shape[-1]):
        sorted_centers = np.sort(centers[c])
        indices = np.searchsorted(sorted_centers, values[..., c])
        left = sorted_centers[np.clip(indices - 1, 0, len(sorted_centers) - 1)]
        right = sorted_centers[np.clip(indices, 0, len(sorted_centers) - 1)]
        result[..., c] = np.minimum(abs(values[..., c] - left), abs(values[..., c] - right))
    return result


def fit_centers(values, capacity):
    flat = values.reshape(-1, values.shape[-1])
    sample = flat[np.linspace(0, len(flat) - 1, min(4096, len(flat)), dtype=int)]
    centers = []
    with threadpool_limits(limits=1):
        for c in range(sample.shape[1]):
            k = min(capacity, len(np.unique(sample[:, c])))
            init = np.quantile(sample[:, c], (np.arange(k) + .5) / k).reshape(-1, 1)
            fitted = KMeans(n_clusters=k, init=init, n_init=1, max_iter=50, random_state=42).fit(sample[:, c:c+1])
            center = np.sort(fitted.cluster_centers_.ravel())
            centers.append(np.pad(center, (0, capacity - k), mode='edge'))
    return np.asarray(centers, dtype=np.float32)


def raw_scores(residual, banks):
    pooled = {s: pooled_residual(residual, s) for s in (1, 2, 4)}
    result = {'reconstruction': residual.max(axis=2)}
    for method, (scales, _) in METHODS.items():
        distance = sum(nearest_distance(pooled[s], banks[method][str(s)]) for s in scales) / len(scales)
        result[method] = distance.max(axis=2)
    return result


def robust_stats(values):
    q25, median, q75 = np.quantile(values, [.25, .5, .75])
    return dict(median=float(median), scale=float(max(q75 - q25, 1e-6)))


def fuse(raw, stats):
    def normalized(key):
        return (raw[key] - stats[key]['median']) / stats[key]['scale']
    reconstruction = normalized('reconstruction')
    return {'reconstruction': reconstruction, **{
        key: .5 * (reconstruction + normalized(key)) for key in METHODS}}


@torch.no_grad()
def residual_batch(model, data, starts):
    x = torch.from_numpy(np.stack([data[s:s+64] for s in starts]))
    return abs(x - model(x)['reconstruction']).numpy()


@torch.no_grad()
def detect(model, data, banks, stats):
    totals = {key: np.zeros(len(data)) for key in ('reconstruction', *METHODS)}
    counts = np.zeros(len(data), dtype=np.int64)
    for offset in range(0, len(data) - 63, 256):
        starts = np.arange(offset, min(offset + 256, len(data) - 63))
        scores = fuse(raw_scores(residual_batch(model, data, starts), banks), stats)
        for i, start in enumerate(starts):
            for key in totals:
                totals[key][start:start+64] += scores[key][i]
            counts[start:start+64] += 1
    assert (counts > 0).all()
    return {key: total / counts for key, total in totals.items()}


def main():
    torch.set_num_threads(4)
    root = Path('results/frozen_residual_prototypes_v1')
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(datasets=['MSL', 'PSM'], checkpoint='bachelor_reconstruction_v2',
                    fit_windows=256, fit_positions='uniform complete windows across fit split',
                    center_samples_per_channel=4096, centers='KMeans quantile initialization; n_init=1; max_iter=50',
                    methods={k: dict(scales=s, capacity_per_scale=c) for k, (s, c) in METHODS.items()},
                    scale_weights='equal fixed', fusion='fit-window median/IQR normalized; equal .5/.5',
                    scoring='pointwise overlap mean; stride1; window64',
                    threshold='own calibration quantile .99; strict greater-than',
                    scope='developmental; these datasets were previously inspected; no novelty claim')
    manifest = root / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Protocol changed')
    manifest.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for name in protocol['datasets']:
        out = root / name
        if (out / 'summary.json').exists():
            continue
        out.mkdir(exist_ok=True)
        source = Path('results/bachelor_reconstruction_v2') / name
        record = json.loads((source / 'result.json').read_text(encoding='utf-8'))
        train, test, labels = load_mv_dataset(name, 'data')
        prep = record['preprocessing']
        def transform(x):
            return np.clip((np.where(np.isfinite(x), x, prep['median']) - prep['mean']) / prep['std'], -5, 5).astype(np.float32)
        fit = transform(train[:record['fit'][1]])
        model = AblationDualPathModel(record['config']).eval()
        model.load_state_dict(torch.load(source / 'model.pth', map_location='cpu', weights_only=False)['model_state'])
        for param in model.parameters():
            param.requires_grad_(False)
        starts = np.linspace(0, len(fit) - 64, 256, dtype=int)
        residual = residual_batch(model, fit, starts)
        banks = {key: {str(s): fit_centers(pooled_residual(residual, s), capacity)
                       for s in scales} for key, (scales, capacity) in METHODS.items()}
        stats = {key: robust_stats(value) for key, value in raw_scores(residual, banks).items()}
        checkpoint_hash = hashlib.sha256((source / 'model.pth').read_bytes()).hexdigest()
        assets = dict(protocol=protocol, source_checkpoint_sha256=checkpoint_hash, stats=stats,
                      centers={key: {s: value.tolist() for s, value in bank.items()} for key, bank in banks.items()})
        (out / 'assets.json').write_text(json.dumps(assets, indent=2), encoding='utf-8')
        # Reload serialized assets before full inference to check the actual saved representation.
        restored = json.loads((out / 'assets.json').read_text(encoding='utf-8'))
        saved_banks = {key: {s: np.asarray(value, dtype=np.float32) for s, value in bank.items()}
                       for key, bank in restored['centers'].items()}
        for key, value in raw_scores(residual, banks).items():
            np.testing.assert_array_equal(value, raw_scores(residual, saved_banks)[key])
        print(name, 'centers fitted; calibration scoring', flush=True)
        cal = detect(model, transform(train[record['calibration'][0]:]), saved_banks, restored['stats'])
        print(name, 'full test scoring', flush=True)
        scores = detect(model, transform(test), saved_banks, restored['stats'])
        original = np.load(Path('results/bachelor_scoring_diagnostic_v2') / f'{name}_pointwise.npz')
        # Positive affine normalization preserves reconstruction ranking and threshold predictions.
        normalized_original = (original['scores'] - stats['reconstruction']['median']) / stats['reconstruction']['scale']
        error = float(np.max(abs(scores['reconstruction'] - normalized_original)))
        np.testing.assert_allclose(scores['reconstruction'], normalized_original, rtol=1e-5, atol=1e-5)
        rows = []
        for key, values in scores.items():
            assert np.isfinite(values).all() and np.isfinite(cal[key]).all()
            threshold = float(np.quantile(cal[key], .99))
            pred = values > threshold
            p, r, f, _ = precision_recall_fscore_support(labels, pred, average='binary', zero_division=0)
            if key == 'reconstruction':
                np.testing.assert_array_equal(pred, original['predicted'])
            row = dict(dataset=name, method=key, precision=float(p), recall=float(r), f1=float(f),
                       auroc=float(roc_auc_score(labels, values)), ap=float(average_precision_score(labels, values)),
                       threshold=threshold, false_positives=int(((labels == 0) & pred).sum()),
                       false_negatives=int(((labels == 1) & ~pred).sum()))
            rows.append(row)
            np.savez_compressed(out / f'{key}.npz', scores=values, labels=labels, predicted=pred, calibration_scores=cal[key])
            print(json.dumps(row), flush=True)
        (out / 'summary.json').write_text(json.dumps(dict(rows=rows, reconstruction_affine_replay_error=error,
            asset_reload_verified=True, protocol=protocol), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
