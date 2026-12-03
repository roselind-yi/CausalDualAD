"""运行多变量均值重构基线，并输出与干预扫描一致的结果资产。"""

import argparse
import json
import os

import numpy as np

from .data import load_mv_dataset, preprocess_ucr
from .evaluation import UCREvaluator
from .interventions import SUPPORTED_INTERVENTIONS, apply_intervention
from .reconstruction_baseline import MeanReconstructionBaseline
from .run_intervention_scan import _write_exports


def _slice(data, maximum, start):
    if not maximum or maximum >= len(data):
        return data, 0, len(data)
    start = max(0, min(start, len(data) - maximum))
    return data[start : start + maximum], start, start + maximum


def run_dataset(name, args):
    train, test, labels = load_mv_dataset(name, args.data_root)
    if train is None or test is None or labels is None:
        return None
    train, train_start, train_end = _slice(train, args.max_train_points, args.train_start)
    test, test_start, test_end = _slice(test, args.max_test_points, args.test_start)
    labels = labels[test_start:test_end]
    if len(np.unique(labels)) < 2:
        print(f"[跳过] {name} 测试片段只有单一标签")
        return None

    train_norm, test_norm, scaler = preprocess_ucr(train, test)
    model = MeanReconstructionBaseline().fit(train_norm)
    artifact_dir = os.path.join(args.save_dir, f"{name}_reconstruction_artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    model.save(os.path.join(artifact_dir, "model.json"))
    with open(os.path.join(artifact_dir, "scaler.json"), "w", encoding="utf-8") as f:
        json.dump(scaler, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(artifact_dir, "labels.npy"), labels.astype(np.int8))

    evaluator = UCREvaluator()
    rows = []
    clean = None
    for kind in args.interventions:
        for strength in args.strengths:
            shifted = apply_intervention(
                test_norm,
                kind,
                strength,
                seed=args.seed + 1000 * SUPPORTED_INTERVENTIONS.index(kind),
                affected_fraction=args.affected_fraction,
            )
            scores = model.score(shifted, aggregate=args.aggregate)
            if args.window_size:
                from .reconstruction_baseline import window_max_full_scores
                scores = window_max_full_scores(scores, args.window_size)
            metrics = evaluator.evaluate(scores, labels)
            if strength == 0 and clean is None:
                clean = metrics
            score_file = f"scores_{kind}_{strength:g}.npy"
            np.save(os.path.join(artifact_dir, score_file), scores.astype(np.float32))
            rows.append({
                "intervention": kind,
                "strength": float(strength),
                "metrics": metrics,
                "auroc_drop": float(clean["auroc"] - metrics["auroc"]) if clean else 0.0,
                "auprc_drop": float(clean["auprc"] - metrics["auprc"]) if clean else 0.0,
                "scores_file": score_file,
            })

    return {
        "dataset": name,
        "model": "mean_reconstruction_baseline",
        "training": "reconstruction_baseline",
        "seed": args.seed,
        "protocol": {
            "window_size": args.window_size or None,
            "pool": "max" if args.window_size else "pointwise",
            "assign_mode": "full" if args.window_size else "pointwise",
            "aggregate": args.aggregate,
            "normalization": "test transformed with training per-channel statistics",
            "affected_fraction": args.affected_fraction,
            "artifact_dir": os.path.relpath(artifact_dir, args.save_dir),
        },
        "data": {
            "train_slice": [train_start, train_end],
            "test_slice": [test_start, test_end],
            "test_anomaly_count": int(np.sum(labels == 1)),
            "test_anomaly_ratio": float(np.mean(labels == 1)),
            "n_features": int(train_norm.shape[1]),
        },
        "clean_metrics": clean,
        "scan": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="多变量均值重构基线")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--datasets", nargs="+", default=["SMAP", "MSL"])
    parser.add_argument("--interventions", nargs="+", default=["offset", "gaussian_noise"], choices=SUPPORTED_INTERVENTIONS)
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6])
    parser.add_argument("--affected-fraction", type=float, default=0.5)
    parser.add_argument("--aggregate", choices=["max", "mean"], default="max")
    parser.add_argument("--window-size", type=int, default=0, help="0 为逐点参考；64 可对齐主模型窗口评分")
    parser.add_argument("--max-train-points", type=int, default=8000)
    parser.add_argument("--max-test-points", type=int, default=8000)
    parser.add_argument("--train-start", type=int, default=0)
    parser.add_argument("--test-start", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", default="results/reconstruction_baseline")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    results = {}
    for dataset in args.datasets:
        result = run_dataset(dataset.upper(), args)
        if result is None:
            continue
        results[dataset.upper()] = result
        with open(os.path.join(args.save_dir, f"{dataset.upper()}_results.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        for export_path in _write_exports(args.save_dir, result).values():
            print(f"[导出] {export_path}")
    with open(os.path.join(args.save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "args": vars(args)}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
