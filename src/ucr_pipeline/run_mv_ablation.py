"""在 SMAP/MSL 上运行与主模型协议一致的必要消融。"""

import argparse
import json
import os

import numpy as np

from .ablation import AblationDualPathModel
from .config import default_config
from .data import load_mv_dataset, preprocess_ucr
from .evaluation import UCREvaluator
from .interventions import SUPPORTED_INTERVENTIONS, apply_intervention
from .trainer import UCRTrainer
from .run_intervention_scan import _set_seed, _write_exports


ABLATIONS = {
    "no_prototype": {"disable_prototype": True},
    "fixed_fusion": {"use_fixed_weights": True, "fixed_recon_weight": 0.5, "fixed_proto_weight": 0.5},
}


def _slice(data, maximum, start):
    if not maximum or maximum >= len(data):
        return data, 0, len(data)
    start = max(0, min(start, len(data) - maximum))
    return data[start:start + maximum], start, start + maximum


def run_one(dataset, ablation, args):
    _set_seed(args.seed)
    train, test, labels = load_mv_dataset(dataset, args.data_root)
    if train is None or test is None or labels is None:
        return None
    train, train_start, train_end = _slice(train, args.max_train_points, args.train_start)
    test, test_start, test_end = _slice(test, args.max_test_points, args.test_start)
    labels = labels[test_start:test_end]
    if len(np.unique(labels)) < 2:
        return None
    train_norm, test_norm, scaler = preprocess_ucr(train, test)
    config = default_config()
    config["model_params"].update({"n_features": train_norm.shape[1], "window_size": args.window_size, "freq_feature_dim": 64, "aggregate": "max", **ABLATIONS[ablation]})
    config["train_params"].update({"epochs": args.epochs, "batch_size": args.batch_size, "patience": args.patience})
    trainer = UCRTrainer(AblationDualPathModel(config), device=args.device)
    losses, _ = trainer.train(train_norm, epochs=args.epochs, batch_size=args.batch_size, learning_rate=config["train_params"]["learning_rate"], patience=args.patience, window_size=args.window_size)
    artifact_dir = os.path.join(args.save_dir, f"{dataset}_{ablation}_seed{args.seed}_artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    trainer.save_model(os.path.join(artifact_dir, "model.pth"))
    with open(os.path.join(artifact_dir, "config.json"), "w", encoding="utf-8") as handle: json.dump(config, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(artifact_dir, "scaler.json"), "w", encoding="utf-8") as handle: json.dump(scaler, handle, ensure_ascii=False, indent=2)
    np.save(os.path.join(artifact_dir, "labels.npy"), labels.astype(np.int8))
    evaluator = UCREvaluator(); rows = []; clean = None
    for kind in args.interventions:
        for strength in args.strengths:
            shifted = apply_intervention(test_norm, kind, strength, seed=args.seed + 1000 * SUPPORTED_INTERVENTIONS.index(kind), affected_fraction=args.affected_fraction)
            scores = trainer.detect_anomalies(shifted, window_size=args.window_size, stride=1, batch_size=256, pool="max", assign_mode="full")
            n = min(len(scores), len(labels)); metrics = evaluator.evaluate(scores[:n], labels[:n])
            if strength == 0 and clean is None: clean = metrics
            score_file = f"scores_{kind}_{strength:g}.npy"; np.save(os.path.join(artifact_dir, score_file), scores[:n].astype(np.float32))
            rows.append({"intervention": kind, "strength": float(strength), "metrics": metrics, "auroc_drop": float(clean["auroc"] - metrics["auroc"]) if clean else 0.0, "auprc_drop": float(clean["auprc"] - metrics["auprc"]) if clean else 0.0, "scores_file": score_file})
    return {"dataset": dataset, "model": ablation, "training": "ablation", "seed": args.seed, "protocol": {"window_size": args.window_size, "aggregate": "max", "pool": "max", "assign_mode": "full", "normalization": "test transformed with training per-channel statistics", "artifact_dir": os.path.relpath(artifact_dir, args.save_dir)}, "data": {"train_slice": [train_start, train_end], "test_slice": [test_start, test_end], "test_anomaly_count": int(np.sum(labels == 1)), "test_anomaly_ratio": float(np.mean(labels == 1)), "n_features": int(train_norm.shape[1])}, "clean_metrics": clean, "scan": rows, "train_losses": losses}


def main():
    parser = argparse.ArgumentParser(description="SMAP/MSL 多变量消融实验")
    parser.add_argument("--data-root", default="./data"); parser.add_argument("--datasets", nargs="+", default=["SMAP", "MSL"]); parser.add_argument("--ablations", nargs="+", choices=list(ABLATIONS), default=list(ABLATIONS)); parser.add_argument("--interventions", nargs="+", choices=SUPPORTED_INTERVENTIONS, default=["offset", "gaussian_noise"]); parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6]); parser.add_argument("--affected-fraction", type=float, default=0.5); parser.add_argument("--max-train-points", type=int, default=3000); parser.add_argument("--max-test-points", type=int, default=3000); parser.add_argument("--train-start", type=int, default=0); parser.add_argument("--test-start", type=int, default=3000); parser.add_argument("--window-size", type=int, default=64); parser.add_argument("--epochs", type=int, default=3); parser.add_argument("--batch-size", type=int, default=128); parser.add_argument("--patience", type=int, default=10); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--device", default=None); parser.add_argument("--save-dir", default="results/formal_ablation_seed42")
    parser.set_defaults(save_dir="results/verified_ablation_v3_seed42")
    args = parser.parse_args(); os.makedirs(args.save_dir, exist_ok=True); summary = {}
    for dataset in args.datasets:
        for ablation in args.ablations:
            result = run_one(dataset.upper(), ablation, args)
            if result is None: continue
            result["protocol"].update({
                "implementation_revision": "ablation_protocol_v3",
                "training_seed_applied": True,
                "affected_fraction": args.affected_fraction,
                "no_prototype_scoring": "pure reconstruction; uncertainty loss disabled",
            })
            summary[f"{dataset.upper()}_{ablation}"] = result
            path = os.path.join(args.save_dir, f"{dataset.upper()}_{ablation}_seed{args.seed}.json")
            with open(path, "w", encoding="utf-8") as handle: json.dump(result, handle, ensure_ascii=False, indent=2)
            print(f"[saved] {path}")
            _write_exports(args.save_dir, {**result, "training": ablation})
    with open(os.path.join(args.save_dir, f"summary_seed{args.seed}.json"), "w", encoding="utf-8") as handle: json.dump({"results": summary, "args": vars(args)}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__": main()
