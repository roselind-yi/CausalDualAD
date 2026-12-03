#!/usr/bin/env python3
"""Plan D D1：训练干净模型并扫描受控干预下的性能衰减。"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from . import (
    DualPathModel,
    UCREvaluator,
    UCRTrainer,
    default_config,
    load_mv_dataset,
    preprocess_ucr,
)
from .interventions import SUPPORTED_INTERVENTIONS, apply_intervention
from .consistency_trainer import ConsistencyTrainer


def _write_exports(save_dir, result):
    """Write reviewer-friendly flat exports next to the canonical JSON."""
    rows = []
    for item in result.get("scan", []):
        metrics = item.get("metrics", {})
        rows.append({
            "dataset": result.get("dataset"),
            "seed": result.get("seed"),
            "training": result.get("training"),
            "intervention": item.get("intervention"),
            "strength": item.get("strength"),
            "auroc": metrics.get("auroc"),
            "auprc": metrics.get("auprc"),
            "auroc_drop": item.get("auroc_drop"),
            "auprc_drop": item.get("auprc_drop"),
            "scores_file": item.get("scores_file"),
        })
    metrics_path = os.path.join(save_dir, f"{result['dataset']}_{result['training']}_seed{result['seed']}_metrics.csv")
    with open(metrics_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["dataset", "seed", "training"])
        writer.writeheader()
        writer.writerows(rows)

    loss_path = os.path.join(save_dir, f"{result['dataset']}_{result['training']}_seed{result['seed']}_train_losses.csv")
    with open(loss_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "loss"])
        writer.writerows(enumerate(result.get("train_losses", []), start=1))

    summary_path = os.path.join(save_dir, f"{result['dataset']}_{result['training']}_seed{result['seed']}_summary.md")
    clean = result.get("clean_metrics") or {}
    protocol = result.get("protocol", {})
    data = result.get("data", {})
    lines = [
        f"# {result['dataset']} · {result['training']} · seed {result['seed']}",
        "", "## Clean 指标", "",
        f"- AUROC: `{clean.get('auroc', 'N/A')}`",
        f"- AP（结果字段 auprc）: `{clean.get('auprc', 'N/A')}`",
        "", "## 数据范围", "",
        f"- train: `{data.get('train_slice')}`; test: `{data.get('test_slice')}`",
        f"- 通道数: `{data.get('n_features')}`; 异常点数: `{data.get('test_anomaly_count')}`",
        "", "## 评估协议", "",
        f"- window={protocol.get('window_size')}, aggregate={protocol.get('aggregate')}, pool={protocol.get('pool')}",
        f"- normalization: {protocol.get('normalization')}",
        "", "指标明细见同目录下的 `*_metrics.csv`，训练曲线见 `*_train_losses.csv`。",
    ]
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return {"metrics_csv": metrics_path, "losses_csv": loss_path, "summary_md": summary_path}


def _slice(data, max_points, start):
    if not max_points or max_points >= len(data):
        return data, 0, len(data)
    start = max(0, min(start, len(data) - max_points))
    end = start + max_points
    return data[start:end], start, end


def _set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _config(n_features, args):
    config = default_config()
    config["model_params"].update({
        "n_features": n_features,
        "window_size": args.window_size,
        "freq_feature_dim": 64,
        "aggregate": "max",
    })
    config["train_params"].update({
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
    })
    return config


def run_dataset(name, args):
    print(f"\n{'=' * 70}\nPlan D 干预扫描: {name}\n{'=' * 70}")
    _set_seed(args.seed)
    train, test, label = load_mv_dataset(name, args.data_root)
    if train is None or test is None or label is None:
        print(f"[跳过] {name} 数据或标签不可用")
        return None

    train, train_start, train_end = _slice(train, args.max_train_points, args.train_start)
    test, test_start, test_end = _slice(test, args.max_test_points, args.test_start)
    label = label[test_start:test_end]
    anomaly_count = int(np.sum(label == 1))
    if len(np.unique(label)) < 2:
        print(f"[跳过] 测试片段 [{test_start},{test_end}) 只有单一标签")
        return None
    print(f"train=[{train_start},{train_end}) test=[{test_start},{test_end}) "
          f"异常={anomaly_count}/{len(label)} ({np.mean(label):.4%})")

    # 同一数据集使用训练统计量标准化，避免测试集统计量泄漏。
    train_norm, test_norm, scaler = preprocess_ucr(train, test)
    n_features = train_norm.shape[1]
    config = _config(n_features, args)
    if args.training == "consistency":
        trainer = ConsistencyTrainer(DualPathModel(config), device=args.device)
    else:
        trainer = UCRTrainer(DualPathModel(config), device=args.device)

    # 每次运行都保留可恢复的实验资产，供界面和报告直接读取。
    artifact_dir = os.path.join(args.save_dir, f"{name.upper()}_{args.training}_seed{args.seed}_artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    with open(os.path.join(artifact_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(artifact_dir, "scaler.json"), "w", encoding="utf-8") as f:
        json.dump(scaler, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(artifact_dir, "labels.npy"), label.astype(np.int8))

    t0 = time.time()
    if args.training == "consistency":
        train_losses = trainer.train_consistency(
            train_norm,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=config["train_params"]["learning_rate"],
            window_size=args.window_size,
            interventions=args.train_interventions,
            strengths=args.train_strengths,
            affected_fraction=args.affected_fraction,
            lambda_aug=args.lambda_aug,
            lambda_score=args.lambda_score,
            consistency_mode=args.consistency_mode,
            seed=args.seed,
        )
    else:
        train_losses, _ = trainer.train(
            train_norm,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=config["train_params"]["learning_rate"],
            patience=args.patience,
            window_size=args.window_size,
        )
    train_seconds = time.time() - t0
    trainer.save_model(os.path.join(artifact_dir, "model.pth"))

    evaluator = UCREvaluator()
    rows = []
    clean_metrics = None
    for kind in args.interventions:
        for strength in args.strengths:
            shifted = apply_intervention(
                test_norm, kind, strength,
                seed=args.seed + 1000 * SUPPORTED_INTERVENTIONS.index(kind),
                affected_fraction=args.affected_fraction,
            )
            scores = trainer.detect_anomalies(
                shifted,
                window_size=args.window_size,
                stride=1,
                batch_size=256,
                pool="max",
                assign_mode="full",
            )
            n = min(len(scores), len(label))
            metrics = evaluator.evaluate(scores[:n], label[:n])
            score_file = f"scores_{kind}_{strength:g}.npy"
            np.save(os.path.join(artifact_dir, score_file), scores[:n].astype(np.float32))
            if strength == 0 and clean_metrics is None:
                clean_metrics = metrics
            row = {
                "intervention": kind,
                "strength": float(strength),
                "metrics": metrics,
                "scores_file": score_file,
            }
            if clean_metrics is not None:
                row["auroc_drop"] = float(clean_metrics["auroc"] - metrics["auroc"])
                row["auprc_drop"] = float(clean_metrics["auprc"] - metrics["auprc"])
            rows.append(row)
            print(f"  {kind:<16} r={strength:.2f} "
                  f"AUROC={metrics['auroc']:.4f} AUPRC={metrics['auprc']:.4f} "
                  f"drop={row.get('auroc_drop', 0):+.4f}")

    result = {
        "dataset": name,
        "seed": args.seed,
        "training": args.training,
        "protocol": {
            "window_size": args.window_size,
            "aggregate": "max",
            "pool": "max",
            "assign_mode": "full",
            "normalization": "test transformed with training per-channel statistics",
            "affected_fraction": args.affected_fraction,
            "lambda_aug": args.lambda_aug,
            "lambda_score": args.lambda_score,
            "consistency_mode": args.consistency_mode,
            "artifact_dir": os.path.relpath(artifact_dir, args.save_dir),
        },
        "data": {
            "train_slice": [train_start, train_end],
            "test_slice": [test_start, test_end],
            "test_anomaly_count": anomaly_count,
            "test_anomaly_ratio": float(np.mean(label == 1)),
            "n_features": n_features,
        },
        "clean_metrics": clean_metrics,
        "scan": rows,
        "train_losses": train_losses,
        "train_seconds": train_seconds,
    }
    return result


def main():
    p = argparse.ArgumentParser(description="Plan D 受控干预性能衰减扫描")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--datasets", nargs="+", default=["SMAP", "MSL"])
    p.add_argument("--interventions", nargs="+", default=list(SUPPORTED_INTERVENTIONS),
                   choices=SUPPORTED_INTERVENTIONS)
    p.add_argument("--strengths", nargs="+", type=float,
                   default=[0.0, 0.1, 0.2, 0.4, 0.6])
    p.add_argument("--affected-fraction", type=float, default=0.5)
    p.add_argument("--training", choices=["baseline", "consistency"], default="baseline")
    p.add_argument("--train-interventions", nargs="+",
                   default=list(SUPPORTED_INTERVENTIONS), choices=SUPPORTED_INTERVENTIONS)
    p.add_argument("--train-strengths", nargs="+", type=float, default=[0.1, 0.2, 0.4])
    p.add_argument("--lambda-aug", type=float, default=0.0,
                   help="增强分支基础损失权重；MVP 默认关闭以保护干净性能")
    p.add_argument("--lambda-score", type=float, default=0.01)
    p.add_argument("--consistency-mode", choices=["raw", "normalized"],
                   default="normalized")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--window-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--max-train-points", type=int, default=8000)
    p.add_argument("--max-test-points", type=int, default=8000)
    p.add_argument("--train-start", type=int, default=0)
    p.add_argument("--test-start", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--save-dir", default="results/intervention_scan")
    args = p.parse_args()

    invalid = [r for r in args.strengths if not 0.0 <= r <= 1.0]
    if invalid:
        p.error(f"干预强度必须在 [0,1]，收到 {invalid}")
    os.makedirs(args.save_dir, exist_ok=True)

    results = {}
    for name in args.datasets:
        result = run_dataset(name.upper(), args)
        if result is None:
            continue
        results[name.upper()] = result
        path = os.path.join(
            args.save_dir, f"{name.upper()}_{args.training}_seed{args.seed}.json"
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        print(f"[保存] {path}")
        exports = _write_exports(args.save_dir, result)
        for export_path in exports.values():
            print(f"[导出] {export_path}")

    summary_path = os.path.join(
        args.save_dir, f"summary_{args.training}_seed{args.seed}.json"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "args": vars(args)}, f,
                  indent=2, ensure_ascii=False, default=str)
    print(f"[保存] {summary_path}")


if __name__ == "__main__":
    main()
