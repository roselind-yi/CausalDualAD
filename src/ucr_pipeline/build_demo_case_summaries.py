"""Build compact, thresholded summaries for the three fixed UCR demo cases."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .ablation import AblationDualPathModel
from .data import load_ucr_dataset, preprocess_ucr
from .trainer import UCRTrainer


def regions(mask):
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [[int(a), int(b)] for a, b in zip(starts, ends)]


def summarize(dataset_id, variant, data_root, results_root):
    run = results_root / f"UCR_{dataset_id}_{variant}_seed42"
    saved = json.loads((run / "result.json").read_text(encoding="utf-8"))
    train, test, labels = load_ucr_dataset(dataset_id, data_root)
    train_norm, test_norm, scaler = preprocess_ucr(train, test)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    if len(test_norm) != len(labels):
        raise ValueError(f"UCR_{dataset_id}: test/label length mismatch")
    cfg = saved["config"]
    model = AblationDualPathModel(cfg)
    trainer = UCRTrainer(model, device="cpu")
    trainer.load_model(str(run / "model.pth"))
    calibration_scores = trainer.detect_anomalies(
        train_norm, window_size=saved["protocol"]["window"], stride=1,
        batch_size=256, pool=saved["protocol"]["pool"],
        assign_mode=saved["protocol"]["assignment"])
    replay_scores = trainer.detect_anomalies(
        test_norm, window_size=saved["protocol"]["window"], stride=1,
        batch_size=256, pool=saved["protocol"]["pool"],
        assign_mode=saved["protocol"]["assignment"])
    original_scores = np.load(run / "scores.npy").reshape(-1)
    np.testing.assert_allclose(replay_scores, original_scores, rtol=1e-5, atol=1e-6)
    threshold = float(np.quantile(calibration_scores, .99))
    predicted = replay_scores > threshold
    tp = predicted & labels
    fp = predicted & ~labels
    fn = ~predicted & labels
    tn = ~predicted & ~labels
    p = float(tp.sum() / max(predicted.sum(), 1))
    r = float(tp.sum() / max(labels.sum(), 1))
    f1 = 2 * p * r / max(p + r, 1e-15)
    return {
        "dataset_id": dataset_id, "variant": variant, "seed": 42,
        "role": {99: "success", 130: "boundary", 40: "failure"}[dataset_id],
        "protocol": "developmental_pipeline_check; threshold re-derived from train-score 99th percentile",
        "threshold": threshold, "threshold_rule": "train score quantile 0.99; alert iff score > threshold",
        "test_points": int(len(labels)), "anomaly_points": int(labels.sum()),
        "anomaly_ratio": float(labels.mean()), "predicted_points": int(predicted.sum()),
        "confusion": {"tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()), "tn": int(tn.sum())},
        "metrics_at_calibrated_threshold": {"precision": p, "recall": r, "f1": f1,
            "auroc": float(saved["auroc"]), "ap": float(saved["ap"])},
        "regions_half_open": {"alerts": regions(predicted), "false_positives": regions(fp),
            "false_negatives": regions(fn)},
        "data_hashes": saved["data_hashes"],
        "replay": {"status": "passed", "max_abs_score_error": float(np.max(np.abs(replay_scores-original_scores)))},
        "artifacts": {"run_dir": str(run), "model": str(run / "model.pth"),
            "scores": str(run / "scores.npy"), "labels": str(run / "labels.npy")},
        "preprocessing": scaler,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--results-root", type=Path, default=Path("results/ucr_decision_v3"))
    p.add_argument("--output-dir", type=Path, default=Path("results/ucr_evidence_inventory/demo_cases"))
    args = p.parse_args()
    cases = [(i, v) for i in (99, 130, 40)
             for v in ("reconstruction_only", "single_scale_24")]
    summaries = [summarize(i, v, args.data_root, args.results_root) for i, v in cases]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in summaries:
        path = args.output_dir / f"UCR_{row['dataset_id']}_{row['variant']}_summary.json"
        path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "index.json").write_text(json.dumps({
        "scope": "Fixed demo cases; threshold calibrated from training scores; test labels used only for evaluation/region annotation.",
        "cases": [{"dataset_id": r["dataset_id"], "role": r["role"], "variant": r["variant"],
                   "summary": f"UCR_{r['dataset_id']}_{r['variant']}_summary.json"} for r in summaries]
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output_dir / "overview.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset_id", "role", "variant", "test_points",
            "anomaly_points", "anomaly_ratio", "threshold", "alert_points", "tp", "fp", "fn", "tn",
            "precision", "recall", "f1", "auroc", "ap", "replay_max_abs_error"])
        writer.writeheader()
        for row in summaries:
            cm, metrics = row["confusion"], row["metrics_at_calibrated_threshold"]
            writer.writerow({"dataset_id": row["dataset_id"], "role": row["role"], "variant": row["variant"],
                "test_points": row["test_points"], "anomaly_points": row["anomaly_points"],
                "anomaly_ratio": row["anomaly_ratio"], "threshold": row["threshold"],
                "alert_points": row["predicted_points"], **cm, **metrics,
                "replay_max_abs_error": row["replay"]["max_abs_score_error"]})
    print(json.dumps([{k: row[k] for k in ("dataset_id", "variant", "threshold", "confusion", "metrics_at_calibrated_threshold", "replay")} for row in summaries], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
