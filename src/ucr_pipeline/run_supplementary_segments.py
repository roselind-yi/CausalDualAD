"""使用冻结 checkpoint 评估预先固定的连续额外片段，不训练或调参。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .ablation import AblationDualPathModel
from .data import load_mv_dataset
from .model import DualPathModel
from .reconstruction_baseline import MeanReconstructionBaseline, window_max_full_scores
from .trainer import UCRTrainer


def sources(dataset):
    for seed in (42, 43, 44):
        root = "reproduced_dualpath_seed42" if seed == 42 else f"formal_dualpath_seed{seed}"
        yield Path("results") / root / f"{dataset}_baseline_seed{seed}.json", "dualpath"
    for method in ("no_prototype", "fixed_fusion"):
        yield Path("results/verified_ablation_v3_seed42") / f"{dataset}_{method}_seed42.json", method
    yield Path("results/aligned_baseline_seed42") / f"{dataset}_results.json", "mean_reconstruction"


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"selection_rule": "Two consecutive 3000-point blocks immediately after the development block; no selection by labels or scores",
                "test_slices": [[6000, 9000], [9000, 12000]], "training": "Frozen existing checkpoints; no retraining",
                "scope": "Supplementary evaluation, not an untouched final test or full-dataset benchmark",
                "sources": [str(path) for dataset in ("SMAP", "MSL") for path, _ in sources(dataset)]}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing manifest differs; use another output directory")
    # 在任何数据标签和分数评估前落盘固定规则。
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for dataset in ("SMAP", "MSL"):
        _, test, labels = load_mv_dataset(dataset, args.data_root)
        if len(test) < 12000 or len(test) != len(labels):
            raise ValueError(f"{dataset}: insufficient or mismatched test data")
        for path, method in sources(dataset):
            if (path.parent / "INVALIDATED.md").exists():
                raise ValueError(f"Invalid source: {path}")
            result = json.loads(path.read_text(encoding="utf-8"))
            protocol = result["protocol"]
            artifacts = path.parent / protocol["artifact_dir"]
            scaler = json.loads((artifacts / "scaler.json").read_text(encoding="utf-8"))
            if method == "mean_reconstruction":
                baseline = MeanReconstructionBaseline.load(str(artifacts / "model.json"))
            else:
                config = json.loads((artifacts / "config.json").read_text(encoding="utf-8"))
                cls = DualPathModel if method == "dualpath" else AblationDualPathModel
                trainer = UCRTrainer(cls(config), device="cpu")
                trainer.load_model(str(artifacts / "model.pth"))
            for start, end in manifest["test_slices"]:
                x = np.nan_to_num(np.asarray(test[start:end], dtype=np.float32), nan=0, posinf=0, neginf=0)
                x = np.clip((x - np.asarray(scaler["mean"], dtype=np.float32)) /
                            np.asarray(scaler["std"], dtype=np.float32), -5, 5)
                y = labels[start:end]
                if method == "mean_reconstruction":
                    scores = window_max_full_scores(baseline.score(x), protocol["window_size"])
                else:
                    scores = trainer.detect_anomalies(x, window_size=protocol["window_size"],
                                                     stride=1, batch_size=256, pool=protocol["pool"],
                                                     assign_mode=protocol["assign_mode"])
                if len(scores) != len(y) or not np.isfinite(scores).all():
                    raise ValueError("Invalid scores")
                stem = f"{dataset}_{method}_seed{result['seed']}_{start}_{end}"
                np.savez_compressed(args.output / f"{stem}.npz", scores=scores, labels=y)
                two_classes = len(np.unique(y)) == 2
                row = {"dataset": dataset, "method": method, "seed": result["seed"],
                       "test_start": start, "test_end": end, "anomaly_count": int(np.sum(y == 1)),
                       "anomaly_ratio": float(np.mean(y == 1)), "status": "evaluated" if two_classes else "single_class",
                       "auroc": float(roc_auc_score(y, scores)) if two_classes else None,
                       "ap": float(average_precision_score(y, scores)) if two_classes else None,
                       "source_result": str(path), "scores_file": f"{stem}.npz"}
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                with (args.output / "segment_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader(); writer.writerows(rows)
    (args.output / "completion.json").write_text(json.dumps({"status": "complete", "rows": len(rows)}), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", type=Path, default=Path("results/supplementary_segments_v1"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
