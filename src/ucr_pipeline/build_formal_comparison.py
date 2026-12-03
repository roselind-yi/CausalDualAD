"""生成同一数据协议下的主模型与重构基线对比表。"""

import argparse
import csv
import json
from pathlib import Path


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(main_dir, baseline_dir, datasets, ablation_dir=None):
    rows = []
    scan_rows = []
    for dataset in datasets:
        main = _load(main_dir / f"{dataset}_baseline_seed42.json")
        baseline = _load(baseline_dir / f"{dataset}_results.json")
        for field in ("train_slice", "test_slice", "n_features", "test_anomaly_count"):
            if main.get("data", {}).get(field) != baseline.get("data", {}).get(field):
                raise ValueError(f"baseline protocol mismatch for {dataset}: {field}")
        for field in ("window_size", "aggregate", "pool", "assign_mode", "normalization", "affected_fraction"):
            if main.get("protocol", {}).get(field) != baseline.get("protocol", {}).get(field):
                raise ValueError(f"baseline protocol mismatch for {dataset}: {field}")
        for label, result in [("dualpath", main), ("mean_reconstruction", baseline)]:
            clean = result["clean_metrics"]
            rows.append({"dataset": dataset, "method": label, "seed": result.get("seed"), "train_slice": result["data"]["train_slice"], "test_slice": result["data"]["test_slice"], "clean_auroc": clean.get("auroc"), "clean_ap": clean.get("auprc"), "n_features": result["data"].get("n_features")})
            for item in result.get("scan", []):
                metrics = item.get("metrics", {})
                scan_rows.append({"dataset": dataset, "method": label, "intervention": item.get("intervention"), "strength": item.get("strength"), "auroc": metrics.get("auroc"), "ap": metrics.get("auprc"), "auroc_drop": item.get("auroc_drop"), "ap_drop": item.get("auprc_drop")})
        if ablation_dir:
            if (ablation_dir / "INVALIDATED.md").exists():
                raise ValueError(f"invalidated ablation directory: {ablation_dir}")
            for label in ("no_prototype", "fixed_fusion"):
                result_path = ablation_dir / f"{dataset}_{label}_seed42.json"
                if not result_path.exists():
                    continue
                result = _load(result_path)
                if result.get("protocol", {}).get("implementation_revision") != "ablation_protocol_v3":
                    raise ValueError(f"unverified ablation implementation: {result_path}")
                for field in ("train_slice", "test_slice", "n_features", "test_anomaly_count"):
                    if result["data"].get(field) != main["data"].get(field):
                        raise ValueError(f"{dataset}/{label}: mismatched {field}")
                for field in ("window_size", "aggregate", "pool", "assign_mode", "normalization"):
                    if result["protocol"].get(field) != main["protocol"].get(field):
                        raise ValueError(f"{dataset}/{label}: mismatched {field}")
                if result.get("seed") != main.get("seed"):
                    raise ValueError(f"{dataset}/{label}: mismatched seed")
                main_config = _load(main_dir / main["protocol"]["artifact_dir"] / "config.json")
                ablation_config = _load(ablation_dir / result["protocol"]["artifact_dir"] / "config.json")
                allowed = {"disable_prototype"} if label == "no_prototype" else {"use_fixed_weights", "fixed_recon_weight", "fixed_proto_weight"}
                for config in (main_config, ablation_config):
                    config["model_params"] = {key: value for key, value in config["model_params"].items() if key not in allowed}
                if main_config != ablation_config:
                    raise ValueError(f"{dataset}/{label}: non-target configuration differs")
                clean = result["clean_metrics"]
                rows.append({"dataset": dataset, "method": label, "seed": result.get("seed"), "train_slice": result["data"]["train_slice"], "test_slice": result["data"]["test_slice"], "clean_auroc": clean.get("auroc"), "clean_ap": clean.get("auprc"), "n_features": result["data"].get("n_features")})
                for item in result.get("scan", []):
                    metrics = item.get("metrics", {})
                    scan_rows.append({"dataset": dataset, "method": label, "intervention": item.get("intervention"), "strength": item.get("strength"), "auroc": metrics.get("auroc"), "ap": metrics.get("auprc"), "auroc_drop": item.get("auroc_drop"), "ap_drop": item.get("auprc_drop")})
    return rows, scan_rows


def write(rows, scan_rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_fields = list(rows[0])
    scan_fields = list(scan_rows[0])
    for name, data, fields in [("formal_comparison.csv", rows, summary_fields), ("formal_intervention_comparison.csv", scan_rows, scan_fields)]:
        with (output_dir / name).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader(); writer.writerows(data)
    lines = ["# 开发片段对比表", "", "协议：seed=42，训练区间 `[0,3000)`，测试区间 `[3000,6000)`；AP 为 average precision。", "", "仅代表开发片段，不是全量数据集结论。主模型使用资产完整的新重跑；消融仅纳入 v3，并校验非目标配置一致。均值基线已对齐 window64/max/full 评分，历史逐点基线不用于本表。", "", "| 数据集 | 方法 | Clean AUROC | Clean AP |", "|---|---|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['method']} | {row['clean_auroc']:.4f} | {row['clean_ap']:.4f} |")
    lines.extend(["", "干预明细见 `formal_intervention_comparison.csv`。"])
    (output_dir / "formal_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-dir", default="results/reproduced_dualpath_seed42")
    parser.add_argument("--baseline-dir", default="results/aligned_baseline_seed42")
    parser.add_argument("--output-dir", default="results/catalog")
    parser.add_argument("--ablation-dir", default="results/verified_ablation_v3_seed42")
    args = parser.parse_args()
    rows, scan_rows = compare(Path(args.main_dir), Path(args.baseline_dir), ["SMAP", "MSL"], Path(args.ablation_dir))
    write(rows, scan_rows, Path(args.output_dir))
    print(f"[formal comparison] {len(rows)} summary rows, {len(scan_rows)} intervention rows")


if __name__ == "__main__":
    main()
