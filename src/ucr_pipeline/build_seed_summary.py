"""汇总多 seed 的正式主模型结果，输出均值/标准差。"""

import argparse
import csv
import json
from pathlib import Path


def summarize(root, seeds, datasets):
    rows = []
    for dataset in datasets:
        for seed in seeds:
            path = root / f"seed{seed}" / f"{dataset}_baseline_seed{seed}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            clean = data["clean_metrics"]
            rows.append({"dataset": dataset, "seed": seed, "intervention": "clean", "strength": 0.0, "auroc": clean.get("auroc"), "ap": clean.get("auprc")})
            for item in data.get("scan", []):
                metrics = item.get("metrics", {})
                rows.append({"dataset": dataset, "seed": seed, "intervention": item.get("intervention"), "strength": item.get("strength"), "auroc": metrics.get("auroc"), "ap": metrics.get("auprc")})
    return rows


def write(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "intervention", "strength", "n_seeds", "auroc_mean", "auroc_std", "ap_mean", "ap_std"]
    grouped = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["intervention"], row["strength"]), []).append(row)
    summary = []
    for (dataset, intervention, strength), items in sorted(grouped.items()):
        auroc = [x["auroc"] for x in items if x["auroc"] is not None]; ap = [x["ap"] for x in items if x["ap"] is not None]
        import numpy as np
        summary.append({"dataset": dataset, "intervention": intervention, "strength": strength, "n_seeds": len(items), "auroc_mean": float(np.mean(auroc)), "auroc_std": float(np.std(auroc, ddof=1)) if len(auroc) > 1 else 0.0, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1)) if len(ap) > 1 else 0.0})
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(summary)
    output.with_suffix(".json").write_text(json.dumps({"rows": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 主模型多 seed 汇总", "", "| 数据集 | 干预 | 强度 | seed 数 | AUROC 均值±标准差 | AP 均值±标准差 |", "|---|---|---:|---:|---:|---:|"]
    for row in summary: lines.append(f"| {row['dataset']} | {row['intervention']} | {row['strength']:.1f} | {row['n_seeds']} | {row['auroc_mean']:.4f} ± {row['auroc_std']:.4f} | {row['ap_mean']:.4f} ± {row['ap_std']:.4f} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", default="results/catalog/dualpath_seed_summary.csv"); parser.add_argument("--seed42-dir", default="results/reproduced_dualpath_seed42"); args = parser.parse_args()
    rows = []
    for seed in (42, 43, 44):
        source = Path(args.seed42_dir) if seed == 42 else Path(f"results/formal_dualpath_seed{seed}")
        for dataset in ("SMAP", "MSL"):
            path = source / (f"{dataset}_baseline_seed42.json" if seed == 42 else f"{dataset}_baseline_seed{seed}.json")
            data = json.loads(path.read_text(encoding="utf-8")); clean = data["clean_metrics"]
            rows.append({"dataset": dataset, "seed": seed, "intervention": "clean", "strength": 0.0, "auroc": clean.get("auroc"), "ap": clean.get("auprc")})
            for item in data.get("scan", []): rows.append({"dataset": dataset, "seed": seed, "intervention": item.get("intervention"), "strength": item.get("strength"), "auroc": item.get("metrics", {}).get("auroc"), "ap": item.get("metrics", {}).get("auprc")})
    write(rows, Path(args.output)); print(f"[seed summary] {len(rows)} raw rows")


if __name__ == "__main__": main()
