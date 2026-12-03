"""汇总 v3 必要消融的三 seed clean 指标。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def build(root: Path, seeds=(42, 43, 44), datasets=("SMAP", "MSL"), methods=("no_prototype", "fixed_fusion")):
    raw = []
    for seed in seeds:
        directory = root.parent / f"{root.name}_seed{seed}"
        for dataset in datasets:
            for method in methods:
                path = directory / f"{dataset}_{method}_seed{seed}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                metrics = data["clean_metrics"]
                raw.append({"dataset": dataset, "method": method, "seed": seed,
                            "auroc": metrics.get("auroc"), "ap": metrics.get("auprc"),
                            "source": str(path)})
    summary = []
    for dataset in datasets:
        for method in methods:
            rows = [row for row in raw if row["dataset"] == dataset and row["method"] == method]
            auroc = np.asarray([row["auroc"] for row in rows], dtype=float)
            ap = np.asarray([row["ap"] for row in rows], dtype=float)
            summary.append({"dataset": dataset, "method": method, "n_seeds": len(rows),
                            "auroc_mean": float(auroc.mean()), "auroc_std": float(auroc.std(ddof=1)),
                            "ap_mean": float(ap.mean()), "ap_std": float(ap.std(ddof=1))})
    return raw, summary


def write(raw, summary, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    output.with_suffix(".json").write_text(json.dumps({"raw": raw, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# v3 必要消融三 seed 汇总", "", "| 数据集 | 方法 | seed 数 | AUROC 均值±标准差 | AP 均值±标准差 |", "|---|---|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['dataset']} | {row['method']} | {row['n_seeds']} | {row['auroc_mean']:.4f} ± {row['auroc_std']:.4f} | {row['ap_mean']:.4f} ± {row['ap_std']:.4f} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/verified_ablation_v3"))
    parser.add_argument("--output", type=Path, default=Path("results/catalog/ablation_seed_summary.csv"))
    args = parser.parse_args()
    raw, summary = build(args.root)
    write(raw, summary, args.output)
    print(f"[ablation seed summary] {len(raw)} raw rows, {len(summary)} summary rows")


if __name__ == "__main__":
    main()
