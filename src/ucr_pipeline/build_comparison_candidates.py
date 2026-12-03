"""从结果目录生成对比候选表，并显式标记重复实验。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .build_result_catalog import collect


def build_candidates(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row.get("dataset"), row.get("model"), row.get("seed"), row.get("train_slice"), row.get("test_slice"), row.get("window_size"))
        groups[key].append(row)
    candidates = []
    for key, items in sorted(groups.items(), key=lambda pair: tuple(str(value) for value in pair[0])):
        aurocs = [float(x["clean_auroc"]) for x in items if x.get("clean_auroc") is not None]
        aps = [float(x["clean_ap"]) for x in items if x.get("clean_ap") is not None]
        for index, item in enumerate(items, start=1):
            candidates.append({
                "dataset": key[0], "model": key[1], "seed": key[2], "train_slice": key[3], "test_slice": key[4], "window_size": key[5],
                "duplicate_count": len(items), "candidate_index": index,
                "status": "duplicate_group" if len(items) > 1 else "single_candidate",
                "clean_auroc": item.get("clean_auroc"), "clean_ap": item.get("clean_ap"),
                "group_auroc_min": min(aurocs) if aurocs else None,
                "group_auroc_max": max(aurocs) if aurocs else None,
                "group_ap_min": min(aps) if aps else None,
                "group_ap_max": max(aps) if aps else None,
                "result_file": item.get("result_file"),
            })
    return candidates


def write_candidates(candidates, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(candidates[0]) if candidates else ["dataset", "model", "seed", "status", "result_file"]
    csv_path = output_dir / "comparison_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidates)
    json_path = output_dir / "comparison_candidates.json"
    json_path.write_text(json.dumps({"count": len(candidates), "candidates": candidates}, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = output_dir / "comparison_candidates.md"
    lines = ["# 对比候选表", "", "同一数据集、模型和 seed 出现多条记录时，保留全部记录并标记为 `duplicate_group`，不得直接平均。", "", "| 数据集 | 模型 | seed | 状态 | AUROC | AP | 重复数 | 结果文件 |", "|---|---|---:|---|---:|---:|---:|---|"]
    for row in candidates:
        lines.append(f"| {row['dataset']} | {row['model']} | {row['seed']} | {row['status']} | {row['clean_auroc']} | {row['clean_ap']} | {row['duplicate_count']} | `{row['result_file']}` |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


def main():
    parser = argparse.ArgumentParser(description="Build comparison candidates from experiment catalog")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="results/catalog")
    args = parser.parse_args()
    candidates = build_candidates(collect(Path(args.results_root)))
    for path in write_candidates(candidates, Path(args.output_dir)):
        print(f"[saved] {path}")
    print(f"[comparison] {len(candidates)} candidates")


if __name__ == "__main__":
    main()
