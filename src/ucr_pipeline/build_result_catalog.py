"""汇总 results/ 下可识别的实验 JSON，生成可审阅的结果目录。"""

import argparse
import csv
import json
from pathlib import Path


def _is_experiment(data):
    return isinstance(data, dict) and data.get("dataset") and data.get("clean_metrics") and data.get("scan")


def collect(results_root):
    rows = []
    for path in sorted(results_root.rglob("*.json")):
        if any((parent / "INVALIDATED.md").exists() for parent in path.parents if parent != results_root.parent):
            continue
        if path.name.startswith("summary") or path.name in {"config.json", "scaler.json", "model.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not _is_experiment(data):
            continue
        clean = data.get("clean_metrics") or {}
        scan = data.get("scan") or []
        rows.append({
            "result_file": str(path),
            "dataset": data.get("dataset"),
            "model": data.get("model", data.get("training", "unknown")),
            "training": data.get("training", "unknown"),
            "seed": data.get("seed"),
            "clean_auroc": clean.get("auroc"),
            "clean_ap": clean.get("auprc"),
            "test_anomaly_count": (data.get("data") or {}).get("test_anomaly_count"),
            "n_features": (data.get("data") or {}).get("n_features"),
            "train_slice": json.dumps((data.get("data") or {}).get("train_slice")),
            "test_slice": json.dumps((data.get("data") or {}).get("test_slice")),
            "window_size": (data.get("protocol") or {}).get("window_size"),
            "scan_rows": len(scan),
            "train_seconds": data.get("train_seconds"),
            "artifact_dir": (data.get("protocol") or {}).get("artifact_dir"),
        })
    return rows


def write_catalog(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["result_file", "dataset", "model", "training", "seed", "clean_auroc", "clean_ap", "test_anomaly_count", "n_features", "scan_rows", "train_seconds", "artifact_dir"]
    csv_path = output_dir / "result_catalog.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / "result_catalog.json"
    json_path.write_text(json.dumps({"count": len(rows), "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = output_dir / "result_catalog.md"
    lines = ["# 实验结果目录", "", f"共识别 **{len(rows)}** 个实验记录（不代表协议一致或可以直接比较）。", "", "| 数据集 | 模型 | seed | Clean AUROC | Clean AP | 干预行数 | 训练秒数 |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        def fmt(value):
            return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)
        lines.append(f"| {row['dataset']} | {row['model']} | {fmt(row['seed'])} | {fmt(row['clean_auroc'])} | {fmt(row['clean_ap'])} | {fmt(row['scan_rows'])} | {fmt(row['train_seconds'])} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


def main():
    parser = argparse.ArgumentParser(description="Build a catalog of experiment result JSON files")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="results/catalog")
    args = parser.parse_args()
    rows = collect(Path(args.results_root))
    paths = write_catalog(rows, Path(args.output_dir))
    print(f"[catalog] {len(rows)} experiments")
    for path in paths:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
