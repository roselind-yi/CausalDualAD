"""汇总均值重构基线的多 seed 稳定性。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", default="results/catalog/baseline_seed_summary.csv"); parser.add_argument("--root-prefix", default="results/aligned_baseline_seed"); args = parser.parse_args()
    raw = []
    for seed in (42, 43, 44):
        root = Path(f"{args.root_prefix}{seed}")
        for dataset in ("SMAP", "MSL"):
            data = json.loads((root / f"{dataset}_results.json").read_text(encoding="utf-8"))
            raw.append({"dataset": dataset, "seed": seed, "intervention": "clean", "strength": 0.0, "auroc": data["clean_metrics"]["auroc"], "ap": data["clean_metrics"]["auprc"]})
            for item in data["scan"]:
                raw.append({"dataset": dataset, "seed": seed, "intervention": item["intervention"], "strength": item["strength"], "auroc": item["metrics"]["auroc"], "ap": item["metrics"]["auprc"]})
    groups = {}
    for row in raw: groups.setdefault((row["dataset"], row["intervention"], row["strength"]), []).append(row)
    rows = []
    for (dataset, intervention, strength), items in sorted(groups.items()):
        auroc = [x["auroc"] for x in items]; ap = [x["ap"] for x in items]
        rows.append({"dataset": dataset, "intervention": intervention, "strength": strength, "n_seeds": len(items), "auroc_mean": float(np.mean(auroc)), "auroc_std": float(np.std(auroc, ddof=1)), "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1))})
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps({"note": "Deterministic mean reconstruction: clean repeats are identical, not independent training replicates. Intervention spread reflects intervention randomness.", "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[baseline seed summary] {len(rows)} rows")


if __name__ == "__main__": main()
