"""验证安装、数据、实验资产和结果导出是否满足演示前置条件。"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import streamlit
import torch


REQUIRED_DATA = (
    "data/SMAP/SMAP_train.npy",
    "data/SMAP/SMAP_test.npy",
    "data/SMAP/SMAP_test_label.npy",
    "data/MSL/MSL_train.npy",
    "data/MSL/MSL_test.npy",
    "data/MSL/MSL_test_label.npy",
)

REQUIRED_EXPORTS = (
    "results/catalog/formal_comparison.csv",
    "results/catalog/dualpath_seed_summary.csv",
    "results/catalog/ablation_seed_summary.csv",
    "results/supplementary_segments_v1/segment_metrics.csv",
)


def validate(root: Path):
    checks = []

    def check(name, passed, detail):
        checks.append({"name": name, "status": "passed" if passed else "failed", "detail": detail})

    for relative in REQUIRED_DATA:
        path = root / relative
        check(f"data:{relative}", path.is_file() and path.stat().st_size > 0, str(path))

    for relative in REQUIRED_EXPORTS:
        path = root / relative
        valid = False
        detail = str(path)
        if path.is_file() and path.stat().st_size > 0:
            frame = pd.read_csv(path)
            valid = not frame.empty
            detail = f"{path} ({len(frame)} rows)"
        check(f"export:{relative}", valid, detail)

    replay = root / "results/catalog/clean_env_checkpoint_replay.json"
    replay_ok = False
    if replay.exists():
        data = json.loads(replay.read_text(encoding="utf-8"))
        replay_ok = bool(data.get("results")) and all(row.get("status") == "passed" for row in data["results"])
    check("checkpoint_replay", replay_ok, str(replay))

    result_count = 0
    for path in (root / "results").rglob("*.json"):
        if (path.parent / "INVALIDATED.md").exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("dataset") and data.get("clean_metrics") and data.get("scan"):
            result_count += 1
    check("discoverable_results", result_count > 0, f"{result_count} result records")

    report = {
        "status": "passed" if all(item["status"] == "passed" for item in checks) else "failed",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "streamlit": streamlit.__version__,
        },
        "checks": checks,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path("results/catalog/environment_validation.json"))
    args = parser.parse_args()
    report = validate(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
