"""在独立进程中加载实验资产，复验 clean 分数、标签与训练标准化参数。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .ablation import AblationDualPathModel
from .data import load_mv_dataset, preprocess_ucr
from .evaluation import UCREvaluator
from .model import DualPathModel
from .trainer import UCRTrainer


def verify(path, data_root):
    result = json.loads(path.read_text(encoding="utf-8"))
    if (path.parent / "INVALIDATED.md").exists():
        raise ValueError("Result directory is invalidated")
    protocol = result["protocol"]
    artifacts = path.parent / protocol["artifact_dir"]
    config = json.loads((artifacts / "config.json").read_text(encoding="utf-8"))
    scaler = json.loads((artifacts / "scaler.json").read_text(encoding="utf-8"))
    train, test, labels = load_mv_dataset(result["dataset"], data_root)
    train = train[slice(*result["data"]["train_slice"])]
    test_slice = slice(*result["data"]["test_slice"])
    test, labels = test[test_slice], labels[test_slice]
    _, test_norm, expected_scaler = preprocess_ucr(train, test)
    np.testing.assert_allclose(scaler["mean"], expected_scaler["mean"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(scaler["std"], expected_scaler["std"], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(np.load(artifacts / "labels.npy"), labels)
    # 实际回放使用保存的 scaler；上面的比较独立验证它来自指定训练片段。
    clean_test = np.nan_to_num(np.asarray(test, dtype=np.float32), nan=0, posinf=0, neginf=0)
    test_norm = np.clip((clean_test - np.asarray(scaler["mean"], dtype=np.float32)) /
                        np.asarray(scaler["std"], dtype=np.float32), -5, 5)
    model_type = AblationDualPathModel if result.get("training") == "ablation" else DualPathModel
    trainer = UCRTrainer(model_type(config), device="cpu")
    trainer.load_model(str(artifacts / "model.pth"))
    scores = trainer.detect_anomalies(test_norm, window_size=protocol["window_size"],
                                     stride=1, batch_size=256, pool=protocol["pool"],
                                     assign_mode=protocol["assign_mode"])
    clean_rows = [row for row in result["scan"] if row["strength"] == 0]
    if not clean_rows:
        raise ValueError("No clean scores to verify")
    errors = []
    for row in clean_rows:
        saved = np.load(artifacts / row["scores_file"])
        np.testing.assert_allclose(scores, saved, rtol=1e-5, atol=1e-6)
        errors.append(float(np.max(np.abs(scores - saved))))
    metrics = UCREvaluator().evaluate(scores, labels)
    for field in ("auroc", "auprc"):
        np.testing.assert_allclose(metrics[field], result["clean_metrics"][field], rtol=0, atol=1e-6)
    return {"result_file": str(path), "status": "passed", "n_points": len(scores),
            "clean_score_files_checked": len(clean_rows), "max_abs_score_error": max(errors),
            "auroc": metrics["auroc"], "ap": metrics["auprc"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", type=Path, default=Path("results/catalog/checkpoint_replay.json"))
    args = parser.parse_args()
    rows = []
    for path in args.results:
        try:
            rows.append(verify(path, args.data_root))
        except Exception as error:
            rows.append({"result_file": str(path), "status": "failed", "error": str(error)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scope": "Clean checkpoint replay only; does not validate training provenance or full-environment reproducibility", "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(row["status"] != "passed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
