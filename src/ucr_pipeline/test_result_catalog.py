import json

from .build_result_catalog import collect, write_catalog


def test_catalog_collects_only_comparable_experiments(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    (root / "valid.json").write_text(json.dumps({
        "dataset": "SMAP", "training": "baseline", "seed": 42,
        "clean_metrics": {"auroc": 0.9, "auprc": 0.8}, "scan": [{"strength": 0.0}],
    }), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps({"results": {}}), encoding="utf-8")
    rows = collect(root)
    assert len(rows) == 1
    assert rows[0]["dataset"] == "SMAP"


def test_invalidated_experiments_are_excluded(tmp_path):
    invalid = tmp_path / "old"
    invalid.mkdir()
    (invalid / "INVALIDATED.md").write_text("Invalid protocol", encoding="utf-8")
    (invalid / "experiment.json").write_text(json.dumps({
        "dataset": "SMAP", "clean_metrics": {"auroc": 0.9},
        "scan": [{"strength": 0.0}],
    }), encoding="utf-8")
    assert collect(tmp_path) == []


def test_catalog_writes_csv_json_and_markdown(tmp_path):
    output = tmp_path / "catalog"
    paths = write_catalog([{
        "result_file": "x.json", "dataset": "SMAP", "model": "baseline",
        "training": "baseline", "seed": 42, "clean_auroc": 0.9,
        "clean_ap": 0.8, "test_anomaly_count": 2, "n_features": 25,
        "scan_rows": 3, "train_seconds": 1.2, "artifact_dir": "artifacts",
    }], output)
    assert all(path.exists() for path in paths)
    assert "SMAP" in paths[2].read_text(encoding="utf-8")
