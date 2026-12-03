import numpy as np

from .audit_ucr import audit_dataset, write_manifest


def _write_triplet(root, dataset_id=1, labels=None):
    np.save(root / f"UCR_{dataset_id}_train.npy", np.linspace(0, 1, 120, dtype=np.float32))
    np.save(root / f"UCR_{dataset_id}_test.npy", np.linspace(0, 1, 140, dtype=np.float32))
    if labels is None:
        labels = np.r_[np.zeros(100), np.ones(20), np.zeros(20)].astype(np.float32)
    np.save(root / f"UCR_{dataset_id}_test_label.npy", labels)


def test_audit_dataset_records_intervals_and_hashes(tmp_path):
    _write_triplet(tmp_path)
    row = audit_dataset(tmp_path, 1)
    assert row["status"] == "ok"
    assert row["anomaly_points"] == 20
    assert row["anomaly_intervals"] == 1
    assert len(row["train_sha256"]) == 64


def test_audit_dataset_rejects_missing_files(tmp_path):
    row = audit_dataset(tmp_path, 1)
    assert row["status"] == "error"
    assert "missing files" in row["errors"][0]


def test_write_manifest_creates_json_and_csv(tmp_path):
    _write_triplet(tmp_path)
    row = audit_dataset(tmp_path, 1)
    report = {"datasets": [row]}
    json_path, csv_path = write_manifest(report, tmp_path / "out")
    assert json_path.is_file()
    assert csv_path.is_file()
