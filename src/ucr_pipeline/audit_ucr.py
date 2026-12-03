#!/usr/bin/env python3
"""Audit local UCR arrays and write a reproducible data manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np


EXPECTED_IDS = tuple(range(1, 251))
KINDS = ("train", "test", "test_label")


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _interval_count(labels: np.ndarray) -> int:
    binary = np.asarray(labels, dtype=np.int8).reshape(-1)
    return int(np.count_nonzero((binary == 1) & (np.r_[0, binary[:-1]] == 0)))


def audit_dataset(data_root: Path, dataset_id: int, min_length: int = 100) -> dict:
    paths = {
        kind: data_root / f"UCR_{dataset_id}_{kind}.npy"
        for kind in KINDS
    }
    errors = []
    warnings = []
    missing = [kind for kind, path in paths.items() if not path.is_file()]
    if missing:
        errors.append(f"missing files: {', '.join(missing)}")
        return {
            "dataset_id": dataset_id,
            "status": "error",
            "errors": errors,
            "warnings": warnings,
        }

    try:
        train = np.load(paths["train"], allow_pickle=False)
        test = np.load(paths["test"], allow_pickle=False)
        labels = np.load(paths["test_label"], allow_pickle=False)
    except Exception as exc:
        errors.append(f"load failed: {exc}")
        return {
            "dataset_id": dataset_id,
            "status": "error",
            "errors": errors,
            "warnings": warnings,
        }

    arrays = {"train": train, "test": test, "test_label": labels}
    for name, array in arrays.items():
        valid_shape = array.ndim == 1 or (array.ndim == 2 and array.shape[1] == 1)
        if not valid_shape:
            errors.append(
                f"{name} must be shaped (T,) or (T,1), got {list(array.shape)}"
            )
        if not np.issubdtype(array.dtype, np.number):
            errors.append(f"{name} must be numeric, got {array.dtype}")
        if not np.isfinite(array).all():
            errors.append(f"{name} contains NaN or Inf")

    if len(test) != len(labels):
        errors.append(f"test/label length mismatch: {len(test)} != {len(labels)}")
    if len(train) < min_length:
        errors.append(f"train shorter than {min_length}: {len(train)}")
    if len(test) < min_length:
        errors.append(f"test shorter than {min_length}: {len(test)}")

    unique_labels = np.unique(labels)
    if not set(unique_labels.tolist()).issubset({0, 1, 0.0, 1.0}):
        errors.append(f"labels are not binary: {unique_labels.tolist()}")
    anomaly_count = int(np.count_nonzero(labels))
    if anomaly_count == 0:
        errors.append("test labels contain no anomalies")
    if anomaly_count > len(labels) / 2:
        warnings.append("anomaly ratio exceeds 50%")
    if float(np.std(train)) < 1e-8:
        warnings.append("training sequence is effectively constant")

    hashes = {f"{kind}_sha256": _sha256(path) for kind, path in paths.items()}
    return {
        "dataset_id": dataset_id,
        "status": "error" if errors else ("warning" if warnings else "ok"),
        "train_length": int(len(train)),
        "test_length": int(len(test)),
        "n_features": 1,
        "train_dtype": str(train.dtype),
        "test_dtype": str(test.dtype),
        "label_dtype": str(labels.dtype),
        "train_mean": float(np.mean(train)),
        "train_std": float(np.std(train)),
        "test_mean": float(np.mean(test)),
        "test_std": float(np.std(test)),
        "anomaly_points": anomaly_count,
        "anomaly_ratio": float(anomaly_count / len(labels)) if len(labels) else 0.0,
        "anomaly_intervals": _interval_count(labels),
        **hashes,
        "errors": errors,
        "warnings": warnings,
    }


def audit_all(data_root: Path, dataset_ids=EXPECTED_IDS) -> dict:
    rows = [audit_dataset(data_root, dataset_id) for dataset_id in dataset_ids]
    counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("ok", "warning", "error")
    }
    return {
        "schema_version": 1,
        "generated_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_root": str(data_root.resolve()),
        "expected_dataset_count": len(tuple(dataset_ids)),
        "declared_source": "UCR Time Series Anomaly Archive",
        "declared_source_url": "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/",
        "provenance_status": "local arrays present; original download and conversion provenance not yet verified",
        "summary": counts,
        "datasets": rows,
    }


def write_manifest(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ucr_data_manifest.json"
    csv_path = output_dir / "ucr_data_manifest.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = report["datasets"]
    fieldnames = [
        "dataset_id", "status", "train_length", "test_length", "n_features",
        "train_dtype", "test_dtype", "label_dtype", "train_mean", "train_std",
        "test_mean", "test_std", "anomaly_points", "anomaly_ratio",
        "anomaly_intervals", "train_sha256", "test_sha256", "test_label_sha256",
        "errors", "warnings",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            serialized["errors"] = " | ".join(row.get("errors", []))
            serialized["warnings"] = " | ".join(row.get("warnings", []))
            writer.writerow(serialized)
    return json_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output-dir", default="results/data_audit")
    parser.add_argument("--dataset-ids", type=int, nargs="+", default=None)
    args = parser.parse_args()

    ids = tuple(args.dataset_ids) if args.dataset_ids else EXPECTED_IDS
    report = audit_all(Path(args.data_root), ids)
    json_path, csv_path = write_manifest(report, Path(args.output_dir))
    summary = report["summary"]
    print(
        f"UCR audit: {summary['ok']} ok, {summary['warning']} warning, "
        f"{summary['error']} error"
    )
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    return 1 if summary["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
