import json

import pytest

from .build_formal_comparison import compare


def _inputs(tmp_path):
    main, baseline, ablation = [tmp_path / name for name in ("main", "baseline", "ablation")]
    for root in (main, baseline, ablation):
        root.mkdir()
    result = {"seed": 42, "data": {"train_slice": [0, 3000], "test_slice": [3000, 6000]},
              "clean_metrics": {"auroc": 0.8, "auprc": 0.6}}
    for root, name in ((main, "SMAP_baseline_seed42.json"), (baseline, "SMAP_results.json")):
        (root / name).write_text(json.dumps(result), encoding="utf-8")
    return main, baseline, ablation, result


def test_incomplete_ablation_does_not_reuse_old_results(tmp_path):
    main, baseline, ablation, _ = _inputs(tmp_path)
    rows, _ = compare(main, baseline, ["SMAP"], ablation)
    assert [row["method"] for row in rows] == ["dualpath", "mean_reconstruction"]


def test_invalidated_ablation_is_rejected(tmp_path):
    main, baseline, ablation, _ = _inputs(tmp_path)
    (ablation / "INVALIDATED.md").write_text("Invalid loss", encoding="utf-8")
    with pytest.raises(ValueError, match="invalidated"):
        compare(main, baseline, ["SMAP"], ablation)


def test_unverified_ablation_is_rejected(tmp_path):
    main, baseline, ablation, result = _inputs(tmp_path)
    (ablation / "SMAP_no_prototype_seed42.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="unverified"):
        compare(main, baseline, ["SMAP"], ablation)
