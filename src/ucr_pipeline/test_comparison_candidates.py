from .build_comparison_candidates import build_candidates


def test_pointwise_and_windowed_baselines_are_separate_candidates():
    rows = [{"dataset": "MSL", "model": "mean", "seed": 42, "window_size": window,
             "clean_auroc": 0.5, "clean_ap": 0.1} for window in (None, 64)]
    candidates = build_candidates(rows)
    assert len(candidates) == 2
    assert all(row["status"] == "single_candidate" for row in candidates)


def test_duplicate_results_are_flagged_and_not_averaged():
    rows = [
        {"dataset": "SMAP", "model": "baseline", "seed": 42, "clean_auroc": 0.8, "clean_ap": 0.4, "result_file": "a.json"},
        {"dataset": "SMAP", "model": "baseline", "seed": 42, "clean_auroc": 0.9, "clean_ap": 0.5, "result_file": "b.json"},
        {"dataset": "MSL", "model": "baseline", "seed": 42, "clean_auroc": 0.7, "clean_ap": 0.2, "result_file": "c.json"},
    ]
    candidates = build_candidates(rows)
    duplicate = [row for row in candidates if row["dataset"] == "SMAP"]
    assert len(duplicate) == 2
    assert all(row["status"] == "duplicate_group" for row in duplicate)
    assert duplicate[0]["group_auroc_min"] == 0.8
    assert duplicate[0]["group_auroc_max"] == 0.9
    assert [row for row in candidates if row["dataset"] == "MSL"][0]["status"] == "single_candidate"
