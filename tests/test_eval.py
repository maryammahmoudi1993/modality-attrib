import math

import pytest

from evaluation.metrics import null_threshold, rate, wilson_interval
from evaluation.run import evaluate, run_one

TINY = {
    "seed": 7,
    "sim": dict(
        n_per_cohort=300, d1=6, d2=6, beta1=1.0, beta2=0.5, rho=0.8,
        rho_c=0.0, shift=2.0, noise=1.0, proxy_corr=0.5,
    ),
    "confounders": ["direct"],
    "alphas": [0.0, 1.5],
    "n_seeds": 4,
    "n_calibration_seeds": 4,
    "baselines": ["mean", "permutation"],
    "n_perm_shapley": 3,
    "n_perm_decat": 30,
    "decat_alpha": 0.05,
    "decat_margin": 2.0,
    "threshold_level": 0.95,
}


def test_wilson_matches_known_values():
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)


def test_wilson_stays_inside_unit_interval_at_the_extremes():
    assert wilson_interval(0, 20)[0] == 0.0
    assert wilson_interval(20, 20)[1] == 1.0
    assert 0.0 < wilson_interval(0, 20)[1] < 0.2


@pytest.mark.parametrize("k,n", [(-1, 5), (6, 5)])
def test_wilson_rejects_bad_counts(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


def test_wilson_rejects_empty_sample():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_rate_reports_counts():
    r = rate([True, False, True, True])
    assert (r["k"], r["n"]) == (3, 4)
    assert r["rate"] == 0.75
    assert r["lo"] < 0.75 < r["hi"]


def test_null_threshold_is_the_requested_quantile():
    assert null_threshold(list(range(101)), 0.95) == pytest.approx(95.0)
    with pytest.raises(ValueError):
        null_threshold([1.0])


def test_run_one_is_reproducible_and_keyed_by_seed():
    a = run_one(TINY, "direct", 1.0, 11)
    b = run_one(TINY, "direct", 1.0, 11)
    c = run_one(TINY, "direct", 1.0, 12)
    assert a == b
    assert a != c


def test_run_one_reports_every_method_statistic():
    row = run_one(TINY, "direct", 1.0, 3)
    assert set(row["stats"]) == {
        "shapley_mean", "ablation_mean", "shapley_permutation", "ablation_permutation",
    }
    assert all(math.isfinite(v) for v in row["stats"].values())


def test_evaluate_structure_and_that_alpha_zero_has_no_false_shared_claim_entry():
    out = evaluate(TINY)
    methods = {e["method"] for e in out["summary"]}
    assert "decat_lite" in methods and "decat_lite_modality1_control" in methods
    for e in out["summary"]:
        if e["alpha"] == 0.0:
            assert "false_shared_claim" not in e
        elif e["method"] != "decat_lite_modality1_control":
            assert "false_shared_claim" in e
        assert 0.0 <= e["detection"]["lo"] <= e["detection"]["rate"] <= e["detection"]["hi"] <= 1.0
    assert len(out["rows"]) == len(TINY["alphas"]) * TINY["n_seeds"]


def test_calibration_and_evaluation_seeds_do_not_overlap():
    out = evaluate(TINY)
    eval_seeds = {r["seed"] for r in out["rows"]}
    cal_seeds = {TINY["seed"] + 1000 + i for i in range(TINY["n_calibration_seeds"])}
    assert not (eval_seeds & cal_seeds)


def test_results_do_not_depend_on_the_number_of_workers():
    serial = evaluate(TINY, n_jobs=1)
    parallel = evaluate(TINY, n_jobs=2)
    assert serial == parallel


def test_plots_write_a_figure_and_a_table(tmp_path):
    import json

    from evaluation.plots import make_figure, make_table
    from common.repro import config_hash

    result = {"config_hash": config_hash(TINY), "config": TINY, "metrics": evaluate(TINY)}
    png = tmp_path / "fig.png"
    make_figure(result, png, baseline="mean")
    assert png.stat().st_size > 1000
    table = make_table(result, baseline="mean")
    assert "### direct" in table and "decat_lite" in table
    json.dumps(result["metrics"], allow_nan=False)  # saved results must be valid JSON


def test_evaluate_with_both_decat_variants_and_other_models():
    cfg = dict(
        TINY,
        decat_variants=["lite", "aligned"],
        model="cca",
        alphas=[0.0, 1.5],
        n_seeds=3,
        n_calibration_seeds=3,
        baselines=["mean"],
    )
    out = evaluate(cfg)
    methods = {e["method"] for e in out["summary"]}
    assert {"decat_lite", "decat_aligned", "decat_aligned_modality1_control"} <= methods
    assert "decat_aligned" not in out["thresholds"]
    row = out["rows"][0]
    assert row["decat_aligned_label_2"] in (
        "S1_shared", "S2_spurious", "S3_no_signal", "S4_modality_specific", "indeterminate"
    )


def test_evaluate_without_any_decat_variant():
    cfg = dict(TINY, decat_variants=[], alphas=[0.0, 1.0], n_seeds=3,
               n_calibration_seeds=3, baselines=["mean"])
    out = evaluate(cfg)
    assert all(not e["method"].startswith("decat") for e in out["summary"])


def test_cache_lets_an_interrupted_evaluation_resume(tmp_path, monkeypatch):
    import evaluation.run as run_module

    cfg = dict(TINY, alphas=[0.0, 1.0], n_seeds=3, n_calibration_seeds=3)
    plain = evaluate(cfg)

    calls = []
    real = run_module.run_one

    def counting(*args):
        calls.append(args[1:])
        return real(*args)

    monkeypatch.setattr(run_module, "run_one", counting)
    first = evaluate(cfg, cache_dir=tmp_path)
    n_first = len(calls)
    assert first == plain and n_first > 0

    calls.clear()
    second = evaluate(cfg, cache_dir=tmp_path)
    assert calls == []  # nothing recomputed
    assert second == plain

    # a partly written cache resumes: drop the last cached line and rerun
    cache_file = next(tmp_path.glob("cache_*.jsonl"))
    lines = cache_file.read_text().splitlines()
    cache_file.write_text("\n".join(lines[:-1]) + "\n")
    third = evaluate(cfg, cache_dir=tmp_path)
    assert len(calls) == 1
    assert third == plain
