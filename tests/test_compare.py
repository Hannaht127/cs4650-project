import pytest

from src.eval.compare import compare, paired_bootstrap, win_tie_loss


def test_bootstrap_is_reproducible():
    d = [0.1, -0.05, 0.2, 0.0, 0.15, 0.05]
    assert paired_bootstrap(d, 1000, 42) == paired_bootstrap(d, 1000, 42)


def test_bootstrap_clear_improvement():
    d = [0.1 + 0.01 * (i % 5) for i in range(100)]
    r = paired_bootstrap(d, 1000, 42)
    assert r["mean_diff"] == pytest.approx(sum(d) / len(d))
    assert r["ci95"][0] > 0
    assert r["p_value"] < 0.01


def test_bootstrap_no_difference():
    d = [0.1, -0.1] * 50
    r = paired_bootstrap(d, 1000, 42)
    assert r["ci95"][0] < 0 < r["ci95"][1]
    assert r["p_value"] > 0.5


def test_win_tie_loss():
    assert win_tie_loss([0.2, 0.0, -0.1, 0.3]) == {"b_wins": 2, "ties": 1, "a_wins": 1}


def _rows(vals):
    return [
        {"id": f"tr-{i}", "type": "idiom" if i % 2 else "proverb", "bertscore_f1": v, "chrf": v * 100}
        for i, v in enumerate(vals)
    ]


def test_compare_pairs_by_id_and_splits_by_type():
    a = _rows([0.1, 0.2, 0.3, 0.4])
    b = list(reversed(_rows([0.2, 0.2, 0.5, 0.4])))  # order must not matter
    res = compare(a, b, "baseline", "lora_best", "test", n_boot=200)
    o = res["overall"]["bertscore_f1"]
    assert o["mean_diff"] == pytest.approx(0.075)
    assert (o["b_wins"], o["ties"], o["a_wins"]) == (2, 2, 0)
    assert set(res["by_type"]) == {"idiom", "proverb"}
