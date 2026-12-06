from collections import Counter
from pathlib import Path

import pytest

from src.train.train_lora import (
    IGNORE_INDEX,
    build_example,
    deep_merge,
    final_losses,
    grad_accum_steps,
    load_config,
    pad_batch,
    stratified_subsample,
    warmup_steps,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "lora"


def _records(n_idiom, n_proverb):
    return ([{"id": f"i{i}", "type": "idiom"} for i in range(n_idiom)]
            + [{"id": f"p{i}", "type": "proverb"} for i in range(n_proverb)])


def test_build_example_masks_prompt_only():
    ex = build_example([1, 2, 3], [7, 8, 9], max_length=256)
    assert ex["input_ids"] == [1, 2, 3, 7, 8, 9]
    assert ex["labels"] == [IGNORE_INDEX] * 3 + [7, 8, 9]
    assert ex["attention_mask"] == [1] * 6


def test_build_example_truncates_target_not_prompt():
    ex = build_example([1, 2, 3], [7, 8, 9], max_length=5)
    assert ex["input_ids"] == [1, 2, 3, 7, 8]
    assert ex["labels"] == [IGNORE_INDEX] * 3 + [7, 8]


def test_build_example_drops_when_prompt_fills_max_length():
    assert build_example([1, 2, 3], [7], max_length=3) is None
    assert build_example([1], [], max_length=10) is None


def test_pad_batch_pads_right_with_ignore_labels():
    feats = [build_example([1, 2], [5], 10), build_example([1], [5, 6, 7], 10)]
    b = pad_batch(feats, pad_token_id=0)
    assert b["input_ids"] == [[1, 2, 5, 0], [1, 5, 6, 7]]
    assert b["labels"] == [[IGNORE_INDEX, IGNORE_INDEX, 5, IGNORE_INDEX], [IGNORE_INDEX, 5, 6, 7]]
    assert b["attention_mask"] == [[1, 1, 1, 0], [1, 1, 1, 1]]


def test_stratified_subsample_keeps_type_ratio_and_is_seeded():
    recs = _records(80, 20)
    half = stratified_subsample(recs, 0.5, seed=42)
    assert Counter(r["type"] for r in half) == {"idiom": 40, "proverb": 10}
    assert half == stratified_subsample(recs, 0.5, seed=42)
    assert half != stratified_subsample(recs, 0.5, seed=7)
    # original order is preserved
    order = [recs.index(r) for r in half]
    assert order == sorted(order)


def test_stratified_subsample_quarter_and_full():
    recs = _records(902, 198)
    q = Counter(r["type"] for r in stratified_subsample(recs, 0.25))
    assert q == {"idiom": 226, "proverb": 50}  # round() of 225.5 and 49.5
    assert stratified_subsample(recs, 1.0) == recs


def test_stratified_subsample_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_subsample(_records(2, 2), 0)
    with pytest.raises(ValueError):
        stratified_subsample(_records(2, 2), 1.5)


def test_deep_merge_does_not_mutate():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = deep_merge(base, {"a": {"y": 5}})
    assert out == {"a": {"x": 1, "y": 5}, "b": 3}
    assert base == {"a": {"x": 1, "y": 2}, "b": 3}


def test_default_config_matches_task_breakdown():
    cfg = load_config(CONFIG_DIR / "default.yaml")
    assert (cfg["lora"]["r"], cfg["lora"]["alpha"], cfg["lora"]["dropout"]) == (16, 32, 0.05)
    assert cfg["lora"]["target_modules"] == [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    t = cfg["training"]
    assert (t["learning_rate"], t["lr_scheduler_type"], t["warmup_ratio"]) == (2e-4, "cosine", 0.03)
    assert (t["num_train_epochs"], t["batch_size"], t["max_length"]) == (3, 16, 256)
    assert grad_accum_steps(cfg) == 1


@pytest.mark.parametrize("name,r,lr", [
    ("sweep_r8_lr2e-4", 8, 2e-4), ("sweep_r16_lr2e-4", 16, 2e-4),
    ("sweep_r32_lr2e-4", 32, 2e-4), ("sweep_r16_lr1e-4", 16, 1e-4),
])
def test_sweep_configs(name, r, lr):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    assert cfg["lora"]["r"] == r and cfg["training"]["learning_rate"] == lr


def test_load_config_rejects_bad_batch_and_unknown_keys(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("training:\n  batch_size: 16\n  micro_batch_size: 5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)
    unk = tmp_path / "unk.yaml"
    unk.write_text("optimizer: adam\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(unk)


def test_grad_accum_steps():
    cfg = deep_merge(load_config(CONFIG_DIR / "default.yaml"), {"training": {"micro_batch_size": 4}})
    assert grad_accum_steps(cfg) == 4


def test_final_losses():
    log = [
        {"loss": 2.0, "step": 5}, {"eval_loss": 1.5, "epoch": 1},
        {"loss": 1.2, "step": 10}, {"eval_loss": 1.4, "epoch": 2},
        {"eval_loss": 1.6, "epoch": 3}, {"train_loss": 1.5, "epoch": 3},
    ]
    assert final_losses(log) == {"final_train_loss": 1.2, "mean_train_loss": 1.5,
                                 "final_eval_loss": 1.6, "best_eval_loss": 1.4}
    assert final_losses([])["best_eval_loss"] is None


def test_warmup_steps_is_three_percent_of_total():
    cfg = load_config(CONFIG_DIR / "default.yaml")
    # 1100 examples / 16 = 69 steps per epoch, x3 epochs = 207 steps, 3% -> 7
    assert warmup_steps(1100, cfg) == 7
    small = deep_merge(cfg, {"training": {"micro_batch_size": 4}})  # grad accum 4
    assert warmup_steps(1100, small) == 7
