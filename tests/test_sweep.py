from pathlib import Path

import pytest

from src.train.sweep import ABLATION_RUNS, SWEEP_RUNS, collect_row, pick_best

ROOT = Path(__file__).resolve().parents[1]


def _row(name, f1, loss=1.0):
    return {"run_name": name, "val_bertscore_f1": f1, "best_eval_loss": loss}


def test_pick_best_highest_f1():
    rows = [_row("a", 0.30), _row("b", 0.42), _row("c", None), _row("d", 0.41)]
    assert pick_best(rows) == "b"


def test_pick_best_tie_breaks_on_eval_loss():
    assert pick_best([_row("a", 0.4, 1.2), _row("b", 0.4, 1.1)]) == "b"


def test_pick_best_requires_scores():
    with pytest.raises(ValueError):
        pick_best([_row("a", None)])


def test_collect_row_reads_both_summaries():
    ts = {"train_size": 1100, "best_eval_loss": 1.23, "final_train_loss": 1.1, "runtime_seconds": 60,
          "lora": {"r": 8, "alpha": 16, "dropout": 0.05},
          "training": {"learning_rate": 2e-4, "num_train_epochs": 3}}
    ss = {"n_empty": 0, "overall": {"bertscore_p": 0.5, "bertscore_r": 0.4, "bertscore_f1": 0.45, "chrf": 30.0}}
    row = collect_row("lora_r8", "configs/lora/sweep_r8_lr2e-4.yaml", ts, ss)
    assert row["lora_r"] == 8 and row["learning_rate"] == 2e-4
    assert row["val_bertscore_f1"] == 0.45 and row["train_size"] == 1100


def test_collect_row_missing_results():
    row = collect_row("lora_r8", "x.yaml", None, None)
    assert row["val_bertscore_f1"] is None and row["train_size"] is None


def test_sweep_and_ablation_definitions():
    assert len(SWEEP_RUNS) == 4
    for cfg in SWEEP_RUNS.values():
        assert (ROOT / cfg).is_file()
    assert ABLATION_RUNS == {"lora_frac025": 0.25, "lora_frac050": 0.5}
