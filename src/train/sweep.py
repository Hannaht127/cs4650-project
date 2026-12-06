"""LoRA hyperparameter sweep and data-size ablation (owned by Person 3).

Sweep (run the final one only after Person 4 has merged the spot-check edits
into train.jsonl):
    python -m src.train.sweep                       # train, generate and score all four runs
    python -m src.train.sweep --runs lora_r8 lora_r32
    python -m src.train.sweep --skip_existing       # resume: skip finished steps
    python -m src.train.sweep --summarize_only      # rebuild the CSV from existing results
    python -m src.train.sweep --dry_run             # print the commands only

For each run: src.train.train_lora, then Person 2's src.inference.generate and
src.eval.score on the validation set. Writes
    outputs/results/sweep_summary.csv
    outputs/results/best_run.txt        name of the run with the highest val BERTScore F1
and copies the best adapter to outputs/adapters/lora_best/.

Ablation (after the sweep): retrain the best config on 25% and 50% of train.
    python -m src.train.sweep --ablation            # runs lora_frac025, lora_frac050
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys

from src.config import ADAPTERS_DIR, PREDICTIONS_DIR, RESULTS_DIR, ROOT, VAL_PATH

SWEEP_RUNS = {
    "lora_r8": "configs/lora/sweep_r8_lr2e-4.yaml",
    "lora_r16": "configs/lora/sweep_r16_lr2e-4.yaml",
    "lora_r32": "configs/lora/sweep_r32_lr2e-4.yaml",
    "lora_r16_lr1e-4": "configs/lora/sweep_r16_lr1e-4.yaml",
}
ABLATION_RUNS = {"lora_frac025": 0.25, "lora_frac050": 0.5}
BEST_NAME = "lora_best"
SPLIT = "val"

SWEEP_CSV = RESULTS_DIR / "sweep_summary.csv"
BEST_RUN_TXT = RESULTS_DIR / "best_run.txt"
SCORES_DIR = RESULTS_DIR / "scores"  # Person 2's score.py output folder

CSV_FIELDS = [
    "run_name", "config", "lora_r", "lora_alpha", "lora_dropout", "learning_rate", "epochs",
    "train_size", "best_eval_loss", "final_train_loss",
    "val_bertscore_p", "val_bertscore_r", "val_bertscore_f1", "val_chrf", "val_n_empty",
    "runtime_seconds",
]


# --- Pure helpers (unit-tested) --------------------------------------------------

def collect_row(run_name: str, config_path: str, train_summary, score_summary) -> dict:
    """One CSV row from a run's train_summary.json and its val score summary (either may be None)."""
    ts, ss = train_summary or {}, score_summary or {}
    lora, training = ts.get("lora", {}), ts.get("training", {})
    overall = ss.get("overall", {})
    return {
        "run_name": run_name,
        "config": config_path,
        "lora_r": lora.get("r"),
        "lora_alpha": lora.get("alpha"),
        "lora_dropout": lora.get("dropout"),
        "learning_rate": training.get("learning_rate"),
        "epochs": training.get("num_train_epochs"),
        "train_size": ts.get("train_size"),
        "best_eval_loss": ts.get("best_eval_loss"),
        "final_train_loss": ts.get("final_train_loss"),
        "val_bertscore_p": overall.get("bertscore_p"),
        "val_bertscore_r": overall.get("bertscore_r"),
        "val_bertscore_f1": overall.get("bertscore_f1"),
        "val_chrf": overall.get("chrf"),
        "val_n_empty": ss.get("n_empty"),
        "runtime_seconds": ts.get("runtime_seconds"),
    }


def pick_best(rows) -> str:
    """Run name with the highest validation BERTScore F1 (ties: lower eval loss, then name)."""
    scored = [r for r in rows if r.get("val_bertscore_f1") is not None]
    if not scored:
        raise ValueError("no run has a validation BERTScore F1 yet")

    def key(r):
        loss = r.get("best_eval_loss")
        return (-r["val_bertscore_f1"], loss if loss is not None else float("inf"), r["run_name"])

    return min(scored, key=key)["run_name"]


# --- Steps -------------------------------------------------------------------------

def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run(cmd, dry_run=False):
    print("$ " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def py(module, *args):
    return [sys.executable, "-m", module, *map(str, args)]


def train_cmd(run_name, config, fraction=None):
    cmd = py("src.train.train_lora", "--config", config, "--run_name", run_name)
    if fraction is not None:
        cmd += ["--train_fraction", str(fraction)]
    return cmd


def adapter_done(run_name):
    return (ADAPTERS_DIR / run_name / "train_summary.json").is_file()


def evaluate_val(run_name, args):
    """Generate on val with the run's adapter, then score (Person 2's scripts)."""
    pred = PREDICTIONS_DIR / f"{run_name}_{SPLIT}.jsonl"
    summary = SCORES_DIR / f"{run_name}_{SPLIT}_summary.json"
    if not (args.skip_existing and pred.is_file()):
        run(py("src.inference.generate", "--data", VAL_PATH.relative_to(ROOT).as_posix(),
               "--system", run_name, "--split", SPLIT,
               "--adapter", (ADAPTERS_DIR / run_name).relative_to(ROOT).as_posix(),
               "--batch_size", args.gen_batch_size), args.dry_run)
    if not (args.skip_existing and summary.is_file()):
        run(py("src.eval.score", "--system", run_name, "--split", SPLIT), args.dry_run)


def write_summary(run_names):
    rows = [
        collect_row(name, SWEEP_RUNS[name],
                    _read_json(ADAPTERS_DIR / name / "train_summary.json"),
                    _read_json(SCORES_DIR / f"{name}_{SPLIT}_summary.json"))
        for name in run_names
    ]
    SWEEP_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SWEEP_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {SWEEP_CSV}")
    for r in rows:
        f1 = r["val_bertscore_f1"]
        print(f"  {r['run_name']:<18} val F1 {f1 if f1 is None else f'{f1:.4f}'}  "
              f"eval_loss {r['best_eval_loss']}")
    return rows


def record_best(rows):
    best = pick_best(rows)
    BEST_RUN_TXT.write_text(best + "\n", encoding="utf-8")
    print(f"Best run: {best} -> {BEST_RUN_TXT}")

    src, dst = ADAPTERS_DIR / best, ADAPTERS_DIR / BEST_NAME
    if src.is_dir():
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("checkpoints"))
        (dst / "SOURCE_RUN.txt").write_text(best + "\n", encoding="utf-8")
        print(f"Copied {src} -> {dst}")
    return best


def sweep(args):
    names = args.runs or list(SWEEP_RUNS)
    unknown = [n for n in names if n not in SWEEP_RUNS]
    if unknown:
        raise SystemExit(f"unknown runs {unknown}; choose from {list(SWEEP_RUNS)}")
    if not args.summarize_only:
        for name in names:
            if not (args.skip_existing and adapter_done(name)):
                run(train_cmd(name, SWEEP_RUNS[name]), args.dry_run)
            evaluate_val(name, args)
    if args.dry_run:
        return
    # The CSV and the best run always cover every sweep run that has results.
    rows = write_summary([n for n in SWEEP_RUNS if adapter_done(n) or n in names])
    record_best(rows)


def ablation(args):
    if not BEST_RUN_TXT.is_file():
        raise SystemExit(f"{BEST_RUN_TXT} not found: run the sweep first")
    best = BEST_RUN_TXT.read_text(encoding="utf-8").strip()
    config = SWEEP_RUNS.get(best)
    if config is None:
        raise SystemExit(f"best run {best!r} is not a sweep run")
    print(f"Ablation of {best} ({config})")
    for name, fraction in ABLATION_RUNS.items():
        if args.skip_existing and adapter_done(name):
            print(f"skip {name}: already trained")
            continue
        run(train_cmd(name, config, fraction), args.dry_run)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=None, help=f"subset of {list(SWEEP_RUNS)}")
    p.add_argument("--ablation", action="store_true", help="train lora_frac025 and lora_frac050")
    p.add_argument("--skip_existing", action="store_true",
                   help="skip training/generation/scoring whose outputs already exist")
    p.add_argument("--summarize_only", action="store_true",
                   help="only rebuild sweep_summary.csv and best_run.txt")
    p.add_argument("--gen_batch_size", type=int, default=32, help="generate.py batch size")
    p.add_argument("--dry_run", action="store_true", help="print the commands without running them")
    args = p.parse_args(argv)

    if args.ablation:
        ablation(args)
    else:
        sweep(args)


if __name__ == "__main__":
    main()
