"""LoRA fine-tuning of MODEL_ID on the idiom data (owned by Person 3).

Example:
    python -m src.train.train_lora --config configs/lora/default.yaml --run_name lora_r16
    python -m src.train.train_lora --config configs/lora/smoke.yaml --run_name smoke
    python -m src.train.train_lora --config configs/lora/default.yaml \
        --run_name lora_frac025 --train_fraction 0.25

Each example is the prompt (from prompts.format_prompt) followed by
english_translation + "<|im_end|>". Labels are -100 on the prompt and on padding,
so the loss is computed only on the answer.

Writes
    outputs/adapters/{run_name}/                    adapter + tokenizer, config.yaml,
                                                    train_summary.json
    outputs/results/train_logs/{run_name}.json      trainer.state.log_history
"""

import argparse
import copy
import inspect
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path

import yaml

from src.config import ADAPTERS_DIR, MODEL_ID, RESULTS_DIR, ROOT, SEED, TRAIN_PATH, VAL_PATH
from src.io_utils import read_jsonl
from src.prompts import format_prompt

IGNORE_INDEX = -100
END_OF_TURN = "<|im_end|>"
TRAIN_LOGS_DIR = RESULTS_DIR / "train_logs"

DEFAULT_CONFIG = {
    "lora": {
        "r": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    "training": {
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "num_train_epochs": 3,
        "batch_size": 16,        # effective batch size
        "micro_batch_size": 16,  # per-device batch; gradient accumulation covers the rest
        "eval_batch_size": 16,
        "max_length": 256,
        "weight_decay": 0.0,
        "logging_steps": 5,
        "gradient_checkpointing": False,
    },
    "data": {
        "train_file": None,  # None = data/processed/train.jsonl
        "val_file": None,    # None = data/processed/val.jsonl
        "train_fraction": 1.0,
    },
}


# --- Pure helpers (unit-tested) ------------------------------------------------

def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path) -> dict:
    """Read a YAML config and fill in defaults for anything it leaves out."""
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    unknown = set(user) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")
    cfg = deep_merge(DEFAULT_CONFIG, user)
    t = cfg["training"]
    if t["batch_size"] % t["micro_batch_size"]:
        raise ValueError("training.batch_size must be a multiple of training.micro_batch_size")
    return cfg


def grad_accum_steps(cfg: dict) -> int:
    t = cfg["training"]
    return t["batch_size"] // t["micro_batch_size"]


def stratified_subsample(records, fraction: float, seed: int = SEED):
    """Keep `fraction` of the records within each type (rounded), seeded.

    The original order of the kept records is preserved.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1:
        return list(records)
    rng = random.Random(seed)
    keep = set()
    by_type = {}
    for i, r in enumerate(records):
        by_type.setdefault(r["type"], []).append(i)
    for t in sorted(by_type):
        idx = by_type[t]
        n = max(1, round(len(idx) * fraction))
        keep.update(rng.sample(idx, n))
    return [r for i, r in enumerate(records) if i in keep]


def build_example(prompt_ids, target_ids, max_length: int):
    """Concatenate prompt and target ids; mask the prompt in the labels.

    If too long, the target is cut from the end (the prompt is kept whole).
    Returns None if the prompt alone leaves no room for any target token.
    """
    room = max_length - len(prompt_ids)
    if room <= 0 or not target_ids:
        return None
    target_ids = list(target_ids)[:room]
    input_ids = list(prompt_ids) + target_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + target_ids
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def pad_batch(features, pad_token_id: int):
    """Right-pad a list of examples to the longest one (plain Python lists)."""
    width = max(len(f["input_ids"]) for f in features)
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for f in features:
        n = width - len(f["input_ids"])
        batch["input_ids"].append(list(f["input_ids"]) + [pad_token_id] * n)
        batch["labels"].append(list(f["labels"]) + [IGNORE_INDEX] * n)
        batch["attention_mask"].append(list(f["attention_mask"]) + [0] * n)
    return batch


class RightPadCollator:
    """Pads on the right: pad_token_id for inputs, -100 for labels, 0 for the mask."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch

        return {k: torch.tensor(v, dtype=torch.long) for k, v in pad_batch(features, self.pad_token_id).items()}


def warmup_steps(n_examples: int, cfg: dict) -> int:
    """warmup_ratio of the total optimizer steps, as an int (as Trainer counts steps)."""
    t = cfg["training"]
    batches = math.ceil(n_examples / t["micro_batch_size"])
    per_epoch = max(batches // grad_accum_steps(cfg), 1)
    total = math.ceil(per_epoch * t["num_train_epochs"])
    return math.ceil(total * t["warmup_ratio"])


def final_losses(log_history):
    """Last training loss, last eval loss and best eval loss from log_history."""
    train = [e["loss"] for e in log_history if "loss" in e]
    evals = [e["eval_loss"] for e in log_history if "eval_loss" in e]
    summary = [e for e in log_history if "train_loss" in e]
    return {
        "final_train_loss": train[-1] if train else None,
        "mean_train_loss": summary[-1]["train_loss"] if summary else None,
        "final_eval_loss": evals[-1] if evals else None,
        "best_eval_loss": min(evals) if evals else None,
    }


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def rel_path(p) -> str:
    """Path relative to the repo root when possible, with forward slashes."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# --- Tokenization ----------------------------------------------------------------

def tokenize_records(records, tokenizer, max_length: int):
    """Turn data records into training examples. Returns (examples, n_dropped, n_truncated)."""
    examples, dropped, truncated = [], 0, 0
    for r in records:
        prompt = format_prompt(tokenizer, r["turkish"], r["type"])
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(r["english_translation"].strip() + END_OF_TURN,
                               add_special_tokens=False)["input_ids"]
        ex = build_example(prompt_ids, target_ids, max_length)
        if ex is None:
            dropped += 1
            continue
        if len(prompt_ids) + len(target_ids) > max_length:
            truncated += 1
        examples.append(ex)
    return examples, dropped, truncated


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# --- Training ----------------------------------------------------------------------

def pick_precision(torch):
    """(load dtype, TrainingArguments precision kwargs).

    bf16 GPUs: load in bf16 and train with bf16. Other GPUs: load in fp32 and
    train with fp16=True. CPU (debugging only): fp32.
    """
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, {"bf16": True}
        return torch.float32, {"fp16": True}
    return torch.float32, {}


def _accepts(cls, name):
    return name in inspect.signature(cls.__init__).parameters


def train(cfg: dict, run_name: str, train_file, val_file, train_fraction: float = 1.0,
          keep_checkpoints: bool = False):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(SEED)
    t_cfg, l_cfg = cfg["training"], cfg["lora"]
    out_dir = ADAPTERS_DIR / run_name
    ckpt_dir = out_dir / "checkpoints"

    # Data
    train_records = read_jsonl(train_file)
    val_records = read_jsonl(val_file)
    n_full = len(train_records)
    train_records = stratified_subsample(train_records, train_fraction, SEED)
    print(f"Train: {len(train_records)}/{n_full} items from {train_file} (fraction {train_fraction})")
    print(f"Val:   {len(val_records)} items from {val_file}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.convert_tokens_to_ids(END_OF_TURN) == tokenizer.unk_token_id:
        raise ValueError(f"{END_OF_TURN} is not a single token for {MODEL_ID}")

    max_len = t_cfg["max_length"]
    train_ex, tr_drop, tr_trunc = tokenize_records(train_records, tokenizer, max_len)
    val_ex, va_drop, va_trunc = tokenize_records(val_records, tokenizer, max_len)
    print(f"Tokenized (max_length {max_len}): train dropped {tr_drop}, truncated {tr_trunc}; "
          f"val dropped {va_drop}, truncated {va_trunc}")

    # Model
    load_dtype, precision = pick_precision(torch)
    print(f"Loading {MODEL_ID} ({load_dtype}, precision {precision or 'fp32'})")
    dtype_kw = "dtype" if _accepts(AutoModelForCausalLM.from_pretrained, "dtype") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **{dtype_kw: load_dtype})
    model.config.use_cache = False
    if t_cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=l_cfg["r"],
        lora_alpha=l_cfg["alpha"],
        lora_dropout=l_cfg["dropout"],
        target_modules=list(l_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    args = dict(
        output_dir=str(ckpt_dir),
        run_name=run_name,
        seed=SEED,
        data_seed=SEED,
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_steps=warmup_steps(len(train_ex), cfg),  # = warmup_ratio (portable across versions)
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["micro_batch_size"],
        per_device_eval_batch_size=t_cfg["eval_batch_size"],
        gradient_accumulation_steps=grad_accum_steps(cfg),
        weight_decay=t_cfg["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=t_cfg["logging_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        **precision,
    )
    if t_cfg["gradient_checkpointing"]:
        args["gradient_checkpointing"] = True
        args["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    training_args = TrainingArguments(**args)

    tok_kw = "processing_class" if _accepts(Trainer, "processing_class") else "tokenizer"
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_ex),
        eval_dataset=ListDataset(val_ex),
        data_collator=RightPadCollator(tokenizer.pad_token_id),
        **{tok_kw: tokenizer},
    )

    t0 = time.time()
    trainer.train()
    runtime = time.time() - t0
    # Copy the history first: evaluate() appends an extra eval entry for the reloaded
    # best model, which would show up as a duplicate final epoch in the loss curves.
    log_history = copy.deepcopy(trainer.state.log_history)
    final_eval = trainer.evaluate()  # the best model (load_best_model_at_end)

    # Save adapter + tokenizer + config + summary
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    saved_cfg = deep_merge(cfg, {"data": {"train_file": rel_path(train_file), "val_file": rel_path(val_file),
                                          "train_fraction": train_fraction}})
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(saved_cfg, f, sort_keys=False, allow_unicode=True)

    TRAIN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = TRAIN_LOGS_DIR / f"{run_name}.json"
    log_path.write_text(json.dumps(log_history, indent=2), encoding="utf-8")

    summary = {
        "run_name": run_name,
        "model_id": MODEL_ID,
        "seed": SEED,
        "git_commit": git_commit(),
        "train_file": rel_path(train_file),
        "val_file": rel_path(val_file),
        "train_fraction": train_fraction,
        "train_size": len(train_ex),
        "train_size_before_fraction": n_full,
        "val_size": len(val_ex),
        "dropped_too_long": {"train": tr_drop, "val": va_drop},
        "truncated": {"train": tr_trunc, "val": va_trunc},
        "trainable_params": trainable,
        "total_params": total,
        "precision": next(iter(precision), "fp32"),
        "effective_batch_size": t_cfg["batch_size"],
        "gradient_accumulation_steps": grad_accum_steps(cfg),
        "global_steps": trainer.state.global_step,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "runtime_seconds": round(runtime, 1),
        **final_losses(log_history),
        "best_model_eval_loss": final_eval.get("eval_loss"),
        "lora": l_cfg,
        "training": t_cfg,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    if not keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    print(f"Done in {runtime:.0f}s. best eval_loss {summary['best_eval_loss']}")
    print(f"Wrote adapter to {out_dir} and log history to {log_path}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/lora/<name>.yaml")
    p.add_argument("--run_name", required=True, help="e.g. lora_r16, lora_frac025, smoke")
    p.add_argument("--train_file", default=None, help="default: config data.train_file, else train.jsonl")
    p.add_argument("--val_file", default=None, help="default: config data.val_file, else val.jsonl")
    p.add_argument("--train_fraction", type=float, default=None,
                   help="stratified-by-type subsample of the training set (seed 42); "
                        "default: config data.train_fraction, else 1.0")
    p.add_argument("--keep_checkpoints", action="store_true",
                   help="keep the per-epoch Trainer checkpoints (deleted by default)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    train_file = resolve_path(args.train_file or cfg["data"]["train_file"] or TRAIN_PATH)
    val_file = resolve_path(args.val_file or cfg["data"]["val_file"] or VAL_PATH)
    fraction = args.train_fraction if args.train_fraction is not None else cfg["data"]["train_fraction"]
    train(cfg, args.run_name, train_file, val_file, fraction, args.keep_checkpoints)


if __name__ == "__main__":
    main()
