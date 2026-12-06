"""Batch inference for the baseline or a LoRA adapter (owned by Person 2).

Example:
    python -m src.inference.generate --data data/pilot/pilot_test.jsonl \
        --system baseline --split pilot
    python -m src.inference.generate --data data/processed/val.jsonl \
        --system lora_r16 --split val --adapter outputs/adapters/lora_r16

Writes outputs/predictions/{system}_{split}.jsonl with records
{id, system, raw_output, prediction}.
"""

import argparse
import time
from pathlib import Path

from src.config import MODEL_ID, PREDICTIONS_DIR, SEED
from src.inference.postprocess import postprocess
from src.io_utils import read_jsonl, write_jsonl
from src.prompts import format_prompt


def prediction_path(system: str, split: str) -> Path:
    return PREDICTIONS_DIR / f"{system}_{split}.jsonl"


def pick_dtype(torch):
    """bf16 on GPUs that support it, else fp16 on GPU, else fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(torch)
    print(f"Loading {MODEL_ID} on {device} ({dtype})")

    # Load the tokenizer from the adapter folder if it has one, so training and
    # inference use the exact same tokenizer.
    tok_source = MODEL_ID
    if adapter and Path(adapter).is_dir() and (Path(adapter) / "tokenizer_config.json").exists():
        tok_source = adapter
    tokenizer = AutoTokenizer.from_pretrained(tok_source)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel

        print(f"Loading adapter {adapter} and merging it")
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.to(device)
    model.eval()

    # Greedy decoding: clear Qwen's default sampling settings to avoid warnings.
    gc = model.generation_config
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    return model, tokenizer, device


def generate(records, model, tokenizer, device, batch_size=32, max_new_tokens=64):
    """Return one raw output string per record, in the same order as `records`."""
    import torch

    prompts = [format_prompt(tokenizer, r["turkish"], r["type"]) for r in records]
    # Sort by length so batches have little padding; restore order at the end.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [None] * len(prompts)

    for start in range(0, len(order), batch_size):
        idx = order[start: start + batch_size]
        batch = [prompts[i] for i in idx]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for i, text in zip(idx, texts):
            outputs[i] = text
        print(f"  {min(start + batch_size, len(order))}/{len(order)}")
    return outputs


def make_records(records, raw_outputs, system):
    return [
        {
            "id": r["id"],
            "system": system,
            "raw_output": raw,
            "prediction": postprocess(raw),
        }
        for r, raw in zip(records, raw_outputs)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="input JSONL with id, turkish, type")
    p.add_argument("--system", required=True, help="e.g. baseline, lora_best, lora_r16")
    p.add_argument("--split", required=True, help="e.g. pilot, val, test")
    p.add_argument("--adapter", default=None, help="local adapter folder or HF Hub repo")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="only the first N items (for quick tests)")
    args = p.parse_args(argv)

    from transformers import set_seed

    set_seed(SEED)

    records = read_jsonl(args.data)
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} items from {args.data}")

    model, tokenizer, device = load_model(args.adapter)
    t0 = time.time()
    raw = generate(records, model, tokenizer, device, args.batch_size, args.max_new_tokens)
    preds = make_records(records, raw, args.system)

    out = prediction_path(args.system, args.split)
    write_jsonl(out, preds)
    n_empty = sum(1 for r in preds if not r["prediction"])
    print(f"Wrote {len(preds)} predictions to {out} in {time.time() - t0:.0f}s ({n_empty} empty)")


if __name__ == "__main__":
    main()
