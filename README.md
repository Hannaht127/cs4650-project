# Turkish Idiom Translation

Fine-tune a small LLM (Qwen3-1.7B) with LoRA to translate Turkish idioms and proverbs into
natural English, then compare it with the un-tuned baseline using BERTScore, chrF and human
evaluation. See the team's task breakdown for who owns what.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in OPENAI_API_KEY, DRAFT_MODEL, HF_TOKEN
pytest                      # sanity check
```

Never commit `.env`, API keys or model weights. Share adapters via Hugging Face Hub or Google Drive.

For the Kaggle download you also need Kaggle credentials (`~/.kaggle/kaggle.json`).

## Shared decisions

- Model: `Qwen/Qwen3-1.7B`, defined only in `src/config.py`. Chat template with `enable_thinking=False`.
- Seed 42 everywhere. Splits: test 200, validation 200, train = the rest.
- One prompt function (`src/prompts.py`), used for both training and inference.
- Data record: `{id, turkish, tdk_meaning, type, english_translation, english_meaning, source}`;
  prediction record: `{id, system, raw_output, prediction}` in `outputs/predictions/{system}_{split}.jsonl`.
- Use `src/io_utils.py` (`read_jsonl`, `write_jsonl`, `append_jsonl`) for all JSONL.
- Changes to `config.py`, `prompts.py` or the record formats need a PR approved by all four people.

## Branches

`p1-data`, `p2-eval`, `p3-train`, `p4-humaneval`. Merge into `main` via a PR reviewed by one teammate.

## Person 1 pipeline

```bash
# 1. Clean (downloads the Kaggle dataset, writes data/interim/clean.jsonl)
python -m src.data.clean --download

# 2. LLM drafts (resumable; commit data/interim/drafts.jsonl)
python -m src.data.draft_translations --dry-run
python -m src.data.draft_translations --limit 200     # enough for the pilot set
python -m src.data.make_pilot                         # data/pilot/pilot_{train,test}.jsonl
python -m src.data.draft_translations                 # the rest

# 3. Splits (train/val/test_unverified, spotcheck ids, split_stats.json)
python -m src.data.split

# 4. At the end, after Persons 2 and 4 have committed their results
python -m src.report.make_figures
```

Drafts are processed in a fixed shuffled order, so any prefix (such as `--limit 200`) is a random
sample, and the pilot set is stratified by type.

If column auto-detection in `clean.py` picks the wrong columns, it prints the column names; set
`COLUMN_OVERRIDES` in `src/config.py`.

## Adapters

Links to the best and ablation adapters (Person 3 adds these):

- https://drive.google.com/drive/folders/1hEkiKiNKr6FVROy78pz7dpUexaMZd605?usp=drive_link
