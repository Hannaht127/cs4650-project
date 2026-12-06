"""Score predictions with BERTScore and chrF (owned by Person 2).

Example:
    python -m src.eval.score --system baseline --split pilot
    python -m src.eval.score --system baseline --split val

The references come from --data, or by default from the split:
pilot -> data/pilot/pilot_test.jsonl, val -> data/processed/val.jsonl,
test -> data/processed/test.jsonl.

Writes
    outputs/results/scores/{system}_{split}.jsonl           per example
    outputs/results/scores/{system}_{split}_summary.json    overall and by type

Per-example record: {id, system, type, prediction, reference,
                     bertscore_p, bertscore_r, bertscore_f1, chrf}
"""

import argparse
import json
from pathlib import Path

from src.config import PILOT_DIR, RESULTS_DIR, TEST_PATH, TYPES, VAL_PATH
from src.io_utils import read_jsonl, write_jsonl

EMPTY = "[EMPTY]"
METRICS = ("bertscore_p", "bertscore_r", "bertscore_f1", "chrf")
SCORES_DIR = RESULTS_DIR / "scores"

DEFAULT_REFERENCES = {
    "pilot": PILOT_DIR / "pilot_test.jsonl",
    "val": VAL_PATH,
    "test": TEST_PATH,
}


def scores_path(system: str, split: str) -> Path:
    return SCORES_DIR / f"{system}_{split}.jsonl"


def summary_path(system: str, split: str) -> Path:
    return SCORES_DIR / f"{system}_{split}_summary.json"


def pair_predictions(predictions, references):
    """Join predictions to references by id.

    Returns rows {id, system, type, prediction, reference}. Empty predictions
    become "[EMPTY]". Raises if a prediction has no reference, or if ids repeat.
    """
    ref_by_id = {}
    for r in references:
        if r["id"] in ref_by_id:
            raise ValueError(f"duplicate id in references: {r['id']}")
        ref_by_id[r["id"]] = r

    rows, seen = [], set()
    for p in predictions:
        pid = p["id"]
        if pid in seen:
            raise ValueError(f"duplicate id in predictions: {pid}")
        seen.add(pid)
        if pid not in ref_by_id:
            raise ValueError(f"prediction {pid} has no reference")
        ref = ref_by_id[pid]
        pred = (p.get("prediction") or "").strip() or EMPTY
        rows.append({
            "id": pid,
            "system": p.get("system"),
            "type": ref["type"],
            "prediction": pred,
            "reference": ref["english_translation"],
        })

    missing = len(ref_by_id) - len(rows)
    if missing:
        print(f"Warning: {missing} reference items have no prediction")
    return rows


def add_chrf(rows):
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    for row in rows:
        row["chrf"] = chrf.sentence_score(row["prediction"], [row["reference"]]).score
    return rows


def add_bertscore(rows, batch_size=64, device=None):
    """Adds bertscore_p/r/f1 to each row and returns the BERTScore hash string."""
    from bert_score import score

    (P, R, F), hash_code = score(
        [r["prediction"] for r in rows],
        [r["reference"] for r in rows],
        lang="en",
        rescale_with_baseline=True,
        batch_size=batch_size,
        device=device,
        return_hash=True,
    )
    for row, p, r, f in zip(rows, P.tolist(), R.tolist(), F.tolist()):
        row["bertscore_p"], row["bertscore_r"], row["bertscore_f1"] = p, r, f
    return hash_code


def _means(rows):
    out = {"n": len(rows)}
    for m in METRICS:
        vals = [r[m] for r in rows if m in r]
        out[m] = sum(vals) / len(vals) if vals else None
    return out


def summarize(rows, system, split, extra=None):
    """Overall and by-type averages of every metric."""
    summary = {
        "system": system,
        "split": split,
        "n": len(rows),
        "n_empty": sum(1 for r in rows if r["prediction"] == EMPTY),
        "overall": _means(rows),
        "by_type": {t: _means([r for r in rows if r["type"] == t]) for t in TYPES},
    }
    if extra:
        summary.update(extra)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--data", default=None, help="reference JSONL (default depends on --split)")
    p.add_argument("--predictions", default=None, help="default outputs/predictions/{system}_{split}.jsonl")
    p.add_argument("--batch_size", type=int, default=64, help="BERTScore batch size")
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    args = p.parse_args(argv)

    from src.inference.generate import prediction_path

    pred_file = args.predictions or prediction_path(args.system, args.split)
    ref_file = args.data or DEFAULT_REFERENCES.get(args.split)
    if ref_file is None:
        p.error(f"no default references for split {args.split!r}; pass --data")

    rows = pair_predictions(read_jsonl(pred_file), read_jsonl(ref_file))
    print(f"Scoring {len(rows)} predictions from {pred_file} against {ref_file}")

    add_chrf(rows)
    from sacrebleu.metrics import CHRF

    corpus_chrf = CHRF().corpus_score(
        [r["prediction"] for r in rows], [[r["reference"] for r in rows]]
    ).score
    bs_hash = add_bertscore(rows, args.batch_size, args.device)

    per_example = [{k: r[k] for k in ("id", "system", "type", "prediction", "reference", *METRICS)} for r in rows]
    write_jsonl(scores_path(args.system, args.split), per_example)

    summary = summarize(rows, args.system, args.split,
                        extra={"chrf_corpus": corpus_chrf, "bertscore_hash": bs_hash,
                               "predictions_file": str(pred_file), "references_file": str(ref_file)})
    out = summary_path(args.system, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    o = summary["overall"]
    print(f"BERTScore F1 {o['bertscore_f1']:.4f}  P {o['bertscore_p']:.4f}  R {o['bertscore_r']:.4f}  "
          f"chrF {o['chrf']:.2f}  (empty: {summary['n_empty']})")
    print(f"Wrote {scores_path(args.system, args.split)} and {out}")


if __name__ == "__main__":
    main()
