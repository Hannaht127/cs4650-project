"""Paired comparison of two scored systems (owned by Person 2).

Example:
    python -m src.eval.compare --a baseline --b lora_best --split test

Reads outputs/results/scores/{system}_{split}.jsonl for both systems, pairs
them by id, and reports for BERTScore F1 and chrF, overall and by type:
  - mean difference (B minus A; positive means B is better),
  - 95% confidence interval and p-value from a paired bootstrap
    (1,000 resamples, seed 42),
  - how many examples A wins, ties and B wins.
Writes outputs/results/comparison_{A}_vs_{B}_{split}.json.
"""

import argparse
import json

import numpy as np

from src.config import RESULTS_DIR, SEED, TYPES
from src.io_utils import read_jsonl

COMPARE_METRICS = ("bertscore_f1", "chrf")
TIE_TOL = 1e-6


def comparison_path(a: str, b: str, split: str):
    return RESULTS_DIR / f"comparison_{a}_vs_{b}_{split}.json"


def pair_scores(rows_a, rows_b):
    """Return (ids, types, a_by_id, b_by_id) for ids present in both systems."""
    a = {r["id"]: r for r in rows_a}
    b = {r["id"]: r for r in rows_b}
    only_a, only_b = set(a) - set(b), set(b) - set(a)
    if only_a or only_b:
        print(f"Warning: {len(only_a)} ids only in A, {len(only_b)} only in B; using the overlap")
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("the two systems share no ids")
    types = [a[i]["type"] for i in ids]
    return ids, types, a, b


def paired_bootstrap(diffs, n_boot=1000, seed=SEED):
    """Mean difference, 95% CI and two-sided p-value for H0: mean difference = 0.

    The p-value uses the shifted bootstrap: the share of resampled means that are at
    least as far from the observed mean as the observed mean is from 0.
    """
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    mean = float(diffs.mean())
    rng = np.random.default_rng(seed)
    boot = diffs[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    extreme = int(np.sum(np.abs(boot - mean) >= abs(mean)))
    p = (extreme + 1) / (n_boot + 1)
    return {"mean_diff": mean, "ci95": [float(lo), float(hi)], "p_value": float(p), "n": n}


def win_tie_loss(diffs, tol=TIE_TOL):
    diffs = np.asarray(diffs, dtype=float)
    return {
        "b_wins": int(np.sum(diffs > tol)),
        "ties": int(np.sum(np.abs(diffs) <= tol)),
        "a_wins": int(np.sum(diffs < -tol)),
    }


def compare_block(ids, a, b, n_boot, seed):
    block = {"n": len(ids)}
    for m in COMPARE_METRICS:
        va = np.array([a[i][m] for i in ids], dtype=float)
        vb = np.array([b[i][m] for i in ids], dtype=float)
        d = vb - va
        block[m] = {
            "mean_a": float(va.mean()),
            "mean_b": float(vb.mean()),
            **paired_bootstrap(d, n_boot, seed),
            **win_tie_loss(d),
        }
    return block


def compare(rows_a, rows_b, name_a, name_b, split, n_boot=1000, seed=SEED):
    ids, types, a, b = pair_scores(rows_a, rows_b)
    result = {
        "a": name_a, "b": name_b, "split": split,
        "difference": "b minus a", "n_boot": n_boot, "seed": seed,
        "overall": compare_block(ids, a, b, n_boot, seed),
        "by_type": {},
    }
    for t in TYPES:
        t_ids = [i for i, ty in zip(ids, types) if ty == t]
        if len(t_ids) >= 2:
            result["by_type"][t] = compare_block(t_ids, a, b, n_boot, seed)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="first system, e.g. baseline")
    p.add_argument("--b", required=True, help="second system, e.g. lora_best")
    p.add_argument("--split", required=True)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    from src.eval.score import scores_path

    result = compare(read_jsonl(scores_path(args.a, args.split)), read_jsonl(scores_path(args.b, args.split)),
                     args.a, args.b, args.split, args.n_boot, args.seed)
    out = comparison_path(args.a, args.b, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    for m in COMPARE_METRICS:
        r = result["overall"][m]
        print(f"{m}: {args.b} - {args.a} = {r['mean_diff']:+.4f}  "
              f"95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  p={r['p_value']:.4f}  "
              f"wins A/tie/B {r['a_wins']}/{r['ties']}/{r['b_wins']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
