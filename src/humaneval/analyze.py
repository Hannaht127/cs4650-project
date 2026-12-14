"""Analyse the human-evaluation ratings."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy import stats

from src import config
from src.humaneval.build_sheet import (ERROR_TYPES, KEY_PATH, PREFERENCES, RATING_SHEET, SHEET_PATH)
from src.io_utils import read_jsonl

OUT_DIR = config.RESULTS_DIR / "human_eval"
SUMMARY_PATH = OUT_DIR / "summary.json"
PER_ITEM_PATH = OUT_DIR / "per_item.csv"
SIDES = ("A", "B")
FIELDS = ("adequacy", "fluency", "literal", "error_type")
F1_ALIASES = ("bertscore_f1", "bertscore_f", "bert_f1", "f1")


# --- reading and validating --------------------------------------------------
def cell_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def read_ratings(path: Path) -> list:
    """Return [(excel_row, {column: text})] for rows that have a row_id."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found (run src.humaneval.build_sheet first)")
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[RATING_SHEET] if RATING_SHEET in wb.sheetnames else wb.worksheets[0]
    it = ws.iter_rows(values_only=True)
    header = [cell_text(h) for h in next(it, [])]
    out = []
    for n, values in enumerate(it, start=2):
        row = {h: cell_text(v) for h, v in zip(header, values) if h}
        if any(row.values()):
            out.append((n, row))
    wb.close()
    return out


def parse_row(row: dict):
    """Validate one sheet row. Returns (parsed, errors); parsed is None if there are errors."""
    errors, parsed = [], {}
    for side in SIDES:
        for f in ("adequacy", "fluency"):
            v = row.get(f"{f}_{side}", "")
            if v not in {"1", "2", "3", "4", "5"}:
                errors.append(f"{f}_{side} is {v!r} (need 1-5)" if v else f"{f}_{side} is empty")
            else:
                parsed[f"{f}_{side}"] = int(v)
        v = row.get(f"literal_{side}", "").lower()
        if v not in ("yes", "no"):
            errors.append(f"literal_{side} is {v!r} (need yes/no)" if v else f"literal_{side} is empty")
        else:
            parsed[f"literal_{side}"] = v == "yes"
        v = row.get(f"error_type_{side}", "").lower()
        if v not in ERROR_TYPES:
            errors.append(f"error_type_{side} is {v!r}" if v else f"error_type_{side} is empty")
        else:
            parsed[f"error_type_{side}"] = v
    v = row.get("preference", "")
    norm = {"a": "A", "b": "B", "tie": "tie"}.get(v.lower())
    if norm not in PREFERENCES:
        errors.append(f"preference is {v!r} (need A/B/tie)" if v else "preference is empty")
    else:
        parsed["preference"] = norm
    parsed["comment"] = row.get("comment", "")
    return (None if errors else parsed), errors


def validate(rows: list, row_ids: set):
    """Returns (parsed_by_row_id, errors). Errors carry Excel row numbers."""
    parsed, errors, seen = {}, [], {}
    for n, row in rows:
        rid = row.get("row_id", "")
        if rid not in row_ids:
            errors.append(f"row {n}: row_id {rid!r} is not in key.json" if rid else f"row {n}: row_id is empty")
            continue
        if rid in seen:
            errors.append(f"row {n}: row_id {rid} is a duplicate of row {seen[rid]}")
            continue
        seen[rid] = n
        p, errs = parse_row(row)
        errors += [f"row {n} ({rid}): {e}" for e in errs]
        if p is not None:
            parsed[rid] = p
    for rid in sorted(row_ids - set(seen)):
        errors.append(f"{rid} is missing from the sheet")
    return parsed, errors


# --- un-blinding --------------------------------------------------------------
def unblind(parsed: dict, key_rows: dict) -> dict:
    """row_id -> {"id", "repeat_of", "by_system": {system: {field: value}}, "winner": system|"tie"}."""
    out = {}
    for rid, p in parsed.items():
        k = key_rows[rid]
        by_system = {k[side]: {f: p[f"{f}_{side}"] for f in FIELDS} for side in SIDES}
        winner = "tie" if p["preference"] == "tie" else k[p["preference"]]
        out[rid] = {"id": k["id"], "repeat_of": k.get("repeat_of"), "by_system": by_system,
                    "winner": winner, "comment": p["comment"]}
    return out


# --- statistics -----------------------------------------------------------------
def _f(x):
    """float, with NaN -> None, for JSON."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def mean_sd(values) -> dict:
    v = np.asarray(list(values), dtype=float)
    return {"n": int(v.size), "mean": _f(v.mean()) if v.size else None,
            "sd": _f(v.std(ddof=1)) if v.size > 1 else None}


def wilcoxon_paired(ft, base) -> dict:
    """Wilcoxon signed-rank on paired ratings."""
    ft, base = np.asarray(ft, dtype=float), np.asarray(base, dtype=float)
    d = ft - base
    res = {"n": int(d.size), "n_nonzero": int(np.count_nonzero(d)),
           "mean_diff": _f(d.mean()) if d.size else None,
           "median_diff": _f(np.median(d)) if d.size else None,
           "statistic": None, "p_value": None}
    if res["n_nonzero"] == 0:
        res["p_value"] = 1.0 if d.size else None
        return res
    r = stats.wilcoxon(ft, base, zero_method="wilcox")
    res["statistic"], res["p_value"] = _f(r.statistic), _f(r.pvalue)
    return res


def mcnemar_exact(base_yes, ft_yes) -> dict:
    """Exact McNemar test on paired yes/no outcomes."""
    base_yes, ft_yes = np.asarray(base_yes, bool), np.asarray(ft_yes, bool)
    b = int(np.sum(base_yes & ~ft_yes))  # only baseline literal
    c = int(np.sum(~base_yes & ft_yes))  # only finetuned literal
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_baseline": b, "only_finetuned": c, "both": int(np.sum(base_yes & ft_yes)),
            "neither": int(np.sum(~base_yes & ~ft_yes)), "p_value": _f(p)}


def sign_test(wins_ft: int, wins_base: int) -> float:
    n = wins_ft + wins_base
    return _f(stats.binomtest(wins_ft, n, 0.5).pvalue) if n else 1.0


def percent_agreement(a, b) -> float:
    a, b = list(a), list(b)
    return _f(np.mean([x == y for x, y in zip(a, b)])) if a else None


def quadratic_weighted_kappa(a, b, categories=(1, 2, 3, 4, 5)):
    """Cohen's kappa with quadratic weights. None if undefined."""
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1
    n = o.sum()
    if n == 0:
        return None
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float) / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / n
    denom = (w * e).sum()
    if denom == 0:
        return None
    return _f(1 - (w * o).sum() / denom)


def spearman(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": int(x.size), "rho": None, "p_value": None}
    r = stats.spearmanr(x, y)
    return {"n": int(x.size), "rho": _f(r.statistic), "p_value": _f(r.pvalue)}


# --- analysis -------------------------------------------------------------------
def per_item_frame(items: dict, types: dict, systems: tuple, f1: dict) -> pd.DataFrame:
    """Long table over the primary rows."""
    recs = []
    for rid, it in sorted(items.items(), key=lambda kv: kv[1]["id"]):
        if it["repeat_of"]:
            continue
        for s in systems:
            r = it["by_system"][s]
            other = systems[1] if s == systems[0] else systems[0]
            outcome = "tie" if it["winner"] == "tie" else ("win" if it["winner"] == s else "loss")
            recs.append({"id": it["id"], "row_id": rid, "type": types.get(it["id"], ""),
                         "system": s, "adequacy": r["adequacy"], "fluency": r["fluency"],
                         "literal": int(r["literal"]), "error_type": r["error_type"],
                         "preference": outcome, "vs": other,
                         "bertscore_f1": f1.get(s, {}).get(it["id"]),
                         "comment": it["comment"]})
    return pd.DataFrame(recs)


def _block(df: pd.DataFrame, systems: tuple) -> dict:
    base, ft = systems
    wide = {s: df[df.system == s].set_index("id").sort_index() for s in systems}
    out = {"n_items": int(len(wide[base])), "ratings": {}, "wilcoxon": {}}
    for s in systems:
        out["ratings"][s] = {f: mean_sd(wide[s][f]) for f in ("adequacy", "fluency")}
    for f in ("adequacy", "fluency"):
        out["wilcoxon"][f] = wilcoxon_paired(wide[ft][f], wide[base][f])
    lit = {s: wide[s]["literal"].astype(bool) for s in systems}
    out["literal"] = {"rate": {s: _f(lit[s].mean()) if len(lit[s]) else None for s in systems},
                      "count": {s: int(lit[s].sum()) for s in systems},
                      "mcnemar": mcnemar_exact(lit[base], lit[ft])}
    wins = {s: int((wide[s]["preference"] == "win").sum()) for s in systems}
    ties = int((wide[base]["preference"] == "tie").sum())
    out["preference"] = {"wins": wins, "ties": ties,
                         "sign_test_p": sign_test(wins[ft], wins[base])}
    return out


def consistency(items: dict, systems: tuple) -> dict:
    pairs = [(items[it["repeat_of"]], it) for it in items.values() if it["repeat_of"]]
    res = {"n_repeated_items": len(pairs)}
    for f in FIELDS:
        a = [o["by_system"][s][f] for o, _ in pairs for s in systems]
        b = [r["by_system"][s][f] for _, r in pairs for s in systems]
        entry = {"n": len(a), "percent_agreement": percent_agreement(a, b)}
        if f in ("adequacy", "fluency"):
            entry["within_one"] = _f(np.mean([abs(x - y) <= 1 for x, y in zip(a, b)])) if a else None
            entry["quadratic_weighted_kappa"] = quadratic_weighted_kappa(a, b)
        res[f] = entry
    res["preference"] = {"n": len(pairs),
                         "percent_agreement": percent_agreement([o["winner"] for o, _ in pairs],
                                                                [r["winner"] for _, r in pairs])}
    return res


def load_f1(system: str, split: str) -> dict:
    path = config.RESULTS_DIR / "scores" / f"{system}_{split}.jsonl"
    if not path.exists():
        print(f"WARNING: {path.relative_to(config.ROOT)} not found; BERTScore correlation skipped "
              f"for {system}", file=sys.stderr)
        return {}
    out = {}
    for r in read_jsonl(path):
        key = next((k for k in F1_ALIASES if k in r), None)
        if key is not None and r[key] is not None:
            out[r["id"]] = float(r[key])
    return out


def analyze(items: dict, types: dict, systems: tuple, f1: dict) -> tuple:
    df = per_item_frame(items, types, systems, f1)
    summary = {"systems": {"baseline": systems[0], "finetuned": systems[1]},
               "difference": "finetuned - baseline"}
    summary["overall"] = _block(df, systems)
    summary["by_type"] = {t: _block(df[df.type == t], systems)
                          for t in config.TYPES if (df.type == t).any()}
    summary["error_types"] = {s: {e: int(c) for e, c in
                                  Counter(df[df.system == s]["error_type"]).items()}
                              for s in systems}
    for s in systems:
        for e in ERROR_TYPES:
            summary["error_types"][s].setdefault(e, 0)
        summary["error_types"][s] = {e: summary["error_types"][s][e] for e in ERROR_TYPES}
    summary["consistency"] = consistency(items, systems)
    corr = {}
    have = df.dropna(subset=["bertscore_f1"])
    if len(have):
        corr["pooled"] = spearman(have["bertscore_f1"], have["adequacy"])
        for s in systems:
            sub = have[have.system == s]
            corr[s] = spearman(sub["bertscore_f1"], sub["adequacy"])
    summary["bertscore_f1_vs_adequacy_spearman"] = corr or None
    return summary, df


def _fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def print_summary(s: dict) -> None:
    base, ft = s["systems"]["baseline"], s["systems"]["finetuned"]
    o = s["overall"]
    print(f"\nHuman evaluation ({o['n_items']} items): {ft} vs {base}")
    for f in ("adequacy", "fluency"):
        a, b, w = o["ratings"][base][f], o["ratings"][ft][f], o["wilcoxon"][f]
        print(f"  {f:9s} {base}: {_fmt(a['mean'])} ± {_fmt(a['sd'])}   {ft}: {_fmt(b['mean'])} ± "
              f"{_fmt(b['sd'])}   diff {_fmt(w['mean_diff'], 3)}  Wilcoxon p={_fmt(w['p_value'], 4)}")
    lit = o["literal"]
    print(f"  literal   {base}: {_fmt(lit['rate'][base])}   {ft}: {_fmt(lit['rate'][ft])}   "
          f"McNemar p={_fmt(lit['mcnemar']['p_value'], 4)}")
    p = o["preference"]
    print(f"  preference {ft} wins {p['wins'][ft]}, {base} wins {p['wins'][base]}, ties {p['ties']}   "
          f"sign test p={_fmt(p['sign_test_p'], 4)}")
    c = s["consistency"]
    print(f"  consistency on {c['n_repeated_items']} repeats: adequacy agreement "
          f"{_fmt(c['adequacy']['percent_agreement'])} (QWK {_fmt(c['adequacy']['quadratic_weighted_kappa'])}), "
          f"fluency {_fmt(c['fluency']['percent_agreement'])} (QWK {_fmt(c['fluency']['quadratic_weighted_kappa'])}), "
          f"preference {_fmt(c['preference']['percent_agreement'])}")
    corr = s["bertscore_f1_vs_adequacy_spearman"]
    if corr:
        print(f"  BERTScore F1 vs adequacy: Spearman rho={_fmt(corr['pooled']['rho'])} "
              f"(p={_fmt(corr['pooled']['p_value'], 4)}, n={corr['pooled']['n']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=SHEET_PATH)
    ap.add_argument("--key", type=Path, default=KEY_PATH)
    ap.add_argument("--test", type=Path, default=config.TEST_PATH)
    ap.add_argument("--check", action="store_true",
                    help="validate the sheet and show progress only (does not un-blind)")
    args = ap.parse_args(argv)

    try:
        key = json.loads(Path(args.key).read_text(encoding="utf-8"))
        rows = read_ratings(args.sheet)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    parsed, errors = validate(rows, set(key["rows"]))
    total = len(key["rows"])

    if args.check:
        empty = [e for e in errors if e.endswith("is empty")]
        other = [e for e in errors if not e.endswith("is empty")]
        for e in other:
            print(f"ERROR: {e}", file=sys.stderr)
        print(f"{len(parsed)} of {total} rows fully rated; {len(empty)} empty cells; "
              f"{len(other)} invalid value(s)")
        return 1 if other else 0

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        print(f"{len(errors)} error(s); {len(parsed)} of {total} rows fully rated. Nothing written.",
              file=sys.stderr)
        return 1

    systems = (key["systems"]["baseline"], key["systems"]["finetuned"])
    types = {r["id"]: r.get("type", "") for r in read_jsonl(args.test)} if Path(args.test).exists() else {}
    split = key.get("split", "test")
    f1 = {s: load_f1(s, split) for s in systems}
    items = unblind(parsed, key["rows"])
    summary, df = analyze(items, types, systems, f1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    df.to_csv(PER_ITEM_PATH, index=False, encoding="utf-8")
    print_summary(summary)
    print(f"\nwrote {SUMMARY_PATH.relative_to(config.ROOT)} and {PER_ITEM_PATH.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
