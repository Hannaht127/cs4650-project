"""Final tables and figures for the report (Person 1, run at the end).

Reads Person 2's and Person 4's result files and writes to reports/tables/ and
reports/figures/. Any missing input is skipped with a warning.

Inputs (all optional):
  data/processed/test.jsonl (or data/interim/test_unverified.jsonl), train/val jsonl
  outputs/results/scores/{system}_{split}.jsonl      per-example scores (Person 2)
  outputs/predictions/{system}_{split}.jsonl         predictions (Person 2)
  outputs/results/train_logs/*.json                  trainer log_history (Person 3)
  outputs/results/sweep_summary.csv, best_run.txt    sweep (Person 3)
  outputs/results/human_eval/{summary.json,per_item.csv}   (Person 4): chart + tables

Score and human-eval field names are matched case-insensitively against several
likely spellings (see METRIC_ALIASES), so small naming differences are tolerated.

Usage:
    python -m src.report.make_figures [--baseline baseline] [--finetuned lora_best] [--split test]
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.io_utils import read_jsonl  # noqa: E402

N_BOOT = 1000
METRIC_ALIASES = {
    "P": ["bertscore_p", "bertscore_precision", "precision", "bert_p", "p"],
    "R": ["bertscore_r", "bertscore_recall", "recall", "bert_r", "r"],
    "F1": ["bertscore_f1", "bertscore_f", "bert_f1", "f1"],
    "chrF": ["chrf", "chrf_score", "chrf++"],
}
METRIC_LABELS = {"P": "BERTScore P", "R": "BERTScore R", "F1": "BERTScore F1", "chrF": "chrF"}


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


# --- Table helpers -----------------------------------------------------------
def md_table(headers, rows) -> str:
    esc = lambda x: str(x).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| " + " | ".join(esc(h) for h in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


_LATEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
              "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
              "±": r"$\pm$", "Δ": r"$\Delta$"}


def latex_escape(s) -> str:
    return "".join(_LATEX_ESC.get(ch, ch) for ch in str(s))


def latex_table(headers, rows, col_spec=None, caption=None, label=None) -> str:
    col_spec = col_spec or "l" + "r" * (len(headers) - 1)
    out = ["\\begin{table}[t]", "\\centering", f"\\begin{{tabular}}{{{col_spec}}}", "\\hline",
           " & ".join(latex_escape(h) for h in headers) + " \\\\", "\\hline"]
    out += [" & ".join(latex_escape(c) for c in row) + " \\\\" for row in rows]
    out += ["\\hline", "\\end{tabular}"]
    if caption:
        out.append(f"\\caption{{{latex_escape(caption)}}}")
    if label:
        out.append(f"\\label{{{label}}}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def save_table(name, headers, rows, caption, col_spec=None) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (config.TABLES_DIR / f"{name}.md").write_text(md_table(headers, rows), encoding="utf-8")
    (config.TABLES_DIR / f"{name}.tex").write_text(
        latex_table(headers, rows, col_spec, caption, f"tab:{name}"), encoding="utf-8")
    print(f"Wrote reports/tables/{name}.md and .tex")


def save_fig(fig, name) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"Wrote reports/figures/{name}.png")


# --- Loading -----------------------------------------------------------------
def _find_col(columns, aliases):
    lower = {str(c).casefold(): c for c in columns}
    for a in aliases:
        if a in lower:
            return lower[a]
    return None


def load_scores(system: str, split: str):
    """Per-example scores as a DataFrame indexed by id with columns P, R, F1, chrF (those found)."""
    path = config.RESULTS_DIR / "scores" / f"{system}_{split}.jsonl"
    if not path.exists():
        warn(f"missing {path.relative_to(config.ROOT)}")
        return None
    df = pd.DataFrame(read_jsonl(path))
    out = pd.DataFrame({"id": df["id"]})
    for key, aliases in METRIC_ALIASES.items():
        col = _find_col(df.columns, aliases)
        if col is not None:
            out[key] = pd.to_numeric(df[col], errors="coerce")
    if "type" in df.columns:
        out["type"] = df["type"]
    return out.set_index("id")


def load_reference(split: str):
    """Reference records (id, turkish, type, english_translation) for the split."""
    candidates = [config.TEST_PATH, config.TEST_UNVERIFIED_PATH] if split == "test" else [
        config.VAL_PATH]
    for p in candidates:
        if p.exists():
            return pd.DataFrame(read_jsonl(p)).set_index("id")
    warn(f"missing reference data for split {split!r}")
    return None


def load_predictions(system: str, split: str):
    path = config.PREDICTIONS_DIR / f"{system}_{split}.jsonl"
    if not path.exists():
        warn(f"missing {path.relative_to(config.ROOT)}")
        return None
    return pd.DataFrame(read_jsonl(path)).set_index("id")


# --- Statistics --------------------------------------------------------------
def paired_bootstrap_ci(diffs, n_boot=N_BOOT, seed=config.SEED):
    """Mean of `diffs` with a 95% percentile bootstrap CI. Returns (mean, lo, hi)."""
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def pair_scores(a: pd.DataFrame, b: pd.DataFrame):
    ids = a.index.intersection(b.index)
    if len(ids) < len(a) or len(ids) < len(b):
        warn(f"only {len(ids)} ids shared between systems (of {len(a)} and {len(b)})")
    return a.loc[ids], b.loc[ids]


# --- Outputs -----------------------------------------------------------------
def main_results_table(base, ft, base_name, ft_name, split) -> None:
    base, ft = pair_scores(base, ft)
    rows = []
    for key in METRIC_ALIASES:
        if key not in base or key not in ft:
            warn(f"metric {key} missing from score files; skipping it in the main table")
            continue
        mean, lo, hi = paired_bootstrap_ci(ft[key].to_numpy() - base[key].to_numpy())
        rows.append([METRIC_LABELS[key], f"{base[key].mean():.3f}", f"{ft[key].mean():.3f}",
                     f"{mean:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"])
    if not rows:
        warn("no metrics found; main results table skipped")
        return
    save_table("main_results", ["Metric", base_name, ft_name, "Diff", "95% CI"], rows,
               f"Automatic metrics on the {split} set (n={len(base)}); CI from a paired bootstrap "
               f"({N_BOOT} resamples, seed {config.SEED}).")


def scores_by_type_chart(base, ft, ref, base_name, ft_name) -> None:
    def with_type(df):
        if "type" in df:
            return df
        if ref is not None and "type" in ref:
            return df.join(ref["type"])
        return None

    b, f = with_type(base), with_type(ft)
    if b is None or f is None or "F1" not in b or "F1" not in f:
        warn("cannot compute scores by type (no type info or F1); chart skipped")
        return
    types = [t for t in config.TYPES if t in set(b["type"].dropna())]
    x = np.arange(len(types))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(x - 0.2, [b.loc[b["type"] == t, "F1"].mean() for t in types], 0.4, label=base_name)
    ax.bar(x + 0.2, [f.loc[f["type"] == t, "F1"].mean() for t in types], 0.4, label=ft_name)
    ax.set_xticks(x, types)
    ax.set_ylabel("BERTScore F1")
    ax.set_title("Score by entry type")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)  # headroom so the legend does not cover the bars
    ax.legend(loc="upper center", ncol=2, frameon=False)
    save_fig(fig, "scores_by_type")


def training_loss_chart() -> None:
    # The smoke test (1 epoch on the pilot set) only checks the pipeline; leave it out.
    files = [p for p in sorted((config.RESULTS_DIR / "train_logs").glob("*.json")) if p.stem != "smoke"]
    if not files:
        warn("no training logs in outputs/results/train_logs/; loss curves skipped")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for p in files:
        log = json.loads(p.read_text(encoding="utf-8"))
        tr = [(e["step"], e["loss"]) for e in log if "loss" in e and "step" in e]
        ev = [(e["epoch"], e["eval_loss"]) for e in log if "eval_loss" in e and "epoch" in e]
        if tr:
            ax1.plot(*zip(*tr), label=p.stem)
        if ev:
            ax2.plot(*zip(*ev), marker="o", label=p.stem)
    ax1.set(xlabel="step", ylabel="training loss", title="Training loss")
    ax2.set(xlabel="epoch", ylabel="validation loss", title="Validation loss")
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))  # whole epochs only
    ax2.legend(fontsize=7)
    save_fig(fig, "training_loss")


def sweep_chart() -> None:
    path = config.RESULTS_DIR / "sweep_summary.csv"
    if not path.exists():
        warn("missing outputs/results/sweep_summary.csv; sweep chart skipped")
        return
    df = pd.read_csv(path)
    run_col = _find_col(df.columns, ["run_name", "run", "name", "config"]) or df.columns[0]
    f1_col = next((c for c in df.columns if "f1" in str(c).casefold()), None)
    if f1_col is None:
        warn("no F1 column in sweep_summary.csv; sweep chart skipped")
        return
    best_path = config.RESULTS_DIR / "best_run.txt"
    best = best_path.read_text(encoding="utf-8").strip() if best_path.exists() else None
    colors = ["tab:green" if str(r) == best else "tab:blue" for r in df[run_col]]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(df[run_col].astype(str), df[f1_col], color=colors)
    ax.set(ylabel="validation BERTScore F1", title="LoRA sweep (best in green)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_fig(fig, "lora_sweep")


def ablation_chart(split, base) -> None:
    runs = [("lora_frac025", 0.25), ("lora_frac050", 0.5), ("lora_best", 1.0)]
    xs, ys, errs = [], [], []
    for name, frac in runs:
        s = load_scores(name, split)
        if s is None or "F1" not in s:
            continue
        mean, lo, hi = paired_bootstrap_ci(s["F1"].to_numpy())
        xs.append(frac), ys.append(mean), errs.append([mean - lo, hi - mean])
    if len(xs) < 2:
        warn("fewer than two ablation runs available; data-size ablation chart skipped")
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(xs, ys, yerr=np.array(errs).T, marker="o", capsize=3, label="fine-tuned")
    if base is not None and "F1" in base:
        ax.axhline(base["F1"].mean(), ls="--", color="gray", label="baseline")
    ax.set(xlabel="fraction of training data", ylabel="BERTScore F1", title="Data-size ablation")
    ax.set_xticks(xs)
    ax.legend()
    save_fig(fig, "data_size_ablation")


def human_eval_chart() -> None:
    d = config.RESULTS_DIR / "human_eval"
    path = d / "per_item.csv"
    if not path.exists():
        warn("missing outputs/results/human_eval/per_item.csv; human-eval chart skipped")
        return
    df = pd.read_csv(path)
    sys_col = _find_col(df.columns, ["system"])
    ad = _find_col(df.columns, ["adequacy"])
    fl = _find_col(df.columns, ["fluency"])
    if not (sys_col and ad and fl):
        warn("per_item.csv is not in long format (system, adequacy, fluency); human-eval chart skipped")
        return
    g = df.groupby(sys_col)[[ad, fl]].agg(["mean", "std"])
    systems = list(g.index)
    x = np.arange(len(systems))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, (col, lab) in enumerate([(ad, "adequacy"), (fl, "fluency")]):
        ax.bar(x + (i - 0.5) * 0.4, g[(col, "mean")], 0.4, yerr=g[(col, "std")], capsize=3, label=lab)
    ax.set_xticks(x, [str(s) for s in systems])
    ax.set(ylabel="mean rating (1-5)", ylim=(0, 5.5), title="Human evaluation")
    ax.legend()
    save_fig(fig, "human_eval")


def _fmt_p(p):
    if p is None:
        return " n/a"
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def human_eval_rows(summary: dict) -> list:
    """Rows of the human-evaluation table from Person 4's summary.json (overall, then by type)."""
    base, ft = summary["systems"]["baseline"], summary["systems"]["finetuned"]
    scopes = [("All", summary["overall"])] + [(t, b) for t, b in summary.get("by_type", {}).items()]
    rows = []
    for scope, blk in scopes:
        n = blk.get("n_items", "")
        for m in ("adequacy", "fluency"):
            a, b = blk["ratings"][base][m], blk["ratings"][ft][m]
            rows.append([f"{scope} (n={n})", f"{m.capitalize()} (1-5)",
                         f"{a['mean']:.2f} ± {a['sd']:.2f}", f"{b['mean']:.2f} ± {b['sd']:.2f}",
                         f"{b['mean'] - a['mean']:+.2f}", f"Wilcoxon p{_fmt_p(blk['wilcoxon'][m]['p_value'])}"])
        lit = blk["literal"]
        rows.append([f"{scope} (n={n})", "Too literal",
                     f"{100 * lit['rate'][base]:.1f}%", f"{100 * lit['rate'][ft]:.1f}%",
                     f"{100 * (lit['rate'][ft] - lit['rate'][base]):+.1f} pp",
                     f"McNemar p{_fmt_p(lit['mcnemar']['p_value'])}"])
        pref = blk["preference"]
        rows.append([f"{scope} (n={n})", "Preferred (wins)",
                     str(pref["wins"][base]), str(pref["wins"][ft]), f"ties {pref['ties']}",
                     f"sign test p{_fmt_p(pref['sign_test_p'])}"])
    return rows


def human_eval_tables() -> None:
    path = config.RESULTS_DIR / "human_eval" / "summary.json"
    if not path.exists():
        warn("missing outputs/results/human_eval/summary.json; human-eval tables skipped")
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    try:
        rows = human_eval_rows(summary)
    except (KeyError, TypeError) as e:
        warn(f"unexpected human-eval summary format ({e}); human-eval tables skipped")
        return
    base, ft = summary["systems"]["baseline"], summary["systems"]["finetuned"]
    save_table("human_eval", ["Subset", "Measure", base, ft, "Diff", "Test"], rows,
               "Human evaluation on the test set (one rater, blind A/B).", col_spec="llllll")

    errs = summary.get("error_types")
    if errs:
        cats = list(errs[base])
        save_table("human_eval_errors", ["Error type", base, ft],
                   [[c.replace("_", " "), str(errs[base][c]), str(errs[ft].get(c, 0))] for c in cats],
                   "Error types per system (human evaluation, test set).", col_spec="lrr")

    cons = summary.get("consistency")
    if cons:
        crow = []
        for m in ("adequacy", "fluency", "literal", "error_type", "preference"):
            if m in cons:
                c = cons[m]
                kappa = c.get("quadratic_weighted_kappa")
                crow.append([m.replace("_", " "), str(c["n"]), f"{100 * c['percent_agreement']:.0f}%",
                             "-" if kappa is None else f"{kappa:.2f}"])
        save_table("human_eval_consistency", ["Measure", "n", "Agreement", "Quadratic weighted kappa"], crow,
                   f"Rater self-consistency on {cons.get('n_repeated_items', '?')} repeated items.",
                   col_spec="lrrr")


def dataset_stats_table() -> None:
    sets = [("clean (all)", config.CLEAN_PATH), ("train", config.TRAIN_PATH), ("val", config.VAL_PATH),
            ("test", config.TEST_PATH if config.TEST_PATH.exists() else config.TEST_UNVERIFIED_PATH)]
    rows = []
    for name, p in sets:
        if not p.exists():
            warn(f"missing {p.relative_to(config.ROOT)}; omitted from dataset statistics")
            continue
        recs = read_jsonl(p)
        words = lambda key: np.mean([len(str(r.get(key, "")).split()) for r in recs]) if recs else 0  # noqa: E731
        en = [r for r in recs if r.get("english_translation")]
        en_len = f"{np.mean([len(r['english_translation'].split()) for r in en]):.1f}" if en else "-"
        rows.append([name, len(recs), sum(r["type"] == "idiom" for r in recs),
                     sum(r["type"] == "proverb" for r in recs), f"{words('turkish'):.1f}", en_len])
    if not rows:
        warn("no data files found; dataset statistics table skipped")
        return
    save_table("dataset_stats",
               ["Set", "Entries", "Idioms", "Proverbs", "Avg Turkish words", "Avg English words"], rows,
               "Dataset statistics.")


def qualitative_table(base, ft, base_preds, ft_preds, ref, base_name, ft_name) -> None:
    if base_preds is None or ft_preds is None or ref is None or "F1" not in base or "F1" not in ft:
        warn("qualitative table needs predictions, references and F1 scores for both systems; skipped")
        return
    base, ft = pair_scores(base, ft)
    delta = (ft["F1"] - base["F1"]).sort_values(ascending=False)
    picks = [("improved", i) for i in delta.index[:10]] + \
            [("worsened", i) for i in delta.sort_values().index[:5]]
    rows = []
    for kind, i in picks:
        if i not in ref.index or i not in base_preds.index or i not in ft_preds.index:
            continue
        rows.append([kind, ref.loc[i, "turkish"], ref.loc[i, "english_translation"],
                     base_preds.loc[i, "prediction"], ft_preds.loc[i, "prediction"], f"{delta[i]:+.3f}"])
    save_table("qualitative", ["", "Turkish", "Reference", base_name, ft_name, "ΔF1"], rows,
               "10 most improved and 5 most worsened test examples (by BERTScore F1).",
               col_spec="lp{3cm}p{3cm}p{3cm}p{3cm}r")


# --- Main --------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--finetuned", default="lora_best")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

    base = load_scores(args.baseline, args.split)
    ft = load_scores(args.finetuned, args.split)
    ref = load_reference(args.split)

    if base is not None and ft is not None:
        main_results_table(base, ft, args.baseline, args.finetuned, args.split)
        scores_by_type_chart(base, ft, ref, args.baseline, args.finetuned)
        qualitative_table(base, ft, load_predictions(args.baseline, args.split),
                          load_predictions(args.finetuned, args.split), ref, args.baseline, args.finetuned)
    training_loss_chart()
    sweep_chart()
    ablation_chart(args.split, base)
    human_eval_chart()
    human_eval_tables()
    dataset_stats_table()
    return 0


if __name__ == "__main__":
    sys.exit(main())
