"""Compare the top-k checkpoint ensemble with ExcelFormer's own model selection, on the same runs.

Both scores come from the same seed_*.json files written by train.py:
    original: test_score_at_best_validation  (one epoch, the best on validation: the paper's number)
    top-k:    test_score_topk_ensemble       (average prediction of the k best validation epochs)
so the two differ only in how the final prediction is made. Per dataset: mean +- std over seeds
(AUC / accuracy, higher is better; RMSE in original units, lower is better), relative improvement and
seeds better. Over all datasets (one observation per dataset):
    - datasets better / tied / worse, median and mean relative improvement, worst dataset;
    - same-seed pairs where top-k is better;
    - datasets where the std over seeds is smaller, median change of the std;
    - Wilcoxon signed-rank test on the relative improvement;
    - sign test (datasets better vs. worse, ties dropped);
    - Wilcoxon signed-rank test on log(std top-k / std original) (datasets with both std > 0).
Written to results/topk_<group>_<mix_type>.{md,json}.

    python experiments/compare_topk.py                            # small datasets, Hid-Mix
    python experiments/compare_topk.py --group large --mix-type feat_mix
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

ORIGINAL, TOPK = "test_score_at_best_validation", "test_score_topk_ensemble"


def load_runs(group: str, mix_type: str, dataset: str) -> tuple[str | None, dict[int, tuple[float, float]]]:
    """(metric, {seed: (original, top-k)}) with RMSE positive for regression."""
    metric, runs = None, {}
    for path in sorted((config.RESULTS_DIR / group / mix_type / dataset).glob("seed_*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("status") != "success" or record.get(TOPK) is None:
            continue  # failed, or trained without --topk
        metric = record["metric"]
        sign = -1.0 if metric == "neg_rmse" else 1.0
        runs[int(record["seed"])] = (sign * float(record[ORIGINAL]), sign * float(record[TOPK]))
    return metric, runs


def _std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def dataset_row(dataset: str, metric: str, runs: dict[int, tuple[float, float]]) -> dict:
    lower = metric == "neg_rmse"
    original, top = [runs[s][0] for s in sorted(runs)], [runs[s][1] for s in sorted(runs)]
    base_mean, mean = statistics.fmean(original), statistics.fmean(top)
    gain = ((base_mean - mean) if lower else (mean - base_mean)) / abs(base_mean) if base_mean else 0.0
    better = sum((t < o) if lower else (t > o) for o, t in zip(original, top))
    return {"dataset": dataset, "metric": "rmse" if lower else metric, "lower_is_better": lower,
            "n_seeds": len(runs), "original_mean": base_mean, "original_std": _std(original),
            "topk_mean": mean, "topk_std": _std(top), "relative_improvement": gain,
            "seeds_better": better}


def summarize(group: str, mix_type: str, tol: float = 1e-12) -> dict:
    rows, missing = [], []
    for dataset in config.GROUPS[group]:
        metric, runs = load_runs(group, mix_type, dataset)
        if runs:
            rows.append(dataset_row(dataset, metric, runs))
        else:
            missing.append(dataset)
    if not rows:
        return {"group": group, "mix_type": mix_type, "rows": [], "missing": missing, "overall": None}

    gains = [row["relative_improvement"] for row in rows]
    n_better = sum(g > tol for g in gains)
    n_worse = sum(g < -tol for g in gains)
    worst = min(rows, key=lambda row: row["relative_improvement"])
    std_rows = [r for r in rows if r["topk_std"] != r["original_std"]]
    ratio_rows = [r for r in rows if r["topk_std"] > 0 and r["original_std"] > 0]
    log_ratios = [math.log(r["topk_std"] / r["original_std"]) for r in ratio_rows]

    def wilcoxon_p(values: list[float]) -> float | None:
        try:
            return float(wilcoxon(values).pvalue) if any(v != 0 for v in values) and len(values) > 1 else None
        except ValueError:
            return None

    overall = {
        "n_datasets": len(rows), "n_better": n_better, "n_tied": len(rows) - n_better - n_worse,
        "n_worse": n_worse,
        "median_relative_improvement": statistics.median(gains),
        "mean_relative_improvement": statistics.fmean(gains),
        "seed_pairs_better": sum(row["seeds_better"] for row in rows),
        "seed_pairs": sum(row["n_seeds"] for row in rows),
        "worst_dataset": worst["dataset"], "worst_relative_improvement": worst["relative_improvement"],
        "n_worse_below_0.2%": sum(-0.002 < g < -tol for g in gains),
        "n_std_smaller": sum(r["topk_std"] < r["original_std"] for r in std_rows),
        "n_std_compared": len(std_rows),
        "median_std_change": (statistics.median(math.exp(v) - 1 for v in log_ratios) if log_ratios else None),
        "wilcoxon_p": wilcoxon_p(gains),
        "sign_test_p": (float(binomtest(n_better, n_better + n_worse, 0.5).pvalue)
                        if n_better + n_worse else None),
        "wilcoxon_log_std_ratio_p": wilcoxon_p(log_ratios),
    }
    return {"group": group, "mix_type": mix_type, "k": config.TOPK, "rows": rows, "missing": missing,
            "overall": overall}


def _fmt(value: float, metric: str) -> str:
    return f"{value:.4g}" if metric == "rmse" else f"{value:.4f}"


def _p(value: float | None) -> str:
    return "-" if value is None else f"{value:.3g}"


def to_markdown(summary: dict) -> str:
    o, group, mix = summary["overall"], summary["group"], summary["mix_type"]
    lines = [f"# Top-k checkpoint ensemble vs. ExcelFormer ({group}, {mix})", "",
             "Same runs, two ways to make the final prediction: **original** = the epoch with the best "
             "validation score (the paper's number), **top-k** = average prediction of the k best "
             "validation epochs. AUC / accuracy: higher is better; RMSE (original units): lower is better.", ""]
    if o is None:
        return "\n".join(lines + ["No finished runs with a top-k score yet."])
    lines += ["## Overall (one observation per dataset)", "",
              "| criterion | result |", "|---|---|",
              f"| datasets improved | {o['n_better']}/{o['n_datasets']} ({o['n_tied']} tied, {o['n_worse']} worse) |",
              f"| relative improvement | median {o['median_relative_improvement']:+.2%}, "
              f"mean {o['mean_relative_improvement']:+.2%} |",
              f"| same-seed pairs where top-k is better | {o['seed_pairs_better']}/{o['seed_pairs']} "
              f"({o['seed_pairs_better'] / o['seed_pairs']:.0%}) |",
              f"| worst dataset | {o['worst_relative_improvement']:+.2%} ({o['worst_dataset']}); "
              f"{o['n_worse_below_0.2%']}/{o['n_worse']} worse datasets lose less than 0.2% |",
              f"| std over seeds smaller | {o['n_std_smaller']}/{o['n_std_compared']} datasets"
              + ("" if o["median_std_change"] is None else f", median change {o['median_std_change']:+.0%}") + " |",
              f"| Wilcoxon signed-rank, relative improvement | p = {_p(o['wilcoxon_p'])} |",
              f"| sign test (better vs. worse, ties dropped) | p = {_p(o['sign_test_p'])} |",
              f"| Wilcoxon signed-rank, log(std top-k / std original) | p = {_p(o['wilcoxon_log_std_ratio_p'])} |",
              "", "## Per dataset", "",
              "| dataset | metric | original | top-k | rel. | seeds better |", "|---|---|---|---|:-:|:-:|"]
    for row in summary["rows"]:
        m = row["metric"]
        arrow = "↓" if row["lower_is_better"] else "↑"
        lines.append(f"| {row['dataset']} | {m.upper()} {arrow} | {_fmt(row['original_mean'], m)} ± "
                     f"{_fmt(row['original_std'], m)} | {_fmt(row['topk_mean'], m)} ± {_fmt(row['topk_std'], m)} | "
                     f"{row['relative_improvement']:+.2%} | {row['seeds_better']}/{row['n_seeds']} |")
    if summary["missing"]:
        lines += ["", f"Not included (no finished run with a top-k score): {', '.join(summary['missing'])}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--group", choices=list(config.GROUPS), default="small")
    parser.add_argument("--mix-type", choices=config.ALL_MIX_TYPES, default="hidden_mix")
    parser.add_argument("--results", default=None, help=f"results folder of train.py [{config.RESULTS_DIR}]")
    args = parser.parse_args()
    config.set_dirs(results=args.results)

    summary = summarize(args.group, args.mix_type)
    markdown = to_markdown(summary)
    out = config.RESULTS_DIR / f"topk_{args.group}_{args.mix_type}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"written to {out}.md (+ .json)")
    return 0 if summary["overall"] else 1


if __name__ == "__main__":
    sys.exit(main())
