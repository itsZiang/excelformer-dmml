"""Compare our results with the paper's tables (Table 14: small datasets, Table 15: large).

For every dataset and mix type: the mean over seeds of test_score_at_best_validation (the
test score at the epoch with the best validation score) next to the paper's value from
paper_results/<group>.csv. Metrics: ROC AUC (binary), accuracy (multi-class), -RMSE in the
original target units (regression); higher is better. Writes results/comparison_<group>.json.
train.py calls this at the end; run it alone to summarize at any time:

    python experiments/evaluate.py
    python experiments/evaluate.py --group small --results /kaggle/working/results
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

TITLES = {
    "small": (
        "Performance of ExcelFormer with other state-of-the-art models on 96 public small-scale datasets. "
        "O.: ExcelFormer; O. + F: ExcelFormer with Feat-Mix; O. + H: ExcelFormer with Hid-Mix; XGb: XGboost, "
        "Cat: Catboost; FTT: FT-Transformer; TapP: TabPFN; TT: TransTab; XT: XTab. “(d)”: using default "
        "hyperparameters; “(t)”: hyperparameter fine-tuning is performed. “(M)”: Mix Tuned version; "
        "“(F)”: Fully Tuned version. TabPFN is designed for classification, we mark “n/a” in "
        "regression tasks"
    ),
    "large": (
        "Performance of ExcelFormer with other state-of-the-art models on 21 public large-scale datasets. "
        "Excel: ExcelFormer; Excel + F: ExcelFormer with Feat-Mix; Excel + H: ExcelFormer with Hid-Mix; "
        "XGb: XGboost, Cat: Catboost; “(d)”: using default hyperparameters; “(t)”: hyperparameter "
        "fine-tuning is performed. “(M)”: Mix Tuned; “(F)”: Fully Tuned."
    ),
}
# The paper's tables have no per-dataset column for ExcelFormer without augmentation ("none"):
# it only appears as an aggregate ranking (Table 4), so its "paper" value is null.
PAPER_COLUMNS = {
    "small": {"feat_mix": "O. + F (d)", "hidden_mix": "O. + H (d)", "none": None},
    "large": {"feat_mix": "Excel + F (d)", "hidden_mix": "Excel + H (d)", "none": None},
}


def read_paper(group: str) -> dict[str, dict]:
    """{dataset: {"feat_mix": value, "hidden_mix": value, "metric": name}} from paper_results/<group>.csv"""
    with open(config.PAPER_RESULTS_DIR / f"{group}.csv", encoding="utf-8", newline="") as file:
        return {row["dataset"]: {"feat_mix": float(row["feat_mix"]), "hidden_mix": float(row["hidden_mix"]),
                                 "metric": row["metric"]}
                for row in csv.DictReader(file)}


def run_score(record: dict, group: str) -> float:
    """test_score_at_best_validation in original units, also for files of older runner versions."""
    if record.get("score_units") == "original":
        return float(record["test_score_at_best_validation"])
    if record.get("test_score_at_best_validation_original_units") is not None:
        return float(record["test_score_at_best_validation_original_units"])
    score = float(record["test_score_at_best_validation"])
    info = json.loads((config.ARTIFACTS_DIR / group / record["dataset"] / "info.json").read_text(encoding="utf-8"))
    std = (info.get("y_info_from_benchmark") or {}).get("std")
    return score * float(std) if info["task_type"] == "regression" and std is not None else score


def compare(group: str, expected_seeds: int = len(config.SEEDS), digits: int = 5) -> dict:
    paper = read_paper(group)
    summary: dict = {
        "title": TITLES[group],
        "metric": "per row: roc_auc = ROC AUC (binary), accuracy (multi-class), neg_rmse = -RMSE in original units "
                  "(regression); higher is better",
        "ours": f"mean over seeds of test_score_at_best_validation ({expected_seeds} seeds expected)",
        "results": {},
    }
    for mix_type in config.MIX_TYPES:
        rows, fewer_seeds = [], {}
        for name in config.GROUPS[group]:
            folder = config.RESULTS_DIR / group / mix_type / name
            scores = []
            for path in sorted(folder.glob("seed_*.json")):
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("status") == "success":
                    if record.get("metric", paper[name]["metric"]) != paper[name]["metric"]:
                        raise ValueError(f"{path}: trained with metric {record['metric']}, "
                                         f"but paper_results/{group}.csv says {paper[name]['metric']}")
                    scores.append(run_score(record, group))
            if not scores:
                continue
            if len(scores) < expected_seeds:
                fewer_seeds[name] = len(scores)
            rows.append({"dataset": name, "paper": paper[name].get(mix_type),
                         "ours": float(f"{sum(scores) / len(scores):.{digits}g}"),
                         "metric": paper[name]["metric"]})
        if rows:
            summary["results"][mix_type] = {
                "paper_column": PAPER_COLUMNS[group][mix_type],
                "n_datasets": len(rows),
                "n_ours_better_or_equal": (
                    sum(row["ours"] >= row["paper"] for row in rows) if PAPER_COLUMNS[group][mix_type] else None),
                "datasets_with_fewer_seeds": fewer_seeds,
                "rows": rows,
            }
    return summary


def write_comparisons(groups: list[str], expected_seeds: int = len(config.SEEDS), digits: int = 5) -> None:
    for group in groups:
        summary = compare(group, expected_seeds, digits)
        output = config.RESULTS_DIR / f"comparison_{group}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{group}: comparison with the paper written to {output}")
        if not summary["results"]:
            print(f"  no results yet under {config.RESULTS_DIR / group}")
        for mix_type, part in summary["results"].items():
            versus = (f"vs paper {part['paper_column']}: ours >= paper on "
                      f"{part['n_ours_better_or_equal']}/{part['n_datasets']} datasets"
                      if part["paper_column"] else f"(no paper column): {part['n_datasets']} datasets")
            print(f"  {mix_type} {versus}"
                  + (f" ({len(part['datasets_with_fewer_seeds'])} with fewer than {expected_seeds} seeds)"
                     if part["datasets_with_fewer_seeds"] else ""))
            width = max(len(row["dataset"]) for row in part["rows"])
            print(f"    {'dataset':<{width}}  {'paper':>12}  {'ours':>12}  metric")
            for row in part["rows"]:
                paper_text = "-" if row["paper"] is None else f"{row['paper']:.6g}"
                print(f"    {row['dataset']:<{width}}  {paper_text:>12}  {row['ours']:>12.6g}  {row['metric']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", choices=["small", "large", "all"], default="all")
    parser.add_argument("--results", default=None, help=f"results folder [{config.RESULTS_DIR}]")
    parser.add_argument("--artifacts", default=None, help=f"datasets folder [{config.ARTIFACTS_DIR}]")
    parser.add_argument("--expected-seeds", type=int, default=len(config.SEEDS))
    parser.add_argument("--digits", type=int, default=5, help="significant digits of our means")
    args = parser.parse_args()
    config.set_dirs(args.artifacts, args.results)
    write_comparisons(["small", "large"] if args.group == "all" else [args.group], args.expected_seeds, args.digits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
