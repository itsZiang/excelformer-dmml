"""Additive study of SPA, IAI and GLU (paper Table 4), scored by the metric instead of rank.

No data augmentation. For every dataset of config.ABLATION_DATASETS, variant of
config.ABLATION_VARIANTS (see ablation_model.py) and seed, one run writes
    results/ablation/<group>/<dataset>/<variant>/seed_<seed>.json
with the same training as train.py (default ExcelFormer settings, patience 32, ...).
Finished runs are skipped, so the same command resumes. At the end the summary is written to
results/ablation/summary.{md,csv,json}: average rank of the variants across datasets (as in
Table 4) with Friedman / Wilcoxon tests, and per dataset mean +- std over seeds, difference to
the baseline and seeds better than the baseline. The main score is the test score at the best
validation epoch (what the paper reports); the best validation score is shown for reference.

    python experiments/ablation.py                                   # all datasets x 5 variants x 5 seeds
    python experiments/ablation.py --group small                     # train only the small datasets
    python experiments/ablation.py --variants baseline glu spa_iai_glu
    python experiments/ablation.py --summarize-only --ablation-dir temp   # only rebuild the summary
    python experiments/ablation.py --datasets boston_corrected --seeds 42 --max-epochs 2 \\
        --max-train-rows 128 --workers 1 --results /tmp/smoke         # quick check on a CPU
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import data_utils  # noqa: E402
import train  # noqa: E402
from ablation_model import build_ablation_model  # noqa: E402

COMPONENTS = ["spa", "iai", "glu"]
IAI_SCOPE_TEXT = {"spa": "W_q, W_k, W_v, W_out of the attention (paper)",
                  "code": "W_q, W_k, W_v and the first feed-forward layer (authors' code)"}


ABLATION_DIR: Path | None = (Path(os.environ["EXCELFORMER_ABLATION_DIR"])  # --ablation-dir
                             if os.environ.get("EXCELFORMER_ABLATION_DIR") else None)


def ablation_dir() -> Path:
    return ABLATION_DIR or config.RESULTS_DIR / config.ABLATION_RESULTS_SUBDIR


def settings_of(record: dict) -> dict:
    """How the components were built; runs from before these settings existed used the authors' code."""
    return {"iai_scope": record.get("iai_scope", "code"), "linear_tokenizer": record.get("linear_tokenizer", False)}


def result_path(group: str, dataset: str, variant: str, seed: int) -> Path:
    return ablation_dir() / group / dataset / variant / f"seed_{seed}.json"


# --------------------------------------------------------------------------- one run
def ablation_run(group: str, dataset_name: str, variant: str, seed: int, max_epochs: int, patience: int,
                 max_train_rows: int | None = None) -> dict[str, Any]:
    """Train one variant with one seed on one dataset (no augmentation), save and return its result."""
    model = None
    head = {"group": group, "dataset": dataset_name, "variant": variant, "seed": seed, "mix_type": "none",
            **config.ABLATION,
            **config.ABLATION_VARIANTS[variant]}
    try:
        train.seed_everything(seed)
        data = data_utils.load_dataset(group, dataset_name)
        if max_train_rows:  # debugging only: a smaller training set
            data.X["train"], data.y["train"] = data.X["train"][:max_train_rows], data.y["train"][:max_train_rows]
        batch_size = config.batch_size(dataset_name, data.n_features_for_batch)
        model = build_ablation_model(variant, data.X["train"].shape[1], data.d_out).to(train.DEVICE)
        result = {"status": "success", **head, "max_train_rows": max_train_rows,
                  "n_parameters": sum(p.numel() for p in model.parameters()),
                  **train.fit(model, data, batch_size, "none", config.TRAINING["beta"], max_epochs, patience)}
    except Exception as error:  # saved, so the run is retried next time
        result = {"status": "failed", **head, "error_type": type(error).__name__, "error": str(error)}
    finally:
        del model
        train.free_memory()

    path = result_path(group, dataset_name, variant, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- many runs
def read_record(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pending_runs(datasets: list[tuple[str, str]], variants: list[str], seeds: list[int],
                 max_train_rows: int | None) -> tuple[list[tuple[str, str, str, int]], int]:
    jobs, done = [], 0
    for group, name in datasets:
        if not (data_utils.dataset_dir(group, name) / "info.json").exists():
            raise FileNotFoundError(f"dataset folder missing: {data_utils.dataset_dir(group, name)}")
        for variant in variants:
            for seed in seeds:
                record = read_record(result_path(group, name, variant, seed))
                if (record and record.get("status") == "success"
                        and record.get("max_train_rows") == max_train_rows
                        and settings_of(record) == config.ABLATION):
                    done += 1
                else:
                    jobs.append((group, name, variant, seed))
    # Largest training sets first, so no long run starts at the very end.
    jobs.sort(key=lambda job: -int(data_utils.read_info(job[0], job[1])["train_size"]))
    return jobs, done


def run_all(jobs: list[tuple[str, str, str, int]], n_workers: int, **kwargs) -> int:
    """Train the jobs; returns the number of failed runs."""
    n_failed, started = 0, time.time()

    def report(index: int, result: dict[str, Any]) -> None:
        nonlocal n_failed
        where = f"{result['group']}/{result['dataset']} {result['variant']} seed {result['seed']}"
        if result["status"] == "success":
            print(f"[{index}/{len(jobs)}] {where}: test {result['test_score_at_best_validation']:.6g} "
                  f"({result['metric']}, best epoch {result['best_epoch']}/{result['epochs']}, "
                  f"{result['seconds']:.0f}s) | elapsed {(time.time() - started) / 60:.1f} min", flush=True)
        else:
            n_failed += 1
            print(f"[{index}/{len(jobs)}] {where}: FAILED {result['error_type']}: {result['error']}", flush=True)

    if n_workers == 1:
        for index, job in enumerate(jobs, 1):
            report(index, ablation_run(*job, **kwargs))
        return n_failed

    threads = max(1, (os.cpu_count() or n_workers) // n_workers)
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[name] = str(threads)  # inherited by the workers
    context = mp.get_context("spawn")  # CUDA cannot be used in forked processes
    with ProcessPoolExecutor(n_workers, mp_context=context, initializer=train._worker_init,
                             initargs=(threads, context.Value("i", 0))) as pool:
        futures = {pool.submit(ablation_run, *job, **kwargs): job for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            group, name, variant, seed = futures[future]
            try:
                result = future.result()
            except Exception as error:  # the worker process died (e.g. out of memory)
                result = {"status": "failed", "group": group, "dataset": name, "variant": variant, "seed": seed,
                          "error_type": type(error).__name__, "error": str(error)}
            report(index, result)
    return n_failed


# --------------------------------------------------------------------------- summary
# Two scores per run:
#   test: test score at the epoch with the best validation score. This is what the paper reports
#         (the authors' 'final'), and the main result here.
#   val:  the best validation score itself. Only for reference: it is the maximum over epochs on
#         the set that picks the epoch, so it is optimistic.
SCORES = {"test": "test_score_at_best_validation", "val": "best_validation_score"}


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, std  # sample std (ddof = 1)


def _ranks(values: list[float], lower_is_better: bool) -> list[float]:
    """Rank 1 = best; ties share the average rank (as in average-rank comparisons)."""
    order = sorted(range(len(values)), key=lambda i: values[i] if lower_is_better else -values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _dataset_table(group: str, name: str, variants: list[str]) -> dict | None:
    """Mean +- std per variant on one dataset, for the test and the validation score."""
    runs: dict[str, dict[int, dict]] = {}
    metric = None
    for variant in variants:
        for path in sorted((ablation_dir() / group / name / variant).glob("seed_*.json")):
            record = read_record(path)
            if record and record.get("status") == "success" and settings_of(record) == config.ABLATION:
                metric = record["metric"]
                runs.setdefault(variant, {})[int(record["seed"])] = record
    if not runs:
        return None
    lower_is_better = metric == "neg_rmse"
    sign = -1.0 if lower_is_better else 1.0  # neg_rmse -> RMSE
    rows = []
    for variant, by_seed in runs.items():
        row = {"variant": variant, **config.ABLATION_VARIANTS[variant], "n_seeds": len(by_seed)}
        for key, field in SCORES.items():
            scores = {seed: sign * float(r[field]) for seed, r in sorted(by_seed.items())}
            mean, std = _mean_std(list(scores.values()))
            row[key] = {"mean": mean, "std": std, "scores": {str(s): x for s, x in scores.items()}}
        rows.append(row)
    base = next((row for row in rows if row["variant"] == "baseline"), None)
    for row in rows:
        for key in SCORES:
            part = row[key]
            part.update(delta_vs_baseline=None, seeds_better_than_baseline=None, better_than_baseline=None)
            if base is None or row is base:
                continue
            mine, theirs = part["scores"], base[key]["scores"]
            common = sorted(set(mine) & set(theirs))
            better = [(mine[s] < theirs[s]) if lower_is_better else (mine[s] > theirs[s]) for s in common]
            part["delta_vs_baseline"] = part["mean"] - base[key]["mean"]
            part["seeds_better_than_baseline"] = f"{sum(better)}/{len(common)}"
            part["better_than_baseline"] = ((part["mean"] < base[key]["mean"]) if lower_is_better
                                            else (part["mean"] > base[key]["mean"]))
    for key in SCORES:  # rank of the variants on this dataset (by the mean over seeds)
        for row, rank in zip(rows, _ranks([row[key]["mean"] for row in rows], lower_is_better)):
            row[key]["rank"] = rank
    return {"group": group, "dataset": name, "task": "regression" if lower_is_better else "binclass",
            "metric": "rmse" if lower_is_better else metric,
            "direction": "lower is better" if lower_is_better else "higher is better", "rows": rows}


def _significance(tables: list[dict], variants: list[str], key: str) -> dict:
    """Across datasets: Friedman test over all variants, Wilcoxon signed-rank of each variant vs. the
    baseline on the relative improvement of the mean (scale-free, positive = better)."""
    try:
        from scipy.stats import friedmanchisquare, wilcoxon
    except ImportError:
        return {"note": "scipy not installed, no tests"}
    means = [{row["variant"]: row[key]["mean"] for row in t["rows"]} for t in tables]
    result: dict = {"friedman_p": None, "wilcoxon_p_vs_baseline": {}}
    if len(variants) >= 3 and len(tables) >= 2:
        try:
            result["friedman_p"] = float(friedmanchisquare(*[[m[v] for m in means] for v in variants]).pvalue)
        except ValueError:
            pass
    if "baseline" in variants:
        for variant in variants:
            if variant == "baseline":
                continue
            gains = []
            for table, m in zip(tables, means):
                gain = (m[variant] - m["baseline"]) / abs(m["baseline"])
                gains.append(-gain if table["task"] == "regression" else gain)
            try:
                p = float(wilcoxon(gains).pvalue) if any(g != 0 for g in gains) else 1.0
            except ValueError:
                p = None
            result["wilcoxon_p_vs_baseline"][variant] = p
    return result


def summarize(datasets: list[tuple[str, str]], variants: list[str]) -> dict:
    """Per-dataset tables, average rank of the variants across datasets (paper Table 4) and tests."""
    order = [v for v in config.ABLATION_VARIANTS if v in variants]
    tables = [t for t in (_dataset_table(g, n, order) for g, n in datasets) if t]
    return rank_tables(tables, order)


def rank_tables(tables: list[dict], order: list[str]) -> dict:
    """Average rank and tests from per-dataset tables (as in summary.json["datasets"])."""
    summary: dict = {"variants": order, "settings": dict(config.ABLATION), "datasets": tables, "ranking": {}}
    complete = [t for t in tables if {row["variant"] for row in t["rows"]} == set(order)]
    summary["datasets_in_ranking"] = [t["dataset"] for t in complete]
    summary["datasets_missing_variants"] = [t["dataset"] for t in tables if t not in complete]
    subsets = {"all": complete}
    for field, value in [("group", "small"), ("group", "large"), ("task", "binclass"), ("task", "regression")]:
        subsets[value] = [t for t in complete if t[field] == value]
    for key in SCORES:
        ranking = {}
        for subset_name, subset in subsets.items():
            if not subset:
                continue
            per_variant = {}
            for variant in order:
                ranks = [row[key]["rank"] for t in subset for row in t["rows"] if row["variant"] == variant]
                mean, std = _mean_std(ranks)
                wins = [row[key]["better_than_baseline"] for t in subset for row in t["rows"]
                        if row["variant"] == variant and row[key]["better_than_baseline"] is not None]
                per_variant[variant] = {"rank_mean": mean, "rank_std": std,
                                        "better_than_baseline": f"{sum(wins)}/{len(wins)}" if wins else None}
            ranking[subset_name] = {"n_datasets": len(subset), "variants": per_variant}
        ranking["tests"] = _significance(complete, order, key) if complete else {}
        summary["ranking"][key] = ranking
    return summary


def _fmt(value: float | None, metric: str, signed: bool = False) -> str:
    if value is None:
        return "-"
    if metric == "rmse":
        return f"{value:+.4g}" if signed else f"{value:.4g}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _fmt_p(p: float | None) -> str:
    return "-" if p is None else f"{p:.3f}"


def to_markdown(summary: dict) -> str:
    mark = {True: "✓", False: "✗", None: "-"}
    order = summary["variants"]
    lines = ["# Ablation (paper Table 4): SPA / IAI / GLU, no data augmentation", "",
             "**test** = test score at the epoch with the best validation score (what the paper reports, the "
             "main result). **val** = best validation score, for reference only (optimistic: it is the maximum "
             "over epochs on the set that picks the epoch). Mean ± std (sample std) over seeds.", "",
             f"Settings: IAI on {IAI_SCOPE_TEXT[summary['settings']['iai_scope']]}; without GLU the tokenizer is "
             f"{'linear (x·W + b)' if summary['settings']['linear_tokenizer'] else 'still the GLU embedding'}.", ""]
    for key, title in [("test", "test"), ("val", "val, reference only")]:
        ranking = summary["ranking"].get(key)
        if not ranking or "all" not in ranking:
            continue
        subsets = [s for s in ["all", "small", "large", "binclass", "regression"] if s in ranking]
        lines += [f"## Average rank of the variants ({title}; 1 = best, lower is better)", "",
                  "Rank of the variants on each dataset by the mean over seeds, then averaged over datasets "
                  "(± std over datasets), as in Table 4. Columns: dataset subsets (number of datasets).", "",
                  "| variant | SPA | IAI | GLU | " + " | ".join(f"{s} ({ranking[s]['n_datasets']})" for s in subsets)
                  + " | better than baseline (all) | Wilcoxon p vs baseline |",
                  "|---|:-:|:-:|:-:|" + "---|" * len(subsets) + ":-:|:-:|"]
        tests = ranking.get("tests", {})
        for variant in order:
            flags = " | ".join("✓" if config.ABLATION_VARIANTS[variant][c] else "" for c in COMPONENTS)
            cells = " | ".join(f"{ranking[s]['variants'][variant]['rank_mean']:.2f} ± "
                               f"{ranking[s]['variants'][variant]['rank_std']:.2f}" for s in subsets)
            wins = ranking["all"]["variants"][variant]["better_than_baseline"] or "-"
            p = tests.get("wilcoxon_p_vs_baseline", {}).get(variant)
            lines.append(f"| {variant} | {flags} | {cells} | {wins} | {_fmt_p(p)} |")
        lines += ["", f"Friedman test over all variants: p = {_fmt_p(tests.get('friedman_p'))}. "
                  "Wilcoxon signed-rank over datasets on the relative improvement of the mean vs. the baseline. "
                  "p < 0.05 means the difference is unlikely to be noise.", ""]
    if summary["datasets_missing_variants"]:
        lines += [f"Not in the ranking (some variants missing): {', '.join(summary['datasets_missing_variants'])}", ""]

    lines += ["## Per dataset", "",
              "Δ = mean − baseline mean. 'seeds >' = seeds (same seed) where the variant beats the baseline.", ""]
    for part in summary["datasets"]:
        metric = part["metric"]
        lines += [f"### {part['dataset']} ({part['group']}, {metric.upper()}, {part['direction']})", "",
                  "| variant | SPA | IAI | GLU | test mean ± std | Δ vs baseline | seeds > | better | rank "
                  "| val mean ± std | val rank |",
                  "|---|:-:|:-:|:-:|---|---|:-:|:-:|:-:|---|:-:|"]
        for row in part["rows"]:
            t, v = row["test"], row["val"]
            flags = " | ".join("✓" if row[c] else "" for c in COMPONENTS)
            lines.append(
                f"| {row['variant']} | {flags} | {_fmt(t['mean'], metric)} ± {_fmt(t['std'], metric)} "
                f"(n={row['n_seeds']}) | {_fmt(t['delta_vs_baseline'], metric, True)} | "
                f"{t['seeds_better_than_baseline'] or '-'} | {mark[t['better_than_baseline']]} | {t['rank']:g} | "
                f"{_fmt(v['mean'], metric)} ± {_fmt(v['std'], metric)} | {v['rank']:g} |")
        lines.append("")
    return "\n".join(lines)


def write_summary(datasets: list[tuple[str, str]], variants: list[str]) -> None:
    summary = summarize(datasets, variants)
    out = ablation_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "dataset", "task", "metric", "variant", *COMPONENTS, "n_seeds",
                         "test_mean", "test_std", "test_delta_vs_baseline", "test_seeds_better_than_baseline",
                         "test_rank", "val_mean", "val_std", "val_rank"])
        for part in summary["datasets"]:
            for row in part["rows"]:
                t, v = row["test"], row["val"]
                writer.writerow([part["group"], part["dataset"], part["task"], part["metric"], row["variant"],
                                 *(int(row[c]) for c in COMPONENTS), row["n_seeds"],
                                 t["mean"], t["std"], t["delta_vs_baseline"], t["seeds_better_than_baseline"],
                                 t["rank"], v["mean"], v["std"], v["rank"]])
    markdown = to_markdown(summary)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"summary written to {out / 'summary.md'} (+ .csv, .json)")


# --------------------------------------------------------------------------- CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=list(config.ABLATION_VARIANTS),
                        default=config.ABLATION_DEFAULT_VARIANTS)
    parser.add_argument("--group", choices=["small", "large", "all"], default="all",
                        help="train only these datasets of config.ABLATION_DATASETS (the summary uses all)")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="train only these datasets of config.ABLATION_DATASETS (folder names)")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    parser.add_argument("--workers", default="auto", help="runs trained at the same time; 'auto' or a number")
    parser.add_argument("--max-epochs", type=int, default=config.TRAINING["max_epochs"])
    parser.add_argument("--patience", type=int, default=config.TRAINING["patience"])
    parser.add_argument("--max-train-rows", type=int, default=None,
                        help="debugging only: train on the first N training rows")
    parser.add_argument("--artifacts", default=None, help=f"datasets folder [{config.ARTIFACTS_DIR}]")
    parser.add_argument("--results", default=None, help=f"results folder, ablation/ goes inside [{config.RESULTS_DIR}]")
    parser.add_argument("--cache", default=None, help=f"mutual-information cache [{config.CACHE_DIR}]")
    parser.add_argument("--ablation-dir", default=None,
                        help="folder of the ablation runs and summary [<results>/ablation]")
    parser.add_argument("--summarize-only", action="store_true", help="do not train, only write the summary")
    return parser.parse_args()


def main() -> int:
    global ABLATION_DIR
    args = parse_args()
    config.set_dirs(args.artifacts, args.results, args.cache)
    if args.ablation_dir:
        ABLATION_DIR = Path(args.ablation_dir).expanduser().resolve()
    datasets = config.ABLATION_DATASETS
    if args.datasets:
        unknown = sorted(set(args.datasets) - {name for _, name in datasets})
        if unknown:
            print(f"ERROR: not in config.ABLATION_DATASETS: {', '.join(unknown)}")
            return 2
    to_train = [(g, n) for g, n in datasets
                if (args.group == "all" or g == args.group) and (not args.datasets or n in args.datasets)]

    n_failed = 0
    if not args.summarize_only:
        if args.ablation_dir:  # the workers are separate processes: pass the folder on
            os.environ["EXCELFORMER_ABLATION_DIR"] = str(ABLATION_DIR)
        jobs, done = pending_runs(to_train, args.variants, args.seeds, args.max_train_rows)
        n_workers = train.default_workers() if args.workers == "auto" else max(1, int(args.workers))
        n_workers = min(n_workers, max(1, len(jobs)))
        print(f"datasets {', '.join(n for _, n in to_train)} | variants {', '.join(args.variants)} | "
              f"seeds {args.seeds}")
        print(f"{done} runs already finished, {len(jobs)} to train with {n_workers} worker(s) on {train.DEVICE}"
              f"{f' x{torch.cuda.device_count()} GPUs' if torch.cuda.device_count() > 1 else ''}")
        print(f"results: {ablation_dir()}", flush=True)
        if jobs:
            n_failed = run_all(jobs, n_workers, max_epochs=args.max_epochs, patience=args.patience,
                               max_train_rows=args.max_train_rows)
        if n_failed:
            print(f"{n_failed} run(s) failed (see 'error' in their seed_*.json); run the same command to retry.")

    write_summary(datasets, args.variants)  # every dataset that has results
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
