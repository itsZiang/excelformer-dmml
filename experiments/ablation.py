"""Additive study of SPA, IAI and GLU (paper Table 4), scored by the metric instead of rank.

No data augmentation. For every dataset of config.ABLATION_DATASETS, variant of
config.ABLATION_VARIANTS (see ablation_model.py) and seed, one run writes
    results/ablation/<group>/<dataset>/<variant>/seed_<seed>.json
with the same training as train.py (default ExcelFormer settings, patience 32, ...).
Finished runs are skipped, so the same command resumes. At the end the summary
(mean +- std over seeds, difference to the baseline, seeds better than the baseline) is written
to results/ablation/summary.{md,csv,json}.

    python experiments/ablation.py                                   # 4 datasets x 5 variants x 5 seeds
    python experiments/ablation.py --variants baseline glu spa_iai_glu
    python experiments/ablation.py --summarize-only                  # only rebuild the summary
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


def ablation_dir() -> Path:
    return config.RESULTS_DIR / "ablation"


def result_path(group: str, dataset: str, variant: str, seed: int) -> Path:
    return ablation_dir() / group / dataset / variant / f"seed_{seed}.json"


# --------------------------------------------------------------------------- one run
def ablation_run(group: str, dataset_name: str, variant: str, seed: int, max_epochs: int, patience: int,
                 max_train_rows: int | None = None) -> dict[str, Any]:
    """Train one variant with one seed on one dataset (no augmentation), save and return its result."""
    model = None
    head = {"group": group, "dataset": dataset_name, "variant": variant, "seed": seed, "mix_type": "none",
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
                        and record.get("max_train_rows") == max_train_rows):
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
def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, std  # sample std (ddof = 1)


def summarize(datasets: list[tuple[str, str]], variants: list[str]) -> dict:
    """Per dataset: mean +- std of the test score at the best validation epoch, per variant,
    and the comparison with the baseline (difference of means, seeds better than the baseline).
    Regression is reported as RMSE (original units, lower is better), classification as AUC /
    accuracy (higher is better)."""
    order = [v for v in config.ABLATION_VARIANTS if v in variants]
    summary: dict = {"datasets": [], "trend": {}}
    for group, name in datasets:
        per_variant: dict[str, dict[int, float]] = {}
        metric = None
        for variant in order:
            scores = {}
            for path in sorted((ablation_dir() / group / name / variant).glob("seed_*.json")):
                record = read_record(path)
                if record and record.get("status") == "success":
                    metric = record["metric"]
                    scores[int(record["seed"])] = float(record["test_score_at_best_validation"])
            if scores:
                per_variant[variant] = scores
        if not per_variant:
            continue
        lower_is_better = metric == "neg_rmse"
        sign = -1.0 if lower_is_better else 1.0  # neg_rmse -> RMSE
        reported = {v: {s: sign * x for s, x in scores.items()} for v, scores in per_variant.items()}
        base = reported.get("baseline")
        rows = []
        for variant, scores in reported.items():
            mean, std = _mean_std(list(scores.values()))
            row = {"variant": variant, **config.ABLATION_VARIANTS[variant], "n_seeds": len(scores),
                   "mean": mean, "std": std, "scores": {str(s): x for s, x in sorted(scores.items())},
                   "delta_vs_baseline": None, "seeds_better_than_baseline": None, "better_than_baseline": None}
            if base and variant != "baseline":
                base_mean, _ = _mean_std(list(base.values()))
                common = sorted(set(scores) & set(base))
                better = [(scores[s] < base[s]) if lower_is_better else (scores[s] > base[s]) for s in common]
                row["delta_vs_baseline"] = mean - base_mean
                row["seeds_better_than_baseline"] = f"{sum(better)}/{len(common)}"
                row["better_than_baseline"] = (mean < base_mean) if lower_is_better else (mean > base_mean)
            rows.append(row)
        summary["datasets"].append({
            "group": group, "dataset": name,
            "metric": "rmse" if lower_is_better else metric,
            "direction": "lower is better" if lower_is_better else "higher is better",
            "rows": rows,
        })
    for variant in order:
        if variant == "baseline":
            continue
        flags = [row["better_than_baseline"] for part in summary["datasets"] for row in part["rows"]
                 if row["variant"] == variant and row["better_than_baseline"] is not None]
        if flags:
            summary["trend"][variant] = {"better_than_baseline": sum(flags), "datasets": len(flags)}
    return summary


def _fmt(value: float | None, metric: str, signed: bool = False) -> str:
    if value is None:
        return "-"
    if metric == "rmse":
        text = f"{value:+.4g}" if signed else f"{value:.4g}"
    else:
        text = f"{value:+.4f}" if signed else f"{value:.4f}"
    return text


def to_markdown(summary: dict) -> str:
    mark = {True: "✓", False: "✗"}
    lines = ["# Ablation (paper Table 4): SPA / IAI / GLU, no data augmentation", "",
             "Test score at the epoch with the best validation score, mean ± std (sample std) over seeds. "
             "Δ = mean − baseline mean. 'seeds >' = seeds (same seed) where the variant beats the baseline.", ""]
    for part in summary["datasets"]:
        metric = part["metric"]
        lines += [f"## {part['dataset']} ({part['group']}, {metric.upper()}, {part['direction']})", "",
                  "| variant | SPA | IAI | GLU | mean ± std | Δ vs baseline | seeds > baseline | better |",
                  "|---|:-:|:-:|:-:|---|---|:-:|:-:|"]
        for row in part["rows"]:
            flags = " | ".join("✓" if row[c] else "" for c in COMPONENTS)
            seeds = row["seeds_better_than_baseline"] or "-"
            better = "-" if row["better_than_baseline"] is None else mark[row["better_than_baseline"]]
            lines.append(f"| {row['variant']} | {flags} | {_fmt(row['mean'], metric)} ± {_fmt(row['std'], metric)}"
                         f" (n={row['n_seeds']}) | {_fmt(row['delta_vs_baseline'], metric, True)} | {seeds} | {better} |")
        lines.append("")
    if summary["trend"]:
        lines += ["## Trend: datasets where the variant beats the baseline", "",
                  "| variant | better than baseline |", "|---|:-:|"]
        for variant, part in summary["trend"].items():
            lines.append(f"| {variant} | {part['better_than_baseline']}/{part['datasets']} |")
        lines.append("")
    return "\n".join(lines)


def write_summary(datasets: list[tuple[str, str]], variants: list[str]) -> None:
    summary = summarize(datasets, variants)
    out = ablation_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "dataset", "metric", "variant", *COMPONENTS, "n_seeds", "mean", "std",
                         "delta_vs_baseline", "seeds_better_than_baseline", "better_than_baseline"])
        for part in summary["datasets"]:
            for row in part["rows"]:
                writer.writerow([part["group"], part["dataset"], part["metric"], row["variant"],
                                 *(int(row[c]) for c in COMPONENTS), row["n_seeds"], row["mean"], row["std"],
                                 row["delta_vs_baseline"], row["seeds_better_than_baseline"],
                                 row["better_than_baseline"]])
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
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="only these datasets of config.ABLATION_DATASETS (folder names)")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    parser.add_argument("--workers", default="auto", help="runs trained at the same time; 'auto' or a number")
    parser.add_argument("--max-epochs", type=int, default=config.TRAINING["max_epochs"])
    parser.add_argument("--patience", type=int, default=config.TRAINING["patience"])
    parser.add_argument("--max-train-rows", type=int, default=None,
                        help="debugging only: train on the first N training rows")
    parser.add_argument("--artifacts", default=None, help=f"datasets folder [{config.ARTIFACTS_DIR}]")
    parser.add_argument("--results", default=None, help=f"results folder, ablation/ goes inside [{config.RESULTS_DIR}]")
    parser.add_argument("--cache", default=None, help=f"mutual-information cache [{config.CACHE_DIR}]")
    parser.add_argument("--summarize-only", action="store_true", help="do not train, only write the summary")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config.set_dirs(args.artifacts, args.results, args.cache)
    datasets = config.ABLATION_DATASETS
    if args.datasets:
        unknown = sorted(set(args.datasets) - {name for _, name in datasets})
        if unknown:
            print(f"ERROR: not in config.ABLATION_DATASETS: {', '.join(unknown)}")
            return 2
        datasets = [(g, n) for g, n in datasets if n in args.datasets]

    n_failed = 0
    if not args.summarize_only:
        jobs, done = pending_runs(datasets, args.variants, args.seeds, args.max_train_rows)
        n_workers = train.default_workers() if args.workers == "auto" else max(1, int(args.workers))
        n_workers = min(n_workers, max(1, len(jobs)))
        print(f"datasets {', '.join(n for _, n in datasets)} | variants {', '.join(args.variants)} | "
              f"seeds {args.seeds}")
        print(f"{done} runs already finished, {len(jobs)} to train with {n_workers} worker(s) on {train.DEVICE}"
              f"{f' x{torch.cuda.device_count()} GPUs' if torch.cuda.device_count() > 1 else ''}")
        print(f"results: {ablation_dir()}", flush=True)
        if jobs:
            n_failed = run_all(jobs, n_workers, max_epochs=args.max_epochs, patience=args.patience,
                               max_train_rows=args.max_train_rows)
        if n_failed:
            print(f"{n_failed} run(s) failed (see 'error' in their seed_*.json); run the same command to retry.")

    write_summary(datasets, args.variants)
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
