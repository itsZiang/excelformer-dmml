"""Compare small improvements of ExcelFormer (improvements.py) with the original, by metric.

The reference is the original ExcelFormer with its default settings and Hid-Mix, the paper's best
untuned setting. Every other config changes one thing (or several, "combined"). For every config,
dataset and seed one run writes
    results/improve/<config>/<group>/<dataset>/seed_<seed>.json
Finished runs are skipped, so the same command resumes. Then the summary compares each config with
the original on every dataset: mean +- std over seeds of the test score at the best validation
epoch (AUC / accuracy, higher is better; RMSE in original units, lower is better), the difference,
seeds better, and over all datasets the number improved, the mean relative improvement and a
Wilcoxon signed-rank test. Written to results/improve/summary.{md,csv,json}.

    python experiments/improve.py                                    # 32 small datasets, 4 improvements
    python experiments/improve.py --configs original periodic --datasets bodyfat
    python experiments/improve.py --summarize-only
    python experiments/improve.py --datasets bodyfat --seeds 42 --max-epochs 2 --max-train-rows 64 \\
        --workers 1 --results /tmp/smoke                             # quick check on a CPU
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
import improvements  # noqa: E402
import train  # noqa: E402

TOPK = 5  # every run also records the top-k checkpoint ensemble (no extra training)
BASE = {"mix_type": "hidden_mix", "tokenizer": "glu", "periodic_sigma": 0.1, "ema_decay": 0.0,
        "min_steps": 1, "c_mixup_bandwidth": 0.0, "cat_encoding": "catboost",
        "weight_soup": 0, "hl_gauss_bins": 0, "sam_rho": 0.0,
        "mix_teacher": ""}
TOPK_SCORE = "test_score_topk_ensemble"
CONFIGS: dict[str, dict] = {
    # name: training settings, or {"same_runs_as": other config} for a different score of the same runs;
    # "tasks" limits a config to some task types (the others would be identical to the original)
    "original":     dict(BASE),                                      # ExcelFormer + Hid-Mix, default
    # round 1
    "periodic":     {**BASE, "tokenizer": "periodic"},               # 1. periodic tokenizer
    "feat_hid_mix": {**BASE, "mix_type": "feat_hid_mix"},            # 2. Feat-Mix or Hid-Mix per batch
    "ema":          {**BASE, "ema_decay": 0.9},                      # 3. EMA of the weights
    "topk":         {"same_runs_as": "original", "score": TOPK_SCORE},  # 4. top-5 checkpoint ensemble
    "combined":     {**BASE, "tokenizer": "periodic", "mix_type": "feat_hid_mix", "ema_decay": 0.9,
                     "score": TOPK_SCORE},
    # round 2
    "more_steps":   {**BASE, "min_steps": 4},                        # 5. >= 4 optimizer steps per epoch
    "hybrid":       {**BASE, "tokenizer": "hybrid"},                 # 6. GLU + shared periodic tokenizer
    "c_mixup":      {**BASE, "c_mixup_bandwidth": 0.5, "tasks": ["regression"]},  # 7. C-Mixup
    "more_steps+topk": {"same_runs_as": "more_steps", "score": TOPK_SCORE},
    "hybrid+topk":     {"same_runs_as": "hybrid", "score": TOPK_SCORE},
    "c_mixup+topk":    {"same_runs_as": "c_mixup", "score": TOPK_SCORE},
    # round 3: no target leakage in the categorical encoding (only datasets with categorical features)
    "cat_oof":      {**BASE, "cat_encoding": "catboost_oof", "needs_categorical": True},
    "cat_oof+topk": {"same_runs_as": "cat_oof", "score": TOPK_SCORE},
    # round 4: weight soups of the top-5 epochs. "soup_runs" trains exactly like the original (a rerun)
    # and also records the soups, so the four scores below come from the same runs
    "soup_runs":     {**BASE, "weight_soup": TOPK},
    "uniform_soup":  {"same_runs_as": "soup_runs", "score": "test_score_uniform_soup"},
    "greedy_soup":   {"same_runs_as": "soup_runs", "score": "test_score_greedy_soup"},
    "soup_runs+topk": {"same_runs_as": "soup_runs", "score": TOPK_SCORE},
    # round 5: piecewise-linear encoding (authors' TODO) and HL-Gauss loss (regression only)
    "ple":            {**BASE, "tokenizer": "ple"},
    "hl_gauss":       {**BASE, "hl_gauss_bins": 51, "tasks": ["regression"]},
    "ple+topk":       {"same_runs_as": "ple", "score": TOPK_SCORE},
    "hl_gauss+topk":  {"same_runs_as": "hl_gauss", "score": TOPK_SCORE},
    # round 6: SAM; selection by validation loss. Every run records the latter; "rerun" trains exactly
    # like the original (classification only: for regression both selections pick the same epoch)
    "sam":            {**BASE, "sam_rho": 0.05},
    "sam+topk":       {"same_runs_as": "sam", "score": TOPK_SCORE},
    "rerun":          {**BASE, "tasks": ["binclass", "multiclass"]},
    "val_loss_select": {"same_runs_as": "rerun", "score": "test_score_at_best_val_loss"},
    # round 7: GBDT teacher labels for Feat-Mix samples; feat_mix is the paper's Feat-Mix (reference)
    "feat_mix":           {**BASE, "mix_type": "feat_mix"},
    "fm_teacher":         {**BASE, "mix_type": "feat_mix", "mix_teacher": "label"},
    "fm_teacher_res":     {**BASE, "mix_type": "feat_mix", "mix_teacher": "residual"},
    "feat_mix+topk":       {"same_runs_as": "feat_mix", "score": TOPK_SCORE},
    "fm_teacher+topk":     {"same_runs_as": "fm_teacher", "score": TOPK_SCORE},
    "fm_teacher_res+topk": {"same_runs_as": "fm_teacher_res", "score": TOPK_SCORE},
    # 5 + 6 + 7 + top-k; run it once the single ones are known
    "round2":       {**BASE, "min_steps": 4, "tokenizer": "hybrid", "c_mixup_bandwidth": 0.5,
                     "score": TOPK_SCORE},
}
DEFAULT_CONFIGS = ["original", "topk", "feat_mix", "fm_teacher", "fm_teacher_res",
                   "feat_mix+topk", "fm_teacher+topk", "fm_teacher_res+topk"]
DESCRIPTIONS = {
    "original": "ExcelFormer + Hid-Mix, default settings (reference)",
    "periodic": "periodic tokenizer (PLR embeddings, sigma 0.1, 48 frequencies) instead of the GLU tokenizer",
    "feat_hid_mix": "Feat-Mix or Hid-Mix chosen at random for every batch",
    "ema": "EMA of the weights (decay 0.9, per epoch) evaluated and reported",
    "topk": f"average prediction of the {TOPK} best-validation epochs (same runs as original)",
    "combined": "periodic + feat_hid_mix + ema + top-k ensemble",
    "more_steps": "batch size capped so every epoch has >= 4 optimizer steps",
    "hybrid": "GLU tokenizer + periodic branch with one linear layer shared by all features",
    "c_mixup": "C-Mixup: Hid-Mix partners drawn by label distance (bandwidth 0.5 std), regression only",
    "more_steps+topk": f"more_steps, scored by the top-{TOPK} ensemble",
    "hybrid+topk": f"hybrid, scored by the top-{TOPK} ensemble",
    "c_mixup+topk": f"c_mixup, scored by the top-{TOPK} ensemble",
    "round2": f"more_steps + hybrid + c_mixup, scored by the top-{TOPK} ensemble",
    "cat_oof": "categorical features target-encoded out-of-fold on train (no own-label leakage)",
    "cat_oof+topk": f"cat_oof, scored by the top-{TOPK} ensemble",
    "soup_runs": "rerun of the original (same settings), single best epoch: shows run-to-run noise",
    "uniform_soup": f"one model: weights averaged over the {TOPK} best-validation epochs (soup_runs)",
    "greedy_soup": f"one model: greedy soup of the {TOPK} best-validation epochs, kept only if val does not drop",
    "soup_runs+topk": f"top-{TOPK} output ensemble of soup_runs (5 forward passes)",
    "ple": "GLU tokens + zero-initialized piecewise-linear encoding (quantile bins, <= 48 per feature)",
    "hl_gauss": "HL-Gauss loss: regression as classification over 51 bins, prediction = expected value",
    "ple+topk": f"ple, scored by the top-{TOPK} ensemble",
    "hl_gauss+topk": f"hl_gauss, scored by the top-{TOPK} ensemble",
    "sam": "SAM around AdamW (rho 0.05), same Hid-Mix and dropout draws in both passes",
    "sam+topk": f"sam, scored by the top-{TOPK} ensemble",
    "rerun": "rerun of the original on the classification datasets (records the validation loss)",
    "val_loss_select": "test score at the epoch with the lowest validation cross-entropy instead of best AUC",
    "feat_mix": "the paper's Feat-Mix instead of Hid-Mix (reference for the teacher configs)",
    "fm_teacher": "Feat-Mix, mixed samples labelled by a GBDT teacher (HistGradientBoosting, defaults)",
    "fm_teacher_res": "Feat-Mix, linear label + the teacher's non-linear correction T(x~) - interpolated T",
    "feat_mix+topk": f"feat_mix, scored by the top-{TOPK} ensemble",
    "fm_teacher+topk": f"fm_teacher, scored by the top-{TOPK} ensemble",
    "fm_teacher_res+topk": f"fm_teacher_res, scored by the top-{TOPK} ensemble",
}
REFERENCE = "original"


def improve_dir() -> Path:
    return config.RESULTS_DIR / "improve"


def training_config(name: str) -> str:
    """The config whose runs hold the score of this config."""
    return CONFIGS[name].get("same_runs_as", name)


def score_field(name: str) -> str:
    return CONFIGS[name].get("score", "test_score_at_best_validation")


def runs_on(name: str, group: str, dataset: str) -> bool:
    settings, info = CONFIGS[training_config(name)], data_utils.read_info(group, dataset)
    if settings.get("needs_categorical") and not info.get("n_cat_features"):
        return False
    return settings.get("tasks") is None or info["task_type"] in settings["tasks"]


def result_path(name: str, group: str, dataset: str, seed: int) -> Path:
    return improve_dir() / name / group / dataset / f"seed_{seed}.json"


# --------------------------------------------------------------------------- one run
def improve_run(name: str, group: str, dataset_name: str, seed: int, max_epochs: int, patience: int,
                max_train_rows: int | None = None) -> dict[str, Any]:
    settings = {**BASE, **{k: v for k, v in CONFIGS[name].items() if k not in ("score", "tasks", "needs_categorical")}}
    model = None
    head = {"config": name, "group": group, "dataset": dataset_name, "seed": seed, **settings}
    try:
        train.seed_everything(seed)
        data = data_utils.load_dataset(group, dataset_name, cat_encoding=settings["cat_encoding"])
        if max_train_rows:  # debugging only: a smaller training set
            data.X["train"], data.y["train"] = data.X["train"][:max_train_rows], data.y["train"][:max_train_rows]
        batch_size = improvements.capped_batch_size(config.batch_size(dataset_name, data.n_features_for_batch),
                                                    len(data.X["train"]), settings["min_steps"])
        hl_bins = settings["hl_gauss_bins"] if data.dataset.is_regression else 0
        model = improvements.build_model(
            data.X["train"].shape[1], hl_bins or data.d_out, tokenizer=settings["tokenizer"],
            periodic_sigma=settings["periodic_sigma"],
            bins=improvements.compute_bins(data.X["train"]) if settings["tokenizer"] == "ple" else None,
        ).to(train.DEVICE)
        result = {"status": "success", **head, "max_train_rows": max_train_rows,
                  "n_parameters": sum(p.numel() for p in model.parameters()),
                  **train.fit(model, data, batch_size, settings["mix_type"], config.TRAINING["beta"],
                              max_epochs, patience, ema_decay=settings["ema_decay"], topk=TOPK,
                              c_mixup_bandwidth=settings["c_mixup_bandwidth"],
                              weight_soup=settings["weight_soup"], hl_gauss_bins=hl_bins,
                              sam_rho=settings["sam_rho"], mix_teacher=settings["mix_teacher"])}
    except Exception as error:  # saved, so the run is retried next time
        result = {"status": "failed", **head, "error_type": type(error).__name__, "error": str(error)}
    finally:
        del model
        train.free_memory()

    path = result_path(name, group, dataset_name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- many runs
def read_record(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pending_runs(names: list[str], datasets: list[tuple[str, str]], seeds: list[int],
                 max_train_rows: int | None) -> tuple[list[tuple[str, str, str, int]], int]:
    jobs, done = [], 0
    to_train = sorted({training_config(n) for n in names}, key=list(CONFIGS).index)
    for group, dataset in datasets:
        if not (data_utils.dataset_dir(group, dataset) / "info.json").exists():
            raise FileNotFoundError(f"dataset folder missing: {data_utils.dataset_dir(group, dataset)}")
        for name in to_train:
            if not runs_on(name, group, dataset):
                continue
            for seed in seeds:
                record = read_record(result_path(name, group, dataset, seed))
                if record and record.get("status") == "success" and record.get("max_train_rows") == max_train_rows:
                    done += 1
                else:
                    jobs.append((name, group, dataset, seed))
    jobs.sort(key=lambda job: -int(data_utils.read_info(job[1], job[2])["train_size"]))
    return jobs, done


def run_all(jobs: list[tuple[str, str, str, int]], n_workers: int, **kwargs) -> int:
    n_failed, started = 0, time.time()

    def report(index: int, result: dict[str, Any]) -> None:
        nonlocal n_failed
        where = f"{result['config']} {result['group']}/{result['dataset']} seed {result['seed']}"
        if result["status"] == "success":
            print(f"[{index}/{len(jobs)}] {where}: test {result['test_score_at_best_validation']:.6g} "
                  f"(top-{TOPK} {result.get('test_score_topk_ensemble', float('nan')):.6g}, {result['metric']}, "
                  f"best epoch {result['best_epoch']}/{result['epochs']}, {result['seconds']:.0f}s) | "
                  f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)
        else:
            n_failed += 1
            print(f"[{index}/{len(jobs)}] {where}: FAILED {result['error_type']}: {result['error']}", flush=True)

    if n_workers == 1:
        for index, job in enumerate(jobs, 1):
            report(index, improve_run(*job, **kwargs))
        return n_failed

    threads = max(1, (os.cpu_count() or n_workers) // n_workers)
    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[var] = str(threads)
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(n_workers, mp_context=context, initializer=train._worker_init,
                             initargs=(threads, context.Value("i", 0))) as pool:
        futures = {pool.submit(improve_run, *job, **kwargs): job for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            name, group, dataset, seed = futures[future]
            try:
                result = future.result()
            except Exception as error:  # the worker process died
                result = {"status": "failed", "config": name, "group": group, "dataset": dataset, "seed": seed,
                          "error_type": type(error).__name__, "error": str(error)}
            report(index, result)
    return n_failed


# --------------------------------------------------------------------------- summary
def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, std


def load_scores(name: str, group: str, dataset: str) -> tuple[str | None, dict[int, float]]:
    """(metric, {seed: score}) with RMSE positive for regression."""
    metric, scores = None, {}
    folder = improve_dir() / training_config(name) / group / dataset
    for path in sorted(folder.glob("seed_*.json")):
        record = read_record(path)
        if record and record.get("status") == "success" and record.get(score_field(name)) is not None:
            metric = record["metric"]
            value = float(record[score_field(name)])
            scores[int(record["seed"])] = -value if metric == "neg_rmse" else value
    return metric, scores


def summarize(names: list[str], datasets: list[tuple[str, str]]) -> dict:
    summary: dict = {"reference": REFERENCE, "configs": {}}
    reference = {(g, d): load_scores(REFERENCE, g, d) for g, d in datasets}
    for name in names:
        if name == REFERENCE:
            continue
        rows = []
        for group, dataset in datasets:
            metric, base = reference[(group, dataset)]
            _, mine = load_scores(name, group, dataset)
            if not base or not mine:
                continue
            lower = metric == "neg_rmse"
            base_mean, base_std = _mean_std(list(base.values()))
            mean, std = _mean_std(list(mine.values()))
            common = sorted(set(base) & set(mine))
            better = [(mine[s] < base[s]) if lower else (mine[s] > base[s]) for s in common]
            gain = ((base_mean - mean) if lower else (mean - base_mean)) / abs(base_mean) if base_mean else 0.0
            rows.append({"group": group, "dataset": dataset, "metric": "rmse" if lower else metric,
                         "lower_is_better": lower, "n_seeds": len(mine),
                         "reference_mean": base_mean, "reference_std": base_std, "mean": mean, "std": std,
                         "delta": mean - base_mean, "relative_improvement": gain,
                         "seeds_better": f"{sum(better)}/{len(common)}", "improved": gain > 0})
        if not rows:
            continue
        gains = [row["relative_improvement"] for row in rows]
        overall = {"n_datasets": len(rows), "n_improved": sum(row["improved"] for row in rows),
                   "mean_relative_improvement": sum(gains) / len(gains),
                   "median_relative_improvement": sorted(gains)[len(gains) // 2] if len(gains) % 2 else
                   sum(sorted(gains)[len(gains) // 2 - 1:len(gains) // 2 + 1]) / 2,
                   "n_worse": sum(g < 0 for g in gains), "worst": min(gains),
                   "n_std_smaller": sum(row["std"] < row["reference_std"] for row in rows),
                   "wilcoxon_p": None, "sign_test_p": None, "std_wilcoxon_p": None}
        try:
            from scipy.stats import binomtest, wilcoxon
            if any(g != 0 for g in gains) and len(gains) > 1:
                overall["wilcoxon_p"] = float(wilcoxon(gains).pvalue)
            n_better, n_worse = overall["n_improved"], overall["n_worse"]
            if n_better + n_worse:
                overall["sign_test_p"] = float(binomtest(n_better, n_better + n_worse, 0.5).pvalue)
            log_ratios = [math.log(r["std"] / r["reference_std"]) for r in rows if r["std"] > 0 and r["reference_std"] > 0]
            if len(log_ratios) > 1 and any(v != 0 for v in log_ratios):
                overall["std_wilcoxon_p"] = float(wilcoxon(log_ratios).pvalue)
        except (ImportError, ValueError):
            pass
        summary["configs"][name] = {"description": DESCRIPTIONS.get(name, name), "overall": overall, "rows": rows}
    return summary


def _fmt(value: float, metric: str, signed: bool = False) -> str:
    if metric == "rmse":
        return f"{value:+.4g}" if signed else f"{value:.4g}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def to_markdown(summary: dict) -> str:
    lines = ["# ExcelFormer improvements vs. the original", "",
             f"Reference: **{REFERENCE}** = {DESCRIPTIONS[REFERENCE]}. Score: test score at the epoch with the best "
             "validation score (as in the paper), mean ± std over seeds. AUC / accuracy: higher is better; "
             "RMSE (original units): lower is better. Relative improvement > 0 means better.", "",
             "## Overview", "",
             "| config | change | improved / worse | mean rel. improvement | median | worst | Wilcoxon p | "
             "sign test p | std smaller | std Wilcoxon p |",
             "|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"]
    for name, part in summary["configs"].items():
        o = part["overall"]
        p = {key: "-" if o.get(key) is None else f"{o[key]:.3f}"
             for key in ("wilcoxon_p", "sign_test_p", "std_wilcoxon_p")}
        lines.append(f"| {name} | {part['description']} | {o['n_improved']} / {o.get('n_worse', '-')} "
                     f"of {o['n_datasets']} | {o['mean_relative_improvement']:+.2%} | "
                     f"{o['median_relative_improvement']:+.2%} | {o.get('worst', 0):+.2%} | {p['wilcoxon_p']} | "
                     f"{p['sign_test_p']} | {o['n_std_smaller']}/{o['n_datasets']} | {p['std_wilcoxon_p']} |")
    lines += ["", "Each dataset is one observation. Wilcoxon signed-rank test on the relative improvement and "
              "sign test on improved vs worse datasets: p < 0.05 means the improvement is unlikely to be noise. "
              "std Wilcoxon: the same test on log(std / std of the original), i.e. is the seed-to-seed spread "
              "systematically different. Configs marked +topk score the same runs by the top-k ensemble, "
              "so they cost no extra training.", ""]
    for name, part in summary["configs"].items():
        lines += [f"## {name}: {part['description']}", "",
                  f"| dataset | metric | {REFERENCE} | {name} | Δ | rel. | seeds better |",
                  "|---|---|---|---|---|:-:|:-:|"]
        for row in part["rows"]:
            m = row["metric"]
            arrow = "↓" if row["lower_is_better"] else "↑"
            lines.append(f"| {row['dataset']} | {m.upper()} {arrow} | {_fmt(row['reference_mean'], m)} ± "
                         f"{_fmt(row['reference_std'], m)} | {_fmt(row['mean'], m)} ± {_fmt(row['std'], m)} | "
                         f"{_fmt(row['delta'], m, True)} | {row['relative_improvement']:+.2%} | {row['seeds_better']} |")
        lines.append("")
    return "\n".join(lines)


def write_summary(names: list[str], datasets: list[tuple[str, str]]) -> None:
    summary = summarize(names, datasets)
    out = improve_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["config", "group", "dataset", "metric", "reference_mean", "reference_std", "mean", "std",
                         "delta", "relative_improvement", "seeds_better"])
        for name, part in summary["configs"].items():
            for row in part["rows"]:
                writer.writerow([name, row["group"], row["dataset"], row["metric"], row["reference_mean"],
                                 row["reference_std"], row["mean"], row["std"], row["delta"],
                                 row["relative_improvement"], row["seeds_better"]])
    markdown = to_markdown(summary)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"summary written to {out / 'summary.md'} (+ .csv, .json)")


# --------------------------------------------------------------------------- CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=DEFAULT_CONFIGS)
    parser.add_argument("--group", choices=["small", "large", "all"], default="small")
    parser.add_argument("--datasets", nargs="+", default=None, help="only these datasets (folder names)")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    parser.add_argument("--workers", default="auto", help="runs trained at the same time; 'auto' or a number")
    parser.add_argument("--max-epochs", type=int, default=config.TRAINING["max_epochs"])
    parser.add_argument("--patience", type=int, default=config.TRAINING["patience"])
    parser.add_argument("--max-train-rows", type=int, default=None, help="debugging only: first N training rows")
    parser.add_argument("--artifacts", default=None, help=f"datasets folder [{config.ARTIFACTS_DIR}]")
    parser.add_argument("--results", default=None, help=f"results folder, improve/ goes inside [{config.RESULTS_DIR}]")
    parser.add_argument("--cache", default=None, help=f"mutual-information cache [{config.CACHE_DIR}]")
    parser.add_argument("--summarize-only", action="store_true", help="do not train, only write the summary")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config.set_dirs(args.artifacts, args.results, args.cache)
    groups = ["small", "large"] if args.group == "all" else [args.group]
    datasets = [(g, n) for g in groups for n in config.GROUPS[g]]
    if args.datasets:
        unknown = sorted(set(args.datasets) - {n for _, n in datasets})
        if unknown:
            print(f"ERROR: not in config.py for group {args.group}: {', '.join(unknown)}")
            return 2
        datasets = [(g, n) for g, n in datasets if n in args.datasets]
    names = list(dict.fromkeys([REFERENCE, *args.configs]))  # the reference is always needed

    n_failed = 0
    if not args.summarize_only:
        jobs, done = pending_runs(names, datasets, args.seeds, args.max_train_rows)
        n_workers = train.default_workers() if args.workers == "auto" else max(1, int(args.workers))
        n_workers = min(n_workers, max(1, len(jobs)))
        print(f"configs {', '.join(names)} | {len(datasets)} datasets | seeds {args.seeds}")
        print(f"{done} runs already finished, {len(jobs)} to train with {n_workers} worker(s) on {train.DEVICE}")
        print(f"results: {improve_dir()}", flush=True)
        if jobs:
            n_failed = run_all(jobs, n_workers, max_epochs=args.max_epochs, patience=args.patience,
                               max_train_rows=args.max_train_rows)
        if n_failed:
            print(f"{n_failed} run(s) failed (see 'error' in their seed_*.json); run the same command to retry.")

    write_summary(names, datasets)
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
