"""Train ExcelFormer + TabM-mini (ICLR 2025) on tabular datasets (default: 32 small datasets).

Each (group, mix type, dataset, seed) run writes
    <results>/<group>/<mix_type>/<dataset>/seed_<seed>.json
Finished runs with the same (k, adapter_init) are skipped so interrupted runs resume cleanly.
After training, compares results both against the paper (comparison_<group>.json) and
against the ExcelFormer baseline (summary_vs_baseline.{md,csv,json}).
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_baseline  # noqa: E402
import config  # noqa: E402
import data_utils  # noqa: E402
import evaluate  # noqa: E402
import train  # noqa: E402
from tabm_mini_model import (  # noqa: E402
    ExcelFormerTabMMini,
    ensemble_loss,
    ensemble_score,
)

DEVICE = train.DEVICE


def result_path(group: str, mix_type: str, dataset: str, seed: int) -> Path:
    return config.RESULTS_DIR / group / mix_type / dataset / f"seed_{seed}.json"


def default_workers(k: int) -> int:
    if DEVICE.type != "cuda":
        return 1
    mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    per_gpu = 6 if k <= 4 else max(1, min(6, int(mem_gb // 4.5)))
    return max(1, min(os.cpu_count() or 1, per_gpu * torch.cuda.device_count()))


def train_run(
    group: str,
    dataset_name: str,
    seed: int,
    mix_type: str,
    k: int,
    adapter_init: str,
    beta: float,
    max_epochs: int,
    patience: int,
) -> dict[str, Any]:
    """Train one seed of ExcelFormerTabMMini on one dataset, save and return its result."""
    model = optimizer = None
    try:
        train.seed_everything(seed)
        data = data_utils.load_dataset(group, dataset_name)
        X_train, y_train = data.X["train"].to(DEVICE), data.y["train"].to(DEVICE)
        X_eval = torch.cat([data.X["val"], data.X["test"]]).to(DEVICE)
        n_train, n_val = len(X_train), len(data.X["val"])
        mi_weights = data.mi_weights.to(DEVICE)
        batch_size = config.batch_size(dataset_name, data.n_features_for_batch)
        eval_bs = max(1, config.EVAL_BATCH_SIZE // max(1, k))
        is_regression = data.dataset.is_regression
        is_multiclass = data.dataset.is_multiclass

        model = ExcelFormerTabMMini(
            d_numerical=X_train.shape[1],
            d_out=data.d_out,
            categories=None,
            k=k,
            adapter_init=adapter_init,
            **config.MODEL,
        ).to(DEVICE)
        n_parameters = sum(p.numel() for p in model.parameters())

        lr, warmup = config.TRAINING["lr"], config.TRAINING["warmup_epochs"]
        optimizer = train.build_optimizer(model, lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, max_epochs - warmup))

        @torch.inference_mode()
        def evaluate_split() -> tuple[float, float]:
            model.eval()
            preds = torch.cat(
                [model(X_eval[i:i + eval_bs], None) for i in range(0, len(X_eval), eval_bs)],
                dim=0,
            )
            return (
                ensemble_score(data, "val", preds[:n_val]),
                ensemble_score(data, "test", preds[n_val:]),
            )

        best_val, test_at_best_val, best_test = -np.inf, -np.inf, -np.inf
        best_epoch, no_improvement, history = 0, 0, []
        start_time = time.time()

        for epoch in range(1, max_epochs + 1):
            model.train()
            if epoch <= warmup:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr * epoch / warmup
            else:
                scheduler.step()

            permutation = torch.randperm(n_train, device=DEVICE)
            loss_sum, n_batches = torch.zeros((), device=DEVICE), 0
            for i in range(0, n_train, batch_size):
                ids = permutation[i:i + batch_size]
                x, y = X_train[ids], y_train[ids]
                optimizer.zero_grad(set_to_none=True)
                if mix_type == "none":
                    prediction = model(x, None)
                    loss = ensemble_loss(
                        prediction,
                        y,
                        is_regression=is_regression,
                        is_multiclass=is_multiclass,
                        mix_type="none",
                    )
                else:
                    prediction, masks, shuffled = model(x, None, mixup=True, beta=beta, mtype=mix_type)
                    lam = (mi_weights * masks).sum(1) if mix_type == "feat_mix" else masks
                    y_shuffled = y[torch.as_tensor(shuffled, device=DEVICE)]
                    loss = ensemble_loss(
                        prediction,
                        y,
                        is_regression=is_regression,
                        is_multiclass=is_multiclass,
                        mix_type=mix_type,
                        lam=lam,
                        y_shuffled=y_shuffled,
                    )
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach()
                n_batches += 1

            val_score, test_score = evaluate_split()
            history.append({
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "loss": float(loss_sum.item() / n_batches),
                "val": val_score,
                "test": test_score,
            })
            if val_score > best_val:
                best_val, test_at_best_val, best_epoch, no_improvement = val_score, test_score, epoch, 0
            else:
                no_improvement += 1
            best_test = max(best_test, test_score)
            if no_improvement >= patience:
                break

        result = {
            "status": "success",
            "model": "ExcelFormerTabMMini",
            "group": group,
            "dataset": dataset_name,
            "seed": seed,
            "mix_type": mix_type,
            "k": k,
            "adapter_init": adapter_init,
            "n_parameters": n_parameters,
            "metric": data.metric_name,
            "score_units": "original",
            "test_score_at_best_validation": test_at_best_val,
            "best_validation_score": best_val,
            "best_epoch": best_epoch,
            "best_test_score_during_training": best_test,
            "epochs": len(history),
            "seconds": time.time() - start_time,
            "batch_size": batch_size,
            "beta": beta,
            "max_epochs": max_epochs,
            "patience": patience,
            "history": history,
        }
    except Exception as error:
        result = {
            "status": "failed",
            "model": "ExcelFormerTabMMini",
            "group": group,
            "dataset": dataset_name,
            "seed": seed,
            "mix_type": mix_type,
            "k": k,
            "adapter_init": adapter_init,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    finally:
        del model, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    path = result_path(group, mix_type, dataset_name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def pending_runs(
    groups: list[str],
    mix_types: list[str],
    seeds: list[int],
    datasets: list[str] | None,
    k: int,
    adapter_init: str,
) -> tuple[list[tuple[str, str, str, int]], int]:
    """(group, mix_type, dataset, seed) still to train, and number already finished."""
    jobs, done = [], 0
    for group in groups:
        names = config.GROUPS[group] if datasets is None else [n for n in config.GROUPS[group] if n in datasets]
        for name in names:
            if not (data_utils.dataset_dir(group, name) / "info.json").exists():
                raise FileNotFoundError(f"dataset folder missing: {data_utils.dataset_dir(group, name)}")
        for mix_type in mix_types:
            for name in names:
                for seed in seeds:
                    path = result_path(group, mix_type, name, seed)
                    if path.exists():
                        try:
                            rec = json.loads(path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            rec = {}
                        if (
                            rec.get("status") == "success"
                            and rec.get("k") == k
                            and rec.get("adapter_init") == adapter_init
                        ):
                            done += 1
                            continue
                    jobs.append((group, mix_type, name, seed))
    jobs.sort(key=lambda job: -int(data_utils.read_info(job[0], job[2])["train_size"]))
    return jobs, done


def run_all(
    jobs: list[tuple[str, str, str, int]],
    n_workers: int,
    k: int,
    adapter_init: str,
    beta: float,
    max_epochs: int,
    patience: int,
) -> int:
    """Train all jobs; returns number of failed runs."""
    n_failed, started = 0, time.time()

    def report(index: int, result: dict[str, Any]) -> None:
        nonlocal n_failed
        where = f"{result['group']}/{result['mix_type']} {result['dataset']} seed {result['seed']}"
        if result["status"] == "success":
            print(
                f"[{index}/{len(jobs)}] {where}: test {result['test_score_at_best_validation']:.4f} "
                f"({result['metric']}, best epoch {result['best_epoch']}/{result['epochs']}, "
                f"{result['seconds']:.0f}s) | elapsed {(time.time() - started) / 60:.1f} min",
                flush=True,
            )
        else:
            n_failed += 1
            print(f"[{index}/{len(jobs)}] {where}: FAILED {result['error_type']}: {result['error']}", flush=True)

    kwargs = dict(k=k, adapter_init=adapter_init, beta=beta, max_epochs=max_epochs, patience=patience)
    if n_workers == 1:
        for index, (group, mix_type, name, seed) in enumerate(jobs, 1):
            report(index, train_run(group, name, seed, mix_type, **kwargs))
        return n_failed

    threads = max(1, (os.cpu_count() or n_workers) // n_workers)
    for env_name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[env_name] = str(threads)
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        n_workers,
        mp_context=context,
        initializer=train._worker_init,
        initargs=(threads, context.Value("i", 0)),
    ) as pool:
        futures = {
            pool.submit(train_run, group, name, seed, mix_type, **kwargs): (group, mix_type, name, seed)
            for group, mix_type, name, seed in jobs
        }
        for index, future in enumerate(as_completed(futures), 1):
            group, mix_type, name, seed = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {
                    "status": "failed",
                    "group": group,
                    "dataset": name,
                    "seed": seed,
                    "mix_type": mix_type,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            report(index, result)
    return n_failed


def parse_args() -> argparse.Namespace:
    default_results = str(config.RESULTS_DIR / config.TABM_MINI_RESULTS_SUBDIR)
    default_baseline = str(config.RESULTS_DIR / config.BASELINE_RESULTS_SUBDIR)
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--group", choices=["small", "large", "all"], default="small")
    parser.add_argument("--mix-types", nargs="+", choices=config.ALL_MIX_TYPES, default=config.MIX_TYPES)
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    parser.add_argument("--datasets", nargs="+", default=None, help="only these datasets (folder names)")
    parser.add_argument("--k", type=int, default=config.TABM_MINI["k"], help="TabM-mini ensemble size")
    parser.add_argument(
        "--adapter-init",
        choices=["normal", "random-signs"],
        default=config.TABM_MINI["adapter_init"],
        help="TabM-mini first-adapter initialization",
    )
    parser.add_argument("--workers", default="auto", help="runs trained at the same time; 'auto' or a number")
    parser.add_argument("--beta", type=float, default=config.TRAINING["beta"])
    parser.add_argument("--max-epochs", type=int, default=config.TRAINING["max_epochs"])
    parser.add_argument("--patience", type=int, default=config.TRAINING["patience"])
    parser.add_argument("--artifacts", default=None, help=f"datasets folder [{config.ARTIFACTS_DIR}]")
    parser.add_argument("--results", default=default_results, help="results folder for TabM-mini")
    parser.add_argument("--baseline-results", default=default_baseline, help="baseline results folder for summary")
    parser.add_argument("--cache", default=None, help=f"mutual-information cache [{config.CACHE_DIR}]")
    parser.add_argument("--summarize-only", action="store_true", help="skip training and only build summaries")
    parser.add_argument("--no-evaluate", action="store_true", help="skip paper and baseline summaries")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline_dir = Path(args.baseline_results).expanduser().resolve()
    config.set_dirs(args.artifacts, args.results, args.cache)
    groups = ["small", "large"] if args.group == "all" else [args.group]

    if args.datasets:
        unknown = sorted(set(args.datasets) - {n for g in groups for n in config.GROUPS[g]})
        if unknown:
            print(f"ERROR: not in config.py for group {args.group}: {', '.join(unknown)}")
            return 2

    n_failed = 0
    if not args.summarize_only:
        jobs, done = pending_runs(groups, args.mix_types, args.seeds, args.datasets, args.k, args.adapter_init)
        n_workers = default_workers(args.k) if args.workers == "auto" else max(1, int(args.workers))
        n_workers = min(n_workers, max(1, len(jobs)))
        n_gpus = torch.cuda.device_count() if DEVICE.type == "cuda" else 0
        print(
            f"TabM-mini (k={args.k}, adapter_init={args.adapter_init}) | "
            f"groups {', '.join(groups)} | mix types {', '.join(args.mix_types)} | seeds {args.seeds}"
        )
        print(
            f"{done} runs already finished, {len(jobs)} to train with {n_workers} worker(s) on "
            f"{DEVICE}{f' x{n_gpus} GPUs' if n_gpus > 1 else ''}"
        )
        print(f"results: {config.RESULTS_DIR}", flush=True)

        if jobs:
            n_failed = run_all(
                jobs, n_workers, args.k, args.adapter_init, args.beta, args.max_epochs, args.patience
            )
        if n_failed:
            print(f"{n_failed} run(s) failed (see 'error' in their seed_*.json); run the same command to retry.")

    if not args.no_evaluate:
        evaluate.write_comparisons(groups, expected_seeds=len(args.seeds))
        for group in groups:
            compare_baseline.write_comparison(
                baseline_dir=baseline_dir,
                improved_dir=config.RESULTS_DIR,
                group=group,
                mix_types=args.mix_types,
                expected_seeds=len(args.seeds),
            )
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
