"""Train ExcelFormer with the paper's default configuration (see config.py).

Each (group, mix type, dataset, seed) run writes
    results/<group>/<mix_type>/<dataset>/seed_<seed>.json
Runs that already finished are skipped, so the same command resumes an interrupted
experiment. Several runs train at the same time on the GPU(s) (--workers). At the end,
evaluate.py writes the comparison with the paper.

    python experiments/train.py                                   # small + large, Feat-Mix + Hid-Mix, 5 seeds
    python experiments/train.py --group small --mix-types hidden_mix
    python experiments/train.py --group large --datasets eye sulfur --workers 2
    python experiments/train.py --seeds 42 --max-epochs 5 --results /tmp/smoke   # quick check
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import data_utils  # noqa: E402
import improvements  # noqa: E402
from bin import ExcelFormer  # noqa: E402  (ExcelFormer/ is put on sys.path by data_utils)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# TF32 matmuls (Ampere and newer); also PyTorch's default in the authors' version (1.10).
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# --------------------------------------------------------------------------- one run
def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def result_path(group: str, mix_type: str, dataset: str, seed: int) -> Path:
    return config.RESULTS_DIR / group / mix_type / dataset / f"seed_{seed}.json"


def build_model(n_features: int, d_out: int) -> torch.nn.Module:
    return ExcelFormer(d_numerical=n_features, d_out=d_out, categories=None, **config.MODEL)


def build_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    # Parameter groups of the authors' script (no weight decay on tokenizer, norms, biases).
    def needs_wd(name: str) -> bool:
        return all(part not in name for part in ["tokenizer", ".norm", ".bias"])

    groups = [
        {"params": [p for n, p in model.named_parameters() if needs_wd(n)]},
        {"params": [p for n, p in model.named_parameters() if not needs_wd(n)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=config.TRAINING["weight_decay"],
                             **({"fused": True} if DEVICE.type == "cuda" else {}))


def fit(model: torch.nn.Module, data: data_utils.PreparedData, batch_size: int, mix_type: str,
        beta: float, max_epochs: int, patience: int, ema_decay: float = 0.0, topk: int = 0,
        c_mixup_bandwidth: float = 0.0, weight_soup: int = 0, hl_gauss_bins: int = 0,
        sam_rho: float = 0.0, mix_teacher: str = "") -> dict[str, Any]:
    """Train the model on data["train"] with early stopping on validation (the authors' loop).

    Returns the training part of a result record: test score at the best validation epoch, best
    epoch, per-epoch history, ... The model must already be on DEVICE.
    Options (improvements.py), off by default:
      mix_type "feat_hid_mix": every batch uses Feat-Mix or Hid-Mix, at random;
      ema_decay > 0: an EMA of the weights (updated per epoch) is evaluated, selected and reported;
      topk > 0: also the test score of the average prediction of the topk best validation epochs;
      c_mixup_bandwidth > 0: on regression, Hid-Mix partners are drawn by C-Mixup (label distance);
      weight_soup > 0: also the scores of the uniform and greedy weight soups of the weight_soup best
      validation epochs (training itself is unchanged);
      hl_gauss_bins > 0: on regression, HL-Gauss loss (the model must output hl_gauss_bins logits);
      sam_rho > 0: sharpness-aware minimization (Foret et al., ICLR 2021) around AdamW;
      mix_teacher "label" / "residual": Feat-Mix targets from a GBDT teacher (improvements.py, 13).
    Always recorded: the validation loss of every epoch, and the test score at the epoch with the
    lowest validation loss (selection by loss instead of by metric; training is unchanged).
    """
    X_train, y_train = data.X["train"].to(DEVICE), data.y["train"].to(DEVICE)
    X_eval = torch.cat([data.X["val"], data.X["test"]]).to(DEVICE)  # val and test in one pass
    n_train, n_val = len(X_train), len(data.X["val"])
    mi_weights = data.mi_weights.to(DEVICE)
    is_regression = data.dataset.is_regression
    loss_fn = (F.mse_loss if is_regression else
               F.cross_entropy if data.dataset.is_multiclass else F.binary_cross_entropy_with_logits)

    lr, warmup = config.TRAINING["lr"], config.TRAINING["warmup_epochs"]
    optimizer = build_optimizer(model, lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, max_epochs - warmup))
    ema = improvements.WeightEMA(model, ema_decay) if ema_decay > 0 else None
    best_k = improvements.TopK(topk) if topk > 0 else None
    best_weights = improvements.TopKWeights(weight_soup) if weight_soup > 0 else None
    hl = improvements.HLGauss(y_train, hl_gauss_bins) if hl_gauss_bins > 0 and is_regression else None
    task = "regression" if is_regression else "multiclass" if data.dataset.is_multiclass else "binclass"
    teacher = improvements.GBDTTeacher(X_train, y_train, task) if mix_teacher else None

    @torch.inference_mode()
    def evaluate(eval_model: torch.nn.Module) -> tuple[float, float, np.ndarray]:
        eval_model.eval()
        prediction = torch.cat([
            eval_model(X_eval[i:i + config.EVAL_BATCH_SIZE], None)
            for i in range(0, len(X_eval), config.EVAL_BATCH_SIZE)
        ])
        if hl is not None:  # improvement 10: logits over bins -> expected value
            prediction = hl.predict(prediction)
        prediction = prediction.float().cpu().numpy()
        return (data_utils.score(data, "val", prediction[:n_val]),
                data_utils.score(data, "test", prediction[n_val:]), prediction)

    y_val = data.y["val"]

    def validation_loss(val_prediction: np.ndarray) -> float:
        """Training loss of the task on the validation set (standardized targets for regression)."""
        out = torch.from_numpy(val_prediction).double()
        if is_regression:
            return float(F.mse_loss(out, y_val.double()))
        if data.dataset.is_multiclass:
            return float(F.cross_entropy(out, y_val.long()))
        return float(F.binary_cross_entropy_with_logits(out, y_val.double()))

    best_val, test_at_best_val, best_test = -np.inf, -np.inf, -np.inf
    best_val_loss, test_at_best_val_loss, best_epoch_val_loss = np.inf, -np.inf, 0
    best_epoch, no_improvement, history = 0, 0, []
    start_time = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        if epoch <= warmup:  # linear warmup, then one cosine step per epoch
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

            def batch_loss() -> torch.Tensor:
                if mix_type == "none":
                    loss = hl.loss(model(x, None), y) if hl is not None else loss_fn(model(x, None), y)
                else:
                    batch_mix = mix_type
                    if mix_type == "feat_hid_mix":  # improvement 2: one of the two per batch
                        batch_mix = "feat_mix" if random.random() < 0.5 else "hidden_mix"
                    if c_mixup_bandwidth > 0 and is_regression and batch_mix == "hidden_mix":  # improvement 7
                        prediction, masks, shuffled = improvements.hidden_mix_forward(
                            model, x, beta, improvements.c_mixup_partners(y, c_mixup_bandwidth))
                    else:
                        prediction, masks, shuffled = model(x, None, mixup=True, beta=beta, mtype=batch_mix)
                    # Feat-Mix: lambda = MI-weighted share of features kept; Hid-Mix / naive: the mix rate.
                    lam = (mi_weights * masks).sum(1) if batch_mix == "feat_mix" else masks
                    y_shuffled = y[torch.as_tensor(shuffled, device=DEVICE)]
                    if teacher is not None and batch_mix == "feat_mix":  # improvement 13: teacher targets
                        target = improvements.teacher_targets(
                            teacher, mix_teacher, x, masks, torch.as_tensor(shuffled, device=DEVICE), lam, y,
                            data.d_out if task == "multiclass" else None)
                        loss = (F.mse_loss(prediction, target) if is_regression else
                                F.cross_entropy(prediction, target) if task == "multiclass" else
                                F.binary_cross_entropy_with_logits(prediction, target))
                    elif hl is not None:  # improvement 10: mix the two target distributions
                        loss = hl.loss(prediction, y, lam, y_shuffled)
                    elif is_regression:
                        loss = loss_fn(prediction, lam * y + (1 - lam) * y_shuffled)
                    else:
                        loss = (lam * loss_fn(prediction, y, reduction="none")
                                + (1 - lam) * loss_fn(prediction, y_shuffled, reduction="none")).mean()
                return loss

            if sam_rho > 0:  # improvement 11: SAM, both passes on the same mix and dropout draws
                rng = improvements.get_rng_state()
                loss = batch_loss()
                loss.backward()
                improvements.sam_step(model, optimizer, sam_rho,
                                      lambda: (improvements.set_rng_state(rng), batch_loss())[1])
            else:
                loss = batch_loss()
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach()
            n_batches += 1

        if ema is not None:
            ema.update(model)
        val_score, test_score, prediction = evaluate(ema.model if ema is not None else model)
        if best_weights is not None:
            best_weights.add(val_score, epoch, ema.model if ema is not None else model)
        if best_k is not None:
            best_k.add(val_score, epoch, prediction[:n_val], prediction[n_val:])
        val_loss = validation_loss(prediction[:n_val]) if hl is None else float("nan")
        history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                        "loss": float(loss_sum.item() / n_batches), "val": val_score, "test": test_score,
                        "val_loss": val_loss})
        if val_loss < best_val_loss:  # improvement 12: selection by validation loss (recorded only)
            best_val_loss, test_at_best_val_loss, best_epoch_val_loss = val_loss, test_score, epoch
        if val_score > best_val:
            best_val, test_at_best_val, best_epoch, no_improvement = val_score, test_score, epoch, 0
        else:
            no_improvement += 1
        best_test = max(best_test, test_score)
        if no_improvement >= patience:
            break

    soups = best_weights.scores(model, evaluate) if best_weights is not None else {}
    del optimizer, ema, best_weights
    return {
        "metric": data.metric_name, "score_units": "original",
        "test_score_at_best_validation": test_at_best_val,   # the number the paper reports
        "best_validation_score": best_val,
        "best_epoch": best_epoch,
        "best_test_score_during_training": best_test,
        "test_score_at_best_val_loss": test_at_best_val_loss,
        "best_val_loss": best_val_loss,
        "best_epoch_val_loss": best_epoch_val_loss,
        "sam_rho": sam_rho, "mix_teacher": mix_teacher,
        **(best_k.scores(data) if best_k is not None else {}),
        **soups,
        "epochs": len(history), "seconds": time.time() - start_time,
        "batch_size": batch_size, "beta": beta, "max_epochs": max_epochs, "patience": patience,
        "ema_decay": ema_decay,
        "history": history,
    }


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_run(group: str, dataset_name: str, seed: int, mix_type: str, beta: float,
              max_epochs: int, patience: int) -> dict[str, Any]:
    """Train one seed on one dataset, save and return its result."""
    model = None
    try:
        seed_everything(seed)
        data = data_utils.load_dataset(group, dataset_name)
        batch_size = config.batch_size(dataset_name, data.n_features_for_batch)
        model = build_model(data.X["train"].shape[1], data.d_out).to(DEVICE)
        result = {
            "status": "success", "group": group, "dataset": dataset_name, "seed": seed, "mix_type": mix_type,
            **fit(model, data, batch_size, mix_type, beta, max_epochs, patience),
        }
    except Exception as error:  # saved, so the run is retried next time
        result = {"status": "failed", "group": group, "dataset": dataset_name, "seed": seed,
                  "mix_type": mix_type, "error_type": type(error).__name__, "error": str(error)}
    finally:
        del model
        free_memory()

    path = result_path(group, mix_type, dataset_name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- many runs
def _worker_init(threads: int, counter: Any) -> None:
    torch.set_num_threads(threads)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        with counter.get_lock():  # worker i -> GPU i % n_gpus
            index = counter.value
            counter.value += 1
        torch.cuda.set_device(index % torch.cuda.device_count())


def default_workers() -> int:
    if DEVICE.type != "cuda":
        return 1
    return max(1, min(os.cpu_count() or 1, 6 * torch.cuda.device_count()))


def pending_runs(groups: list[str], mix_types: list[str], seeds: list[int],
                 datasets: list[str] | None) -> tuple[list[tuple[str, str, str, int]], int]:
    """(group, mix_type, dataset, seed) still to train, and the number already finished."""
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
                    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("status") == "success":
                        done += 1
                    else:
                        jobs.append((group, mix_type, name, seed))
    # Largest training sets first, so no long run starts at the very end.
    jobs.sort(key=lambda job: -int(data_utils.read_info(job[0], job[2])["train_size"]))
    return jobs, done


def run_all(jobs: list[tuple[str, str, str, int]], n_workers: int, beta: float,
            max_epochs: int, patience: int) -> int:
    """Train the jobs; returns the number of failed runs."""
    n_failed, started = 0, time.time()

    def report(index: int, result: dict[str, Any]) -> None:
        nonlocal n_failed
        where = f"{result['group']}/{result['mix_type']} {result['dataset']} seed {result['seed']}"
        if result["status"] == "success":
            print(f"[{index}/{len(jobs)}] {where}: test {result['test_score_at_best_validation']:.4f} "
                  f"({result['metric']}, best epoch {result['best_epoch']}/{result['epochs']}, "
                  f"{result['seconds']:.0f}s) | elapsed {(time.time() - started) / 60:.1f} min", flush=True)
        else:
            n_failed += 1
            print(f"[{index}/{len(jobs)}] {where}: FAILED {result['error_type']}: {result['error']}", flush=True)

    kwargs = dict(beta=beta, max_epochs=max_epochs, patience=patience)
    if n_workers == 1:
        for index, (group, mix_type, name, seed) in enumerate(jobs, 1):
            report(index, train_run(group, name, seed, mix_type, **kwargs))
        return n_failed

    threads = max(1, (os.cpu_count() or n_workers) // n_workers)
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[name] = str(threads)  # inherited by the workers
    context = mp.get_context("spawn")  # CUDA cannot be used in forked processes
    with ProcessPoolExecutor(n_workers, mp_context=context, initializer=_worker_init,
                             initargs=(threads, context.Value("i", 0))) as pool:
        futures = {pool.submit(train_run, group, name, seed, mix_type, **kwargs): (group, mix_type, name, seed)
                   for group, mix_type, name, seed in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            group, mix_type, name, seed = futures[future]
            try:
                result = future.result()
            except Exception as error:  # the worker process died (e.g. out of memory)
                result = {"status": "failed", "group": group, "dataset": name, "seed": seed,
                          "mix_type": mix_type, "error_type": type(error).__name__, "error": str(error)}
            report(index, result)
    return n_failed


# --------------------------------------------------------------------------- CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--group", choices=["small", "large", "all"], default="all")
    parser.add_argument("--mix-types", nargs="+", choices=config.ALL_MIX_TYPES, default=config.MIX_TYPES)
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    parser.add_argument("--datasets", nargs="+", default=None, help="only these datasets (folder names)")
    parser.add_argument("--workers", default="auto", help="runs trained at the same time; 'auto' or a number")
    parser.add_argument("--beta", type=float, default=config.TRAINING["beta"])
    parser.add_argument("--max-epochs", type=int, default=config.TRAINING["max_epochs"])
    parser.add_argument("--patience", type=int, default=config.TRAINING["patience"])
    parser.add_argument("--artifacts", default=None, help=f"datasets folder [{config.ARTIFACTS_DIR}]")
    parser.add_argument("--results", default=None, help=f"results folder [{config.RESULTS_DIR}]")
    parser.add_argument("--cache", default=None, help=f"mutual-information cache [{config.CACHE_DIR}]")
    parser.add_argument("--no-evaluate", action="store_true", help="do not write the comparison with the paper")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config.set_dirs(args.artifacts, args.results, args.cache)
    groups = ["small", "large"] if args.group == "all" else [args.group]
    if args.datasets:
        unknown = sorted(set(args.datasets) - {n for g in groups for n in config.GROUPS[g]})
        if unknown:
            print(f"ERROR: not in config.py for group {args.group}: {', '.join(unknown)}")
            return 2

    jobs, done = pending_runs(groups, args.mix_types, args.seeds, args.datasets)
    n_workers = default_workers() if args.workers == "auto" else max(1, int(args.workers))
    n_workers = min(n_workers, max(1, len(jobs)))
    n_gpus = torch.cuda.device_count() if DEVICE.type == "cuda" else 0
    print(f"groups {', '.join(groups)} | mix types {', '.join(args.mix_types)} | seeds {args.seeds}")
    print(f"{done} runs already finished, {len(jobs)} to train with {n_workers} worker(s) on "
          f"{DEVICE}{f' x{n_gpus} GPUs' if n_gpus > 1 else ''}")
    print(f"results: {config.RESULTS_DIR}", flush=True)

    n_failed = run_all(jobs, n_workers, args.beta, args.max_epochs, args.patience) if jobs else 0
    if n_failed:
        print(f"{n_failed} run(s) failed (see 'error' in their seed_*.json); run the same command to retry.")

    if not args.no_evaluate:
        import evaluate
        evaluate.write_comparisons(groups, expected_seeds=len(args.seeds))
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
