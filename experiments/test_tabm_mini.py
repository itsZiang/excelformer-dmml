"""Unit and end-to-end tests for ExcelFormer + TabM-mini:  .venv/bin/python experiments/test_tabm_mini.py"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

import config  # noqa: E402
import data_utils  # noqa: E402
from bin.excel_former import ExcelFormer  # noqa: E402
from tabm_mini_model import (  # noqa: E402
    ExcelFormerTabMMini,
    ensemble_loss,
    ensemble_score,
)

TINY = {**config.MODEL, "d_token": 16, "n_heads": 4, "n_layers": 2, "attention_dropout": 0.0}
N_FEATURES, BATCH = 5, 6


def _copy_weights_k1(orig: ExcelFormer, tabm: ExcelFormerTabMMini) -> None:
    with torch.no_grad():
        orig_sd = orig.state_dict()
        tabm_sd = tabm.state_dict()
        for key in orig_sd:
            if key.startswith(("last_fc.", "head.")):
                continue
            tabm_sd[key].copy_(orig_sd[key])
        tabm.minimal_ensemble_adapter.fill_(1.0)
        tabm.last_fc.weight.copy_(orig.last_fc.weight.T.unsqueeze(0))
        tabm.last_fc.bias.copy_(orig.last_fc.bias.unsqueeze(0))
        tabm.head.weight.copy_(orig.head.weight.T.unsqueeze(0))
        tabm.head.bias.copy_(orig.head.bias.unsqueeze(0))


def test_k1_ones_matches_excelformer() -> None:
    torch.manual_seed(0)
    x = torch.randn(BATCH, N_FEATURES)
    for d_out in (1, 3):
        orig = ExcelFormer(d_numerical=N_FEATURES, d_out=d_out, categories=None, **TINY).eval()
        tabm = ExcelFormerTabMMini(
            d_numerical=N_FEATURES, d_out=d_out, categories=None, k=1, **TINY
        ).eval()
        _copy_weights_k1(orig, tabm)

        out_orig = orig(x, None)
        out_tabm = tabm(x, None)
        assert out_tabm.shape == ((BATCH, 1) if d_out == 1 else (BATCH, 1, d_out))
        assert torch.allclose(out_orig, out_tabm.squeeze(1), atol=1e-6), (
            f"forward mismatch for d_out={d_out}"
        )

        orig.zero_grad()
        tabm.zero_grad()
        if d_out == 1:
            y = torch.randn(BATCH)
            loss_orig = F.mse_loss(orig(x, None), y)
            loss_tabm = ensemble_loss(
                tabm(x, None), y, is_regression=True, is_multiclass=False, mix_type="none"
            )
        else:
            y = torch.randint(0, d_out, (BATCH,))
            loss_orig = F.cross_entropy(orig(x, None), y)
            loss_tabm = ensemble_loss(
                tabm(x, None), y, is_regression=False, is_multiclass=True, mix_type="none"
            )
        loss_orig.backward()
        loss_tabm.backward()
        assert torch.allclose(orig.head.weight.grad, tabm.head.weight.grad[0].T, atol=1e-5)
        assert torch.allclose(orig.tokenizer.weight.grad, tabm.tokenizer.weight.grad, atol=1e-5)


def test_adapter_chunked_initialization_and_independent_grad() -> None:
    k = 6
    for init in ("normal", "random-signs"):
        torch.manual_seed(7)
        model = ExcelFormerTabMMini(
            d_numerical=N_FEATURES, d_out=1, categories=None, k=k, adapter_init=init, **TINY
        ).train()
        adapter = model.minimal_ensemble_adapter
        assert adapter.shape == (k, N_FEATURES, TINY["d_token"])
        # Constant along embedding dim inside each (member, feature) chunk at init
        assert float(adapter.detach().std(dim=-1).max()) == 0.0
        # Different across members/features
        assert float(adapter.detach().std(dim=0).mean()) > 0.0

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(BATCH, N_FEATURES)
    y = torch.randn(BATCH)
    loss = ensemble_loss(
        model(x, None), y, is_regression=True, is_multiclass=False, mix_type="none"
    )
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} missing gradient"
        assert torch.isfinite(param.grad).all(), f"{name} non-finite gradient"
    opt.step()
    assert float(model.minimal_ensemble_adapter.detach().std(dim=-1).mean()) > 0.0


def test_independent_loss_all_mix_types() -> None:
    torch.manual_seed(11)
    b, k, c = 8, 5, 3
    lam_vec = torch.rand(b)
    lam_scalar = 0.37

    # 1. Binary classification
    pred_bin = torch.randn(b, k, requires_grad=True)
    y_bin = torch.randint(0, 2, (b,)).float()
    y_bin_shuf = torch.randint(0, 2, (b,)).float()

    loss_none = ensemble_loss(pred_bin, y_bin, is_regression=False, is_multiclass=False, mix_type="none")
    ref_none = sum(F.binary_cross_entropy_with_logits(pred_bin[:, m], y_bin) for m in range(k)) / k
    assert torch.allclose(loss_none, ref_none, atol=1e-6)
    avg_logit_loss = F.binary_cross_entropy_with_logits(pred_bin.mean(dim=1), y_bin)
    assert not torch.allclose(loss_none, avg_logit_loss, atol=1e-3)

    for mtype, lam in [("feat_mix", lam_vec), ("hidden_mix", lam_vec), ("niave_mix", lam_scalar)]:
        got = ensemble_loss(
            pred_bin, y_bin, is_regression=False, is_multiclass=False,
            mix_type=mtype, lam=lam, y_shuffled=y_bin_shuf,
        )
        ref = sum(
            (
                lam * F.binary_cross_entropy_with_logits(pred_bin[:, m], y_bin, reduction="none")
                + (1.0 - lam) * F.binary_cross_entropy_with_logits(pred_bin[:, m], y_bin_shuf, reduction="none")
            ).mean()
            for m in range(k)
        ) / k
        assert torch.allclose(got, ref, atol=1e-6), mtype

    # 2. Multiclass
    pred_mc = torch.randn(b, k, c, requires_grad=True)
    y_mc = torch.randint(0, c, (b,))
    y_mc_shuf = torch.randint(0, c, (b,))
    got_mc = ensemble_loss(
        pred_mc, y_mc, is_regression=False, is_multiclass=True,
        mix_type="hidden_mix", lam=lam_vec, y_shuffled=y_mc_shuf,
    )
    ref_mc = sum(
        (
            lam_vec * F.cross_entropy(pred_mc[:, m], y_mc, reduction="none")
            + (1.0 - lam_vec) * F.cross_entropy(pred_mc[:, m], y_mc_shuf, reduction="none")
        ).mean()
        for m in range(k)
    ) / k
    assert torch.allclose(got_mc, ref_mc, atol=1e-6)

    # 3. Regression
    pred_reg = torch.randn(b, k, requires_grad=True)
    y_reg = torch.randn(b)
    y_reg_shuf = torch.randn(b)
    got_reg = ensemble_loss(
        pred_reg, y_reg, is_regression=True, is_multiclass=False,
        mix_type="feat_mix", lam=lam_vec, y_shuffled=y_reg_shuf,
    )
    y_mix = lam_vec * y_reg + (1.0 - lam_vec) * y_reg_shuf
    ref_reg = sum(F.mse_loss(pred_reg[:, m], y_mix) for m in range(k)) / k
    assert torch.allclose(got_reg, ref_reg, atol=1e-6)


def test_probability_averaging_inference() -> None:
    class _DummyDataset:
        def __init__(self, is_binclass: bool, is_multiclass: bool, y_test: np.ndarray, y_std: float = 1.0):
            self.is_binclass = is_binclass
            self.is_multiclass = is_multiclass
            self.is_regression = not (is_binclass or is_multiclass)
            self.y = {"test": y_test}
            self.y_info = {"std": y_std}
            self.n_classes = None if not is_multiclass else int(y_test.max() + 1)

    class _DummyData:
        def __init__(self, ds):
            self.dataset = ds
            self.benchmark_y_std = 2.0 if ds.is_regression else None

    # Binary: prob averaging vs logit averaging can yield different rankings
    logits_bin = torch.tensor([[10.0, -2.0], [3.0, 3.0], [-5.0, -5.0]], dtype=torch.float32)
    y_bin = np.array([1, 0, 0])
    d_bin = _DummyData(_DummyDataset(True, False, y_bin))
    # Mean logits: [4.0, 3.0, -5.0] -> AUC = 1.0; Mean sigmoid probs: [0.56, 0.953, 0.0067] -> AUC = 0.5
    got_auc = ensemble_score(d_bin, "test", logits_bin)
    exp_auc = float(roc_auc_score(y_bin, torch.sigmoid(logits_bin.double()).mean(1).numpy()))
    assert abs(got_auc - exp_auc) < 1e-9 and abs(got_auc - 0.5) < 1e-9

    # Multiclass: prob averaging vs logit averaging picks different class!
    # Member 0: [10, 0, 0] -> probs ~ [1, 0, 0]; Member 1: [-10, 2, 1] -> probs ~ [0, 0.73, 0.27]
    # Mean probs: [0.50, 0.365, 0.135] -> class 0; Mean logits: [0.0, 1.0, 0.5] -> class 1!
    logits_mc = torch.tensor([[[10.0, 0.0, 0.0], [-10.0, 2.0, 1.0]]], dtype=torch.float32)
    d_mc = _DummyData(_DummyDataset(False, True, np.array([0])))
    assert ensemble_score(d_mc, "test", logits_mc) == 1.0

    # Regression: mean predictions scaled by y_info["std"] * benchmark_y_std
    preds_reg = torch.tensor([[1.0, 3.0], [2.0, 4.0]], dtype=torch.float32)  # means: [2.0, 3.0]
    d_reg = _DummyData(_DummyDataset(False, False, np.array([1.0, 3.0]), y_std=1.5))
    # raw rmse = sqrt(((1-2)^2 + (3-3)^2)/2) = sqrt(0.5), * 1.5 * 2.0 = 3 * sqrt(0.5)
    assert abs(ensemble_score(d_reg, "test", preds_reg) - (-3.0 * np.sqrt(0.5))) < 1e-9


def test_end_to_end_scripts_and_summary() -> None:
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        base_dir = tmp_path / "baseline"
        tabm_dir = tmp_path / "tabm_mini"
        common_args = [
            "--datasets", "analcatdata_creditscore", "fruitfly",
            "--mix-types", "hidden_mix", "none",
            "--seeds", "42", "20",
            "--max-epochs", "2",
            "--workers", "1",
        ]

        r1 = subprocess.run(
            ["bash", str(EXPERIMENTS_DIR / "run_baseline.sh"), *common_args, "--results", str(base_dir)],
            cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, check=False,
        )
        assert r1.returncode == 0, f"run_baseline.sh failed:\n{r1.stdout}\n{r1.stderr}"

        r2 = subprocess.run(
            [
                "bash", str(EXPERIMENTS_DIR / "run_tabm_mini.sh"),
                *common_args, "--k", "4",
                "--baseline-results", str(base_dir), "--results", str(tabm_dir),
            ],
            cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, check=False,
        )
        assert r2.returncode == 0, f"run_tabm_mini.sh failed:\n{r2.stdout}\n{r2.stderr}"
        assert "So sánh ExcelFormer + TabM-mini vs ExcelFormer Baseline" in r2.stdout

        # Resume check: re-running skips all 8 finished runs
        r3 = subprocess.run(
            [
                "bash", str(EXPERIMENTS_DIR / "run_tabm_mini.sh"),
                *common_args, "--k", "4",
                "--baseline-results", str(base_dir), "--results", str(tabm_dir),
            ],
            cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, check=False,
        )
        assert r3.returncode == 0, r3.stderr
        assert "8 runs already finished, 0 to train" in r3.stdout, r3.stdout

        json_path = tabm_dir / "summary_vs_baseline.json"
        csv_path = tabm_dir / "summary_vs_baseline.csv"
        md_path = tabm_dir / "summary_vs_baseline.md"
        assert json_path.exists() and csv_path.exists() and md_path.exists()

        summary = json.loads(json_path.read_text(encoding="utf-8"))
        assert set(summary["mix_types"].keys()) == {"hidden_mix", "none"}
        for mtype in ("hidden_mix", "none"):
            part = summary["mix_types"][mtype]
            assert part["n_matched_datasets"] == 2
            ov = part["overall"]
            assert ov["wins"] + ov["ties"] + ov["losses"] == 2
            assert part["classification"]["n_datasets"] == 1
            assert part["regression"]["n_datasets"] == 1
            assert np.isfinite(ov["mean_rel_gain_pct"])
            assert ov["baseline_rank_mean"] + ov["improved_rank_mean"] == 3.0

        with open(csv_path, encoding="utf-8", newline="") as f:
            csv_rows = list(csv.DictReader(f))
        assert len(csv_rows) == 4


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}", flush=True)
    print(f"all {len(tests)} checks passed", flush=True)
