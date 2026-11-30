"""Checks of ablation_model.py on a tiny model (CPU, a few seconds):  python experiments/test_ablation.py"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from ablation_model import AblationExcelFormer, LinearTokenizer, build_ablation_model  # noqa: E402
from bin import ExcelFormer  # noqa: E402
from bin.excel_former import Tokenizer  # noqa: E402

N_FEATURES, D, BATCH = 5, 8, 4
TINY = {**config.MODEL, "d_token": D, "n_heads": 2, "n_layers": 2}
PAPER = {"iai_scope": "spa", "linear_tokenizer": True}     # paper's description (default)
CODE = {"iai_scope": "code", "linear_tokenizer": False}    # the authors' code


def tiny(variant: str, settings: dict, seed: int = 0) -> AblationExcelFormer:
    torch.manual_seed(seed)
    return build_ablation_model(variant, N_FEATURES, 1, settings=settings, **TINY)


def weight_std(model, name: str, layer: int = 0) -> float:
    module = getattr(model.layers[layer]["attention"], name) if name.startswith("W_") else model.layers[layer][name]
    return float(module.weight.detach().std())


def test_code_settings_full_variant_is_excelformer() -> None:
    torch.manual_seed(0)
    original = ExcelFormer(d_numerical=N_FEATURES, d_out=1, categories=None, **TINY).eval()
    ours = tiny("spa_iai_glu", CODE).eval()
    a, b = original.state_dict(), ours.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a), "parameters differ from the authors' ExcelFormer"
    x = torch.randn(BATCH, N_FEATURES)
    with torch.no_grad():
        assert torch.allclose(original(x, None), ours(x, None), atol=1e-6), "outputs differ"


def check_iai(settings: dict, attenuated: list[str], kept: list[str]) -> None:
    """Compare weight std with / without IAI: about 100x smaller where attenuated, unchanged elsewhere.
    Pairs: iai vs baseline (vanilla FFN) and spa_iai_glu vs glu (GLU, which has no linear1)."""
    for with_name, without_name in [("iai", "baseline"), ("spa_iai_glu", "glu")]:
        with_iai, without = tiny(with_name, settings), tiny(without_name, settings)
        for name in attenuated + kept:
            if name == "linear1" and with_iai.glu:
                continue
            ratio = weight_std(without, name) / weight_std(with_iai, name)
            expected = (50, 200) if name in attenuated else (0.5, 2)
            assert expected[0] < ratio < expected[1], \
                f"{settings} {with_name}: {name} std ratio {ratio:.1f}, expected in {expected}"


def test_iai_scope_paper() -> None:
    check_iai(PAPER, attenuated=["W_q", "W_k", "W_v", "W_out"], kept=["linear0", "linear1"])


def test_iai_scope_code() -> None:
    check_iai(CODE, attenuated=["W_q", "W_k", "W_v", "linear0"], kept=["W_out", "linear1"])


def test_tokenizer() -> None:
    assert isinstance(tiny("baseline", PAPER).tokenizer, LinearTokenizer)
    assert isinstance(tiny("spa_iai", PAPER).tokenizer, LinearTokenizer)
    assert isinstance(tiny("glu", PAPER).tokenizer, Tokenizer)
    assert isinstance(tiny("spa_iai_glu", PAPER).tokenizer, Tokenizer)
    assert isinstance(tiny("baseline", CODE).tokenizer, Tokenizer)
    # linear tokenizer: token i depends only on feature i, linearly
    tokenizer = tiny("baseline", PAPER).tokenizer
    x = torch.randn(BATCH, N_FEATURES)
    expected = tokenizer.weight[None] * x[:, :, None] + tokenizer.bias[None]
    assert torch.allclose(tokenizer(x), expected)


def test_ffn_vs_glu() -> None:
    def ffn_params(layer):
        return sum(p.numel() for key in ["linear0", "linear1"] if key in layer for p in layer[key].parameters())
    for settings in [PAPER, CODE]:
        ffn, glu = tiny("baseline", settings).layers[0], tiny("glu", settings).layers[0]
        assert tuple(ffn["linear0"].weight.shape) == (D, D) and tuple(ffn["linear1"].weight.shape) == (D, D)
        assert "linear1" not in glu and tuple(glu["linear0"].weight.shape) == (2 * D, D)
        assert ffn_params(ffn) == ffn_params(glu) == 2 * D * D + 2 * D  # weights 2d^2 + biases 2d, both


def first_token_change(variant: str, settings: dict) -> float:
    """How much changing the last feature moves token 0 after the first attention."""
    model = tiny(variant, settings).eval()
    outputs = []
    hook = model.layers[0]["attention"].W_out.register_forward_hook(lambda m, i, o: outputs.append(o))
    x = torch.randn(BATCH, N_FEATURES)
    x2 = x.clone()
    x2[:, -1] += 3.0
    with torch.no_grad():
        model(x)
        model(x2)
    hook.remove()
    return float((outputs[0][:, 0] - outputs[1][:, 0]).abs().max())


def test_spa_mask() -> None:
    for settings in [PAPER, CODE]:
        assert first_token_change("spa", settings) == 0.0, "with SPA, feature 0 must not see the last feature"
        assert first_token_change("baseline", settings) > 0.0, "without SPA, feature 0 must see the last feature"


def test_all_variants_train_step() -> None:
    x, y = torch.randn(BATCH, N_FEATURES), torch.randn(BATCH)
    for settings in [PAPER, CODE]:
        for variant in config.ABLATION_VARIANTS:
            model = tiny(variant, settings).train()
            loss = torch.nn.functional.mse_loss(model(x, None), y)
            loss.backward()
            assert torch.isfinite(loss), (variant, settings)
            unused = [n for n, p in model.named_parameters() if p.grad is None]
            assert not unused, f"{variant} {settings}: parameters without gradient {unused}"


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"all {len(tests)} checks passed")
