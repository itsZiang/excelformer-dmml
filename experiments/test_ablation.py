"""Checks of ablation_model.py on a tiny model (CPU, a few seconds):  python experiments/test_ablation.py"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from ablation_model import AblationExcelFormer, build_ablation_model  # noqa: E402
from bin import ExcelFormer  # noqa: E402

N_FEATURES, D, BATCH = 5, 8, 4
TINY = {**config.MODEL, "d_token": D, "n_heads": 2, "n_layers": 2}


def tiny(variant: str, seed: int = 0) -> AblationExcelFormer:
    torch.manual_seed(seed)
    return build_ablation_model(variant, N_FEATURES, 1, **TINY)


def test_full_variant_is_excelformer() -> None:
    torch.manual_seed(0)
    original = ExcelFormer(d_numerical=N_FEATURES, d_out=1, categories=None, **TINY).eval()
    ours = tiny("spa_iai_glu").eval()
    a, b = original.state_dict(), ours.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a), "parameters differ from the authors' ExcelFormer"
    x = torch.randn(BATCH, N_FEATURES)
    with torch.no_grad():
        assert torch.allclose(original(x, None), ours(x, None), atol=1e-6), "outputs differ"


def test_iai_scales_init() -> None:
    def std(model, name):
        return float(getattr(model.layers[0]["attention"], name).weight.detach().std()) if name.startswith("W_") \
            else float(model.layers[0][name].weight.detach().std())
    with_iai, without = tiny("iai"), tiny("baseline")
    for name in ["W_q", "W_k", "W_v", "linear0"]:
        ratio = std(without, name) / std(with_iai, name)
        assert 50 < ratio < 200, f"{name}: std ratio {ratio:.1f}, expected about 100"
    for name in ["W_out", "linear1"]:  # not attenuated
        ratio = std(without, name) / std(with_iai, name)
        assert 0.5 < ratio < 2, f"{name}: std ratio {ratio:.1f}, expected about 1"


def test_ffn_vs_glu() -> None:
    def ffn_params(layer):
        return sum(p.numel() for key in ["linear0", "linear1"] if key in layer for p in layer[key].parameters())
    ffn, glu = tiny("baseline").layers[0], tiny("glu").layers[0]
    assert tuple(ffn["linear0"].weight.shape) == (D, D) and tuple(ffn["linear1"].weight.shape) == (D, D)
    assert "linear1" not in glu and tuple(glu["linear0"].weight.shape) == (2 * D, D)
    assert ffn_params(ffn) == ffn_params(glu) == 2 * D * D + 2 * D  # weights 2d^2 + biases 2d, both


def first_token_change(variant: str) -> float:
    """How much changing the last feature moves token 0 after the first attention."""
    model = tiny(variant).eval()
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
    assert first_token_change("spa") == 0.0, "with SPA, feature 0 must not see the last feature"
    assert first_token_change("baseline") > 0.0, "without SPA, feature 0 must see the last feature"


def test_all_variants_train_step() -> None:
    x, y = torch.randn(BATCH, N_FEATURES), torch.randn(BATCH)
    for variant in config.ABLATION_VARIANTS:
        model = tiny(variant).train()
        loss = torch.nn.functional.mse_loss(model(x, None), y)
        loss.backward()
        assert torch.isfinite(loss), variant


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"all {len(tests)} checks passed")
