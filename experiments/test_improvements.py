"""Checks of improvements.py on tiny inputs (CPU, a few seconds):  python experiments/test_improvements.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.special
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import improvements  # noqa: E402
from bin import ExcelFormer  # noqa: E402

N_FEATURES, D, BATCH = 5, 8, 4
TINY = {"d_token": D, "n_heads": 2, "n_layers": 2}


def test_glu_model_is_excelformer() -> None:
    torch.manual_seed(0)
    original = ExcelFormer(d_numerical=N_FEATURES, d_out=1, categories=None, **{**config.MODEL, **TINY})
    torch.manual_seed(0)
    ours = improvements.build_model(N_FEATURES, 1, tokenizer="glu", **TINY)
    a, b = original.state_dict(), ours.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_periodic_tokenizer() -> None:
    torch.manual_seed(0)
    model = improvements.build_model(N_FEATURES, 1, tokenizer="periodic", periodic_frequencies=6, **TINY)
    tokenizer = model.tokenizer
    assert isinstance(tokenizer, improvements.PeriodicTokenizer)
    assert tuple(tokenizer.frequencies.shape) == (N_FEATURES, 6)
    assert tuple(tokenizer.weight.shape) == (N_FEATURES, 12, D)
    x = torch.randn(BATCH, N_FEATURES)
    tokens = tokenizer(x)
    assert tuple(tokens.shape) == (BATCH, N_FEATURES, D) and bool((tokens >= 0).all())  # ReLU
    # by hand for feature 2
    v = 2 * np.pi * tokenizer.frequencies[2][None] * x[:, 2:3]
    expected = torch.relu(torch.cat([torch.cos(v), torch.sin(v)], -1) @ tokenizer.weight[2] + tokenizer.bias[2])
    assert torch.allclose(tokens[:, 2], expected, atol=1e-6)
    # token i depends on feature i only
    x2 = x.clone()
    x2[:, 3] += 1.0
    changed = (tokenizer(x2) - tokens).abs().amax(dim=(0, 2)) > 0
    assert changed.tolist() == [False, False, False, True, False]
    # the whole model trains, mixup included (Feat-Mix / Hid-Mix act on the tokens)
    for mtype in ["feat_mix", "hidden_mix"]:
        out, _, _ = model(x, None, mixup=True, beta=0.5, mtype=mtype)
        out.sum().backward()
    assert tokenizer.frequencies.grad is not None and tokenizer.weight.grad is not None


def test_weight_ema() -> None:
    model = torch.nn.Linear(3, 2)
    start = [p.detach().clone() for p in model.parameters()]
    ema = improvements.WeightEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)  # first update: decay warmed up to min(0.9, 1/10) = 0.1
    for p0, p_ema in zip(start, ema.model.parameters()):
        assert torch.allclose(p_ema, 0.1 * p0 + 0.9 * (p0 + 1.0))
    for _ in range(200):  # later the decay is 0.9: the average converges to the current weights
        ema.update(model)
    assert ema.n_updates == 201
    for p0, p_ema in zip(start, ema.model.parameters()):
        assert torch.allclose(p_ema, p0 + 1.0, atol=1e-5)
    assert all(not p.requires_grad for p in ema.model.parameters())


def test_ensemble_predictions() -> None:
    a, b = np.array([0.0, 2.0]), np.array([2.0, -2.0])
    binary = improvements.ensemble_predictions([a, b], "binclass")
    assert np.allclose(scipy.special.expit(binary), (scipy.special.expit(a) + scipy.special.expit(b)) / 2)
    assert np.allclose(improvements.ensemble_predictions([a, b], "regression"), [1.0, 0.0])
    logits = [np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 3.0, 0.0]])]
    multi = improvements.ensemble_predictions(logits, "multiclass")
    expected = (scipy.special.softmax(logits[0], -1) + scipy.special.softmax(logits[1], -1)) / 2
    assert np.allclose(np.exp(multi), expected)


def test_topk_keeps_best() -> None:
    top = improvements.TopK(2)
    for epoch, val in enumerate([0.5, 0.9, 0.7, 0.9, 0.1], 1):
        top.add(val, epoch, np.array([float(epoch)]), np.array([float(epoch)]))
    assert [item[1] for item in top.items] == [2, 4]  # best two; on ties the earlier epoch first


def test_hybrid_tokenizer() -> None:
    torch.manual_seed(0)
    glu_model = improvements.build_model(N_FEATURES, 1, tokenizer="glu", **TINY)
    torch.manual_seed(0)
    model = improvements.build_model(N_FEATURES, 1, tokenizer="hybrid", periodic_frequencies=6, **TINY)
    tokenizer = model.tokenizer
    assert isinstance(tokenizer, improvements.HybridTokenizer) and tokenizer.n_tokens == N_FEATURES
    # the GLU part is the original tokenizer, same initialization
    assert all(torch.equal(a, b) for a, b in zip(tokenizer.glu.parameters(), glu_model.tokenizer.parameters()))
    # one linear layer shared by all features: 2 * 6 * D + D parameters, plus N_FEATURES * 6 frequencies
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in glu_model.parameters())
    assert extra == 2 * 6 * D + D + N_FEATURES * 6
    x = torch.randn(BATCH, N_FEATURES)
    with torch.no_grad():
        tokenizer.linear.weight.zero_()
        tokenizer.linear.bias.zero_()
    assert torch.allclose(tokenizer(x), glu_model.tokenizer(x))  # periodic branch off -> GLU tokens
    with torch.no_grad():
        tokenizer.linear.bias.fill_(1.0)
    assert torch.allclose(tokenizer(x), glu_model.tokenizer(x) + 1.0)
    out, _, _ = model(x, None, mixup=True, beta=0.5, mtype="hidden_mix")
    out.sum().backward()
    assert tokenizer.linear.weight.grad is not None and tokenizer.glu.weight.grad is not None


def test_capped_batch_size() -> None:
    assert improvements.capped_batch_size(512, 300, 1) == 512
    assert improvements.capped_batch_size(512, 300, 4) == 75           # ceil(300 / 4)
    assert improvements.capped_batch_size(512, 301, 4) == 76           # still 4 steps: 76 76 76 73
    assert improvements.capped_batch_size(128, 5000, 4) == 128         # already many steps
    for n in [61, 64, 100, 196, 640]:
        b = improvements.capped_batch_size(512, n, 4)
        assert -(-n // b) >= 4


def test_c_mixup_partners() -> None:
    torch.manual_seed(0)
    y = torch.tensor([0.0, 0.05, 3.0, 3.05, -3.0, -3.05])
    counts = torch.zeros(6, 6)
    for _ in range(200):
        partners = improvements.c_mixup_partners(y, bandwidth=0.5)
        counts[torch.arange(6), partners] += 1
    assert counts.diagonal().sum() == 0                                # never itself
    assert (counts.argmax(1) == torch.tensor([1, 0, 3, 2, 5, 4])).all()  # the closest label
    assert improvements.c_mixup_partners(torch.tensor([1.0]), 0.5).tolist() == [0]


def test_hidden_mix_forward_matches_authors_hid_mix() -> None:
    torch.manual_seed(0)
    model = improvements.build_model(N_FEATURES, 1, **TINY).eval()  # eval: no dropout randomness
    x = torch.randn(BATCH, N_FEATURES)
    torch.manual_seed(1)
    expected, lam, shuffled = model(x, None, mixup=True, beta=0.5, mtype="hidden_mix")
    torch.manual_seed(1)  # same Beta and mask draws; partners = the authors' permutation
    ours, our_lam, partners = improvements.hidden_mix_forward(model, x, 0.5, shuffled)
    assert torch.equal(partners, shuffled) and torch.allclose(lam, our_lam) and torch.allclose(ours, expected)
    assert not model.tokenizer._forward_hooks  # the hook is removed


def test_categorical_encoding_without_leakage() -> None:
    import data_utils
    from category_encoders import CatBoostEncoder
    rng = np.random.default_rng(0)
    X_cat = {split: rng.integers(0, 4, size=(n, 2)).astype(str).astype(object)
             for split, n in [("train", 40), ("val", 10), ("test", 10)]}
    y = rng.integers(0, 2, size=40).astype(float)
    # "catboost" is the authors' code: fit on train, transform every split without y
    authors = CatBoostEncoder(cols=[0, 1], return_df=False).fit(X_cat["train"], y)
    ours = data_utils.encode_categorical(X_cat, y, classification=True, encoding="catboost")
    for split in X_cat:
        assert np.allclose(ours[split], authors.transform(X_cat[split]))
    oof = data_utils.encode_categorical(X_cat, y, classification=True, encoding="catboost_oof")
    assert np.allclose(oof["val"], ours["val"]) and np.allclose(oof["test"], ours["test"])  # unchanged
    assert not np.allclose(oof["train"], ours["train"])
    # leakage: flipping the label of training row 0 changes its own encoding with "catboost" only
    y_flipped = y.copy()
    y_flipped[0] = 1 - y_flipped[0]
    leaky = data_utils.encode_categorical(X_cat, y_flipped, classification=True, encoding="catboost")
    assert not np.allclose(leaky["train"][0], ours["train"][0])
    # (same folds as long as the class counts allow it; compare row 0 only if its fold is unchanged)
    clean = data_utils.encode_categorical(X_cat, y_flipped, classification=False, encoding="catboost_oof")
    clean_ref = data_utils.encode_categorical(X_cat, y, classification=False, encoding="catboost_oof")
    assert np.allclose(clean["train"][0], clean_ref["train"][0])  # KFold: folds do not depend on y


def test_cat_oof_runs_only_with_categorical_features() -> None:
    import data_utils
    import improve
    names = [n for n in config.GROUPS["small"] if improve.runs_on("cat_oof", "small", n)]
    assert len(names) == sum(bool(data_utils.read_info("small", n).get("n_cat_features"))
                             for n in config.GROUPS["small"]) == 22
    data = data_utils.load_dataset("small", "Store Data Performance")
    data_oof = data_utils.load_dataset("small", "Store Data Performance", cat_encoding="catboost_oof")
    assert data.X["train"].shape == data_oof.X["train"].shape
    assert torch.equal(data.y["train"], data_oof.y["train"])


def test_average_weights_and_topk_weights() -> None:
    states = [{"w": torch.tensor([1.0, 3.0]), "n": torch.tensor([7])},
              {"w": torch.tensor([3.0, 5.0]), "n": torch.tensor([9])}]
    avg = improvements.average_weights(states)
    assert torch.equal(avg["w"], torch.tensor([2.0, 4.0])) and torch.equal(avg["n"], torch.tensor([7]))
    model, top, top_w = torch.nn.Linear(2, 1), improvements.TopK(2), improvements.TopKWeights(2)
    for epoch, val in enumerate([0.5, 0.9, 0.7, 0.9, 0.1], 1):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        top.add(val, epoch, np.zeros(1), np.zeros(1))
        top_w.add(val, epoch, model)
    assert [i[1] for i in top_w.items] == [i[1] for i in top.items] == [2, 4]  # same epochs as TopK
    assert [float(i[2]["weight"][0, 0]) for i in top_w.items] == [2.0, 4.0]  # copies, not references


def test_weight_soup_in_fit() -> None:
    import data_utils
    import train
    data = data_utils.load_dataset("small", "bodyfat")
    data.X["train"], data.y["train"] = data.X["train"][:48], data.y["train"][:48]

    def run(**kwargs) -> dict:
        train.seed_everything(0)
        model = improvements.build_model(data.X["train"].shape[1], data.d_out, **TINY).to(train.DEVICE)
        return train.fit(model, data, 16, "hidden_mix", 0.5, max_epochs=6, patience=10, **kwargs)

    plain, soup = run(), run(weight_soup=3, topk=3)
    assert [h["val"] for h in plain["history"]] == [h["val"] for h in soup["history"]]  # training unchanged
    assert soup["soup_epochs"] == soup["topk_epochs"] and soup["greedy_soup_epochs"][0] == soup["best_epoch"]
    assert len(soup["greedy_soup_epochs"]) >= 1 and soup["val_score_greedy_soup"] >= soup["best_validation_score"]
    one = run(weight_soup=1)  # a soup of one checkpoint is the best epoch itself
    assert abs(one["test_score_uniform_soup"] - one["test_score_at_best_validation"]) < 1e-6
    assert abs(one["test_score_greedy_soup"] - one["test_score_at_best_validation"]) < 1e-6


def test_piecewise_linear_encoding() -> None:
    bins = [torch.tensor([0.0, 1.0, 2.0, 4.0]), torch.tensor([5.0]), torch.tensor([0.0, 1.0])]
    encoding = improvements.PiecewiseLinearEncoding(bins)
    x = torch.tensor([[-1.0, 5.0, -1.0], [0.5, 5.0, 0.5], [1.5, 5.0, 2.0], [3.0, 5.0, 0.0], [5.0, 5.0, 1.0]])
    e = encoding(x)
    assert tuple(e.shape) == (5, 3, 3)
    expected = torch.tensor([[-1.0, 0, 0], [0.5, 0, 0], [1, 0.5, 0], [1, 1, 0.5], [1, 1, 1.5]])
    assert torch.allclose(e[:, 0], expected)                # first bin open below, last open above
    assert torch.equal(e[:, 1], torch.zeros(5, 3))          # constant feature: no encoding
    assert torch.allclose(e[:, 2, 0], torch.tensor([-1.0, 0.5, 2.0, 0.0, 1.0]))  # one bin: linear
    assert torch.equal(e[:, 2, 1:], torch.zeros(5, 2))      # padding
    computed = improvements.compute_bins(torch.tensor([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]), n_bins=3)
    assert torch.allclose(computed[0], torch.tensor([0.0, 1.0, 2.0, 3.0])) and computed[1].tolist() == [1.0]
    # quantiles that differ in float64 but not in float32 must not give a zero-width bin
    close = torch.tensor([[1.0], [1.0 + 1e-12], [2.0]], dtype=torch.float64)
    edges = improvements.compute_bins(close, n_bins=4)[0]
    assert bool((edges[1:] - edges[:-1] > 0).all())


def test_ple_model_starts_as_original() -> None:
    torch.manual_seed(0)
    X = torch.randn(30, N_FEATURES)
    torch.manual_seed(1)
    original = improvements.build_model(N_FEATURES, 1, **TINY).eval()
    torch.manual_seed(1)
    model = improvements.build_model(N_FEATURES, 1, tokenizer="ple", bins=improvements.compute_bins(X, 8),
                                     **TINY).eval()
    assert isinstance(model.tokenizer, improvements.PLETokenizer) and model.tokenizer.n_tokens == N_FEATURES
    assert torch.allclose(model(X, None), original(X, None))  # zero-initialized PLE branch
    model.train()
    out, _, _ = model(X, None, mixup=True, beta=0.5, mtype="hidden_mix")
    out.sum().backward()
    assert model.tokenizer.weight.grad is not None and model.tokenizer.weight.grad.abs().sum() > 0


def test_hl_gauss() -> None:
    y_train = torch.linspace(-2, 2, 50)
    hl = improvements.HLGauss(y_train, n_bins=51)
    y = torch.tensor([-1.5, 0.0, 0.7])
    target = hl.target(y)
    assert tuple(target.shape) == (3, 51) and torch.allclose(target.sum(1), torch.ones(3))
    assert torch.allclose(hl.predict(torch.log(target)), y, atol=1e-3)  # expected value of the target
    logits = torch.zeros(3, 51, requires_grad=True)
    loss = hl.loss(logits, y)
    loss.backward()
    assert loss > 0 and logits.grad is not None
    assert hl.loss(torch.log(target.clamp_min(1e-12)), y) < hl.loss(torch.zeros(3, 51), y)  # lower at the target
    lam = torch.tensor([1.0, 0.0, 0.5])
    mixed = hl.loss(logits, y, lam, y.flip(0))
    assert torch.isfinite(mixed)


def test_hl_gauss_in_fit() -> None:
    import data_utils
    import train
    data = data_utils.load_dataset("small", "bodyfat")
    data.X["train"], data.y["train"] = data.X["train"][:48], data.y["train"][:48]
    train.seed_everything(0)
    model = improvements.build_model(data.X["train"].shape[1], 51, **TINY).to(train.DEVICE)
    result = train.fit(model, data, 16, "hidden_mix", 0.5, max_epochs=3, patience=10, hl_gauss_bins=51, topk=2)
    assert np.isfinite(result["test_score_at_best_validation"]) and result["test_score_at_best_validation"] < 0
    assert np.isfinite(result["test_score_topk_ensemble"])


def test_sam_step() -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    x, y = torch.randn(8, 3), torch.randn(8)
    loss_of = lambda: ((model(x).squeeze(1) - y) ** 2).mean()  # noqa: E731
    w0 = [p.detach().clone() for p in model.parameters()]
    rho, lr = 0.1, 0.5
    # by hand: gradient at w + rho * g / ||g||, applied from w
    loss_of().backward()
    g = [p.grad.clone() for p in model.parameters()]
    norm = torch.sqrt(sum((gi ** 2).sum() for gi in g))
    with torch.no_grad():
        for p, gi in zip(model.parameters(), g):
            p.add_(rho * gi / norm)
    model.zero_grad()
    loss_of().backward()
    g_sam = [p.grad.clone() for p in model.parameters()]
    expected = [w - lr * gs for w, gs in zip(w0, g_sam)]
    # with sam_step and plain SGD
    with torch.no_grad():
        for p, w in zip(model.parameters(), w0):
            p.copy_(w)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    optimizer.zero_grad()
    loss_of().backward()
    improvements.sam_step(model, optimizer, rho, loss_of)
    assert all(torch.allclose(p, e, atol=1e-6) for p, e in zip(model.parameters(), expected))


def test_sam_and_val_loss_in_fit() -> None:
    import data_utils
    import train
    results = {}
    for name in ["bodyfat", "Real Estate DataSet"]:
        data = data_utils.load_dataset("small", name)
        data.X["train"], data.y["train"] = data.X["train"][:48], data.y["train"][:48]

        def run(**kwargs) -> dict:
            train.seed_everything(0)
            model = improvements.build_model(data.X["train"].shape[1], data.d_out, **TINY).to(train.DEVICE)
            return train.fit(model, data, 16, "hidden_mix", 0.5, max_epochs=5, patience=10, **kwargs)

        plain, tiny_sam, sam = run(), run(sam_rho=1e-9), run(sam_rho=0.05)
        # rho ~ 0: the second pass sees the same Hid-Mix / dropout draws, so SAM = plain training
        assert all(abs(a["val"] - b["val"]) < 1e-4 for a, b in zip(plain["history"], tiny_sam["history"]))
        assert [h["val"] for h in sam["history"]] != [h["val"] for h in plain["history"]]
        assert all(np.isfinite(h["val_loss"]) for h in sam["history"])
        results[name] = plain
    reg, clf = results["bodyfat"], results["Real Estate DataSet"]
    # regression: MSE and RMSE pick the same epoch
    assert reg["best_epoch_val_loss"] == reg["best_epoch"]
    assert reg["test_score_at_best_val_loss"] == reg["test_score_at_best_validation"]
    best = min(range(len(clf["history"])), key=lambda i: clf["history"][i]["val_loss"])
    assert clf["best_epoch_val_loss"] == best + 1
    assert clf["test_score_at_best_val_loss"] == clf["history"][best]["test"]


def test_teacher_targets() -> None:
    torch.manual_seed(0)
    X = torch.randn(80, 4)
    y_reg = X[:, 0] * X[:, 1] + 0.1 * torch.randn(80)
    y_bin = (X[:, 0] * X[:, 1] > 0).float()
    x, shuffled = X[:6], torch.tensor([1, 2, 3, 4, 5, 0])
    weights = torch.full((4,), 0.25)  # Feat-Mix lambda = share of (MI-weighted) features kept
    for task, y in [("regression", y_reg), ("binclass", y_bin)]:
        teacher = improvements.GBDTTeacher(X, y, task)
        out = teacher(x)
        assert tuple(out.shape) == (6,) and torch.isfinite(out).all()
        if task == "binclass":
            assert bool(((out >= 0) & (out <= 1)).all())
        keep_all, keep_none = torch.ones(6, 4, dtype=torch.bool), torch.zeros(6, 4, dtype=torch.bool)
        for masks, expected in [(keep_all, y[:6]), (keep_none, y[:6][shuffled])]:
            lam = (weights * masks).sum(1)
            residual = improvements.teacher_targets(teacher, "residual", x, masks, shuffled, lam, y[:6])
            assert torch.allclose(residual, expected, atol=1e-5)  # nothing mixed: the true label
        masks = torch.tensor([[True, False, True, False]] * 6)
        lam = (weights * masks).sum(1)
        label = improvements.teacher_targets(teacher, "label", x, masks, shuffled, lam, y[:6])
        assert torch.allclose(label, teacher(torch.where(masks, x, x[shuffled])))
        residual = improvements.teacher_targets(teacher, "residual", x, masks, shuffled, lam, y[:6])
        linear = lam * y[:6] + (1 - lam) * y[:6][shuffled]
        correction = label - (lam * teacher(x) + (1 - lam) * teacher(x[shuffled]))
        expected = linear + correction
        assert torch.allclose(residual, expected.clamp(0, 1) if task == "binclass" else expected, atol=1e-5)


def test_teacher_in_fit() -> None:
    import data_utils
    import train
    for name in ["bodyfat", "Real Estate DataSet"]:
        data = data_utils.load_dataset("small", name)
        data.X["train"], data.y["train"] = data.X["train"][:48], data.y["train"][:48]

        def run(**kwargs) -> dict:
            train.seed_everything(0)
            model = improvements.build_model(data.X["train"].shape[1], data.d_out, **TINY).to(train.DEVICE)
            return train.fit(model, data, 16, "feat_mix", 0.5, max_epochs=4, patience=10, **kwargs)

        plain, label, residual = run(), run(mix_teacher="label"), run(mix_teacher="residual")
        for r in (label, residual):
            assert np.isfinite(r["test_score_at_best_validation"]) and r["mix_teacher"]
            assert [h["loss"] for h in r["history"]] != [h["loss"] for h in plain["history"]]


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"all {len(tests)} checks passed")
