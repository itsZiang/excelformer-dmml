"""Confirmation test for round 7: does the GBDT teacher residual help Feat-Mix on regression?

Fixed before the results were seen (README, "Kiểm chứng vòng 7"):
  primary test: on the 15 small regression datasets, 20 new seeds (1..20), relative improvement of
  fm_teacher_res over feat_mix in mean test RMSE at the epoch with the best validation score,
  Wilcoxon signed-rank test over the datasets, two-sided, alpha = 0.05.
Everything else printed here (sign test, per-dataset tests, top-k, vs the original) is secondary.

  python experiments/confirm.py <results folder>      # e.g. results/confirm or temp/confirm
"""
import argparse
import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

CHOSEN, TOPK = "test_score_at_best_validation", "test_score_topk_ensemble"
# (name, config, score field, reference config, reference field)
COMPARISONS = [
    ("PRIMARY  fm_teacher_res vs feat_mix", "fm_teacher_res", CHOSEN, "feat_mix", CHOSEN),
    ("fm_teacher_res+topk vs feat_mix+topk", "fm_teacher_res", TOPK, "feat_mix", TOPK),
    ("feat_mix vs original (Hid-Mix)", "feat_mix", CHOSEN, "original", CHOSEN),
    ("fm_teacher_res vs original (Hid-Mix)", "fm_teacher_res", CHOSEN, "original", CHOSEN),
    ("fm_teacher_res+topk vs topk", "fm_teacher_res", TOPK, "original", TOPK),
    ("fm_teacher_res+topk vs original", "fm_teacher_res", TOPK, "original", CHOSEN),
    ("topk vs original", "original", TOPK, "original", CHOSEN),
]


def load(root: Path) -> dict:
    """(config, dataset) -> seed -> record, for either layout (<root>/improve/<config> or <root>/<config>)."""
    runs = defaultdict(dict)
    for path in glob.glob(str(root / "**" / "seed_*.json"), recursive=True):
        record = json.load(open(path))
        if record.get("status") == "success" and record.get("metric") == "neg_rmse":
            runs[(record["config"], record["dataset"])][record["seed"]] = record
    return runs


def compare(runs: dict, datasets: list[str], config: str, field: str, ref: str, ref_field: str) -> dict:
    rows = []
    for dataset in datasets:
        mine, base = runs[(config, dataset)], runs[(ref, dataset)]
        seeds = sorted(set(mine) & set(base))
        if not seeds:
            continue
        # scores are -RMSE: higher is better
        x = np.array([mine[s][field] for s in seeds]); y = np.array([base[s][ref_field] for s in seeds])
        seed_p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
        rows.append(dict(dataset=dataset, n_seeds=len(seeds), rmse=-x.mean(), rmse_ref=-y.mean(),
                         rel=(x.mean() - y.mean()) / abs(y.mean()), seeds_better=int((x > y).sum()), seed_p=seed_p))
    rel = [r["rel"] for r in rows]
    better, worse = sum(g > 0 for g in rel), sum(g < 0 for g in rel)
    return dict(rows=rows, better=better, worse=worse, mean=st.mean(rel), median=st.median(rel),
                p=wilcoxon(rel).pvalue, sign_p=binomtest(better, better + worse).pvalue,
                seeds_better=sum(r["seeds_better"] for r in rows), seeds_total=sum(r["n_seeds"] for r in rows),
                sig_better=sum(r["seed_p"] < 0.05 and r["rel"] > 0 for r in rows),
                sig_worse=sum(r["seed_p"] < 0.05 and r["rel"] < 0 for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    runs = load(args.results)
    datasets = sorted({d for c, d in runs if c == "feat_mix"})
    seeds = sorted({s for (c, d), v in runs.items() for s in v})
    lines = [f"# Kiểm chứng vòng 7: {len(datasets)} bộ regression, seeds {seeds[0]}..{seeds[-1]} ({len(seeds)})", "",
             "RMSE (original units), relative improvement > 0 = better. Wilcoxon / sign test over datasets; "
             "'sig. per dataset' = datasets where the 20-seed paired Wilcoxon has p < 0.05.", "",
             "| comparison | better / worse | mean | median | Wilcoxon p | sign p | seed pairs better | sig. per dataset (better / worse) |",
             "|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"]
    results = {}
    for name, config, field, ref, ref_field in COMPARISONS:
        r = results[name] = compare(runs, datasets, config, field, ref, ref_field)
        lines.append(f"| {name} | {r['better']} / {r['worse']} | {r['mean']:+.2%} | {r['median']:+.2%} | {r['p']:.4f} | "
                     f"{r['sign_p']:.3f} | {r['seeds_better']}/{r['seeds_total']} | {r['sig_better']} / {r['sig_worse']} |")
    primary = results[COMPARISONS[0][0]]
    verdict = "CONFIRMED" if primary["p"] < 0.05 and primary["mean"] > 0 else "NOT CONFIRMED"
    lines += ["", f"**Primary test: {verdict}** (Wilcoxon p = {primary['p']:.4f}, alpha = 0.05).", ""]
    for name in [COMPARISONS[0][0], "fm_teacher_res vs original (Hid-Mix)"]:
        lines += [f"## {name}", "", "| dataset | RMSE | RMSE reference | rel. | seeds better | seed Wilcoxon p |", "|---|--:|--:|:-:|:-:|:-:|"]
        for row in sorted(results[name]["rows"], key=lambda r: -r["rel"]):
            lines.append(f"| {row['dataset']} | {row['rmse']:.4g} | {row['rmse_ref']:.4g} | {row['rel']:+.2%} | "
                         f"{row['seeds_better']}/{row['n_seeds']} | {row['seed_p']:.3f} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (args.results / "confirm.md").write_text(text + "\n")
    print(f"written to {args.results / 'confirm.md'}")


if __name__ == "__main__":
    main()
