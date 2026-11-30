"""Compare ExcelFormer + TabM-mini results against baseline ExcelFormer on the small datasets.

Reads per-seed results from ``baseline_dir/<group>/<mix_type>/<dataset>/seed_*.json`` and
``improved_dir/<group>/<mix_type>/<dataset>/seed_*.json``, matches common seeds per dataset,
and writes:
    <improved_dir>/summary_vs_baseline.md
    <improved_dir>/summary_vs_baseline.csv
    <improved_dir>/summary_vs_baseline.json

Usage:
    python experiments/compare_baseline.py --baseline experiments/results/baseline \
        --improved experiments/results/tabm_mini --group small
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import evaluate  # noqa: E402


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, std


def _read_seed_records(folder: Path, group: str) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    if not folder.is_dir():
        return records
    for path in sorted(folder.glob("seed_*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("status") != "success":
            continue
        seed = int(record["seed"])
        records[seed] = {
            "score": evaluate.run_score(record, group),
            "metric": record.get("metric"),
            "n_parameters": record.get("n_parameters"),
            "seconds": record.get("seconds"),
        }
    return records


def _wilcoxon_p(values: list[float]) -> float | None:
    if len(values) < 2 or not any(v != 0.0 for v in values):
        return None
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(values).pvalue)
    except (ImportError, ValueError):
        return None


def _sign_test_p(wins: int, losses: int) -> float | None:
    """Two-sided sign test: are wins and losses (ties dropped) equally likely?"""
    if wins + losses == 0:
        return None
    try:
        from scipy.stats import binomtest
        return float(binomtest(wins, wins + losses, 0.5).pvalue)
    except ImportError:
        return None


def _std_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Seed-to-seed stability: on how many datasets the std got smaller, and is that systematic."""
    pairs = [(r["baseline_std"], r["improved_std"]) for r in rows if r["n_seeds"] > 1]
    pairs = [(b, i) for b, i in pairs if b > 0 and i > 0]
    if not pairs:
        return {"std_smaller": 0, "std_compared": 0, "median_std_change_pct": None, "std_wilcoxon_p": None}
    log_ratios = [math.log(i / b) for b, i in pairs]
    return {
        "std_smaller": sum(1 for b, i in pairs if i < b),
        "std_compared": len(pairs),
        "median_std_change_pct": (math.exp(statistics.median(log_ratios)) - 1.0) * 100.0,
        "std_wilcoxon_p": _wilcoxon_p(log_ratios),
    }


def _subset_stats(rows: list[dict[str, Any]], paper_col: str | None) -> dict[str, Any] | None:
    if not rows:
        return None
    n = len(rows)
    wins = sum(1 for r in rows if r["outcome"] == "WIN")
    ties = sum(1 for r in rows if r["outcome"] == "TIE")
    losses = sum(1 for r in rows if r["outcome"] == "LOSS")

    base_ranks = [r["baseline_rank"] for r in rows]
    imp_ranks = [r["improved_rank"] for r in rows]
    base_rank_mean, base_rank_std = _mean_std(base_ranks)
    imp_rank_mean, imp_rank_std = _mean_std(imp_ranks)

    rel_gains = [r["rel_gain_pct"] for r in rows]
    deltas = [r["delta_score"] for r in rows]
    base_means = [r["baseline_mean"] for r in rows]
    imp_means = [r["improved_mean"] for r in rows]

    stats: dict[str, Any] = {
        "n_datasets": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": wins / n * 100.0,
        "baseline_rank_mean": base_rank_mean,
        "baseline_rank_std": base_rank_std,
        "improved_rank_mean": imp_rank_mean,
        "improved_rank_std": imp_rank_std,
        "mean_rel_gain_pct": sum(rel_gains) / n,
        "median_rel_gain_pct": statistics.median(rel_gains),
        "wilcoxon_p": _wilcoxon_p(rel_gains),
        "sign_test_p": _sign_test_p(wins, losses),
        "seed_pairs_better": sum(r["seeds_better_n"] for r in rows),
        "seed_pairs": sum(r["n_seeds"] for r in rows),
        "worst_rel_gain_pct": min(rel_gains),
        "best_rel_gain_pct": max(rel_gains),
        **_std_stats(rows),
        "mean_baseline_score": sum(base_means) / n,
        "mean_improved_score": sum(imp_means) / n,
        "mean_delta_score": sum(deltas) / n,
        "median_delta_score": statistics.median(deltas),
    }
    if paper_col is not None:
        with_paper = [r for r in rows if r["paper"] is not None]
        if with_paper:
            stats["baseline_ge_paper"] = sum(1 for r in with_paper if r["baseline_mean"] >= r["paper"])
            stats["improved_ge_paper"] = sum(1 for r in with_paper if r["improved_mean"] >= r["paper"])
            stats["n_with_paper"] = len(with_paper)
    return stats


def compare_dirs(
    baseline_dir: Path,
    improved_dir: Path,
    group: str = "small",
    mix_types: list[str] | None = None,
    expected_seeds: int = len(config.SEEDS),
) -> dict[str, Any]:
    """Compare improved runs against baseline runs for each mix type."""
    if mix_types is None:
        mix_types = list(config.MIX_TYPES)
    # Show default TabM-friendly / paper order while respecting configured mix_types
    ordered_mix = [m for m in ["hidden_mix", "feat_mix", "none", "niave_mix"] if m in mix_types]
    for m in mix_types:
        if m not in ordered_mix:
            ordered_mix.append(m)

    paper = evaluate.read_paper(group) if (config.PAPER_RESULTS_DIR / f"{group}.csv").exists() else {}
    dataset_names = config.GROUPS[group]

    summary: dict[str, Any] = {
        "group": group,
        "baseline_dir": str(baseline_dir),
        "improved_dir": str(improved_dir),
        "expected_seeds": expected_seeds,
        "mix_types": {},
    }

    for mix_type in ordered_mix:
        rows: list[dict[str, Any]] = []
        missing_in_baseline: list[str] = []
        missing_in_improved: list[str] = []
        base_params: list[int] = []
        imp_params: list[int] = []
        base_secs: list[float] = []
        imp_secs: list[float] = []

        for name in dataset_names:
            base_recs = _read_seed_records(baseline_dir / group / mix_type / name, group)
            imp_recs = _read_seed_records(improved_dir / group / mix_type / name, group)
            if not imp_recs and not base_recs:
                continue
            if not base_recs:
                missing_in_baseline.append(name)
                continue
            if not imp_recs:
                missing_in_improved.append(name)
                continue
            common_seeds = sorted(set(base_recs) & set(imp_recs))
            if not common_seeds:
                missing_in_baseline.append(name)
                continue

            metric = imp_recs[common_seeds[0]]["metric"] or paper.get(name, {}).get("metric") or "roc_auc"
            is_reg = metric == "neg_rmse"
            base_scores = [base_recs[s]["score"] for s in common_seeds]
            imp_scores = [imp_recs[s]["score"] for s in common_seeds]
            base_mean, base_std = _mean_std(base_scores)
            imp_mean, imp_std = _mean_std(imp_scores)

            if is_reg:
                base_disp = -base_mean
                imp_disp = -imp_mean
                delta_score = imp_mean - base_mean  # RMSE_base - RMSE_imp (>0 means RMSE reduced)
                rel_gain_pct = (base_disp - imp_disp) / max(abs(base_disp), 1e-12) * 100.0
                display_metric = "RMSE"
            else:
                base_disp = base_mean
                imp_disp = imp_mean
                delta_score = imp_mean - base_mean
                rel_gain_pct = delta_score / max(abs(base_mean), 1e-12) * 100.0
                display_metric = "ROC AUC" if metric == "roc_auc" else "Accuracy"

            if imp_mean > base_mean:
                outcome, base_rank, imp_rank = "WIN", 2.0, 1.0
            elif imp_mean < base_mean:
                outcome, base_rank, imp_rank = "LOSS", 1.0, 2.0
            else:
                outcome, base_rank, imp_rank = "TIE", 1.5, 1.5

            seeds_better = sum(1 for s in common_seeds if imp_recs[s]["score"] > base_recs[s]["score"])

            for s in common_seeds:
                if base_recs[s]["n_parameters"] is not None:
                    base_params.append(int(base_recs[s]["n_parameters"]))
                if imp_recs[s]["n_parameters"] is not None:
                    imp_params.append(int(imp_recs[s]["n_parameters"]))
                if base_recs[s]["seconds"] is not None:
                    base_secs.append(float(base_recs[s]["seconds"]))
                if imp_recs[s]["seconds"] is not None:
                    imp_secs.append(float(imp_recs[s]["seconds"]))

            paper_val = paper.get(name, {}).get(mix_type) if mix_type in ("feat_mix", "hidden_mix") else None
            rows.append({
                "dataset": name,
                "task": "regression" if is_reg else "classification",
                "metric": metric,
                "display_metric": display_metric,
                "n_seeds": len(common_seeds),
                "baseline_mean": base_mean,
                "baseline_std": base_std,
                "improved_mean": imp_mean,
                "improved_std": imp_std,
                "baseline_display": base_disp,
                "improved_display": imp_disp,
                "delta_score": delta_score,
                "rel_gain_pct": rel_gain_pct,
                "seeds_better": f"{seeds_better}/{len(common_seeds)}",
                "seeds_better_n": seeds_better,
                "outcome": outcome,
                "baseline_rank": base_rank,
                "improved_rank": imp_rank,
                "paper": paper_val,
            })

        if not rows and not missing_in_baseline and not missing_in_improved:
            continue

        paper_col = evaluate.PAPER_COLUMNS.get(group, {}).get(mix_type)
        clf_rows = [r for r in rows if r["task"] == "classification"]
        reg_rows = [r for r in rows if r["task"] == "regression"]

        cost: dict[str, Any] = {}
        if base_params and imp_params:
            bp = sum(base_params) / len(base_params)
            ip = sum(imp_params) / len(imp_params)
            cost["baseline_mean_params"] = bp
            cost["improved_mean_params"] = ip
            cost["params_increase_pct"] = (ip - bp) / max(bp, 1.0) * 100.0
        if base_secs and imp_secs:
            bs = sum(base_secs) / len(base_secs)
            isec = sum(imp_secs) / len(imp_secs)
            cost["baseline_mean_seconds"] = bs
            cost["improved_mean_seconds"] = isec
            cost["runtime_ratio"] = isec / max(bs, 1e-6)

        summary["mix_types"][mix_type] = {
            "paper_column": paper_col,
            "n_matched_datasets": len(rows),
            "missing_in_baseline": missing_in_baseline,
            "missing_in_improved": missing_in_improved,
            "overall": _subset_stats(rows, paper_col),
            "classification": _subset_stats(clf_rows, paper_col),
            "regression": _subset_stats(reg_rows, paper_col),
            "cost": cost,
            "rows": rows,
        }

    return summary


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "-"
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_val(v: float, metric: str) -> str:
    return f"{v:.4g}" if metric == "neg_rmse" else f"{v:.4f}"


def _fmt_delta(v: float, metric: str) -> str:
    return f"{v:+.4g}" if metric == "neg_rmse" else f"{v:+.4f}"


def _verdict(ov: dict[str, Any], alpha: float = 0.05) -> str:
    """One plain sentence on size and significance of the gain, and on stability."""
    p, median = ov["wilcoxon_p"], ov["median_rel_gain_pct"]
    if p is None:
        score = "chưa đủ dữ liệu để kiểm định."
    elif p < alpha and median > 0:
        size = "nhỏ" if median < 1.0 else "rõ"
        score = f"tốt hơn có ý nghĩa thống kê (p = {_fmt_p(p)} < {alpha}), mức cải thiện điển hình {size} " \
                f"(median {median:+.2f}%)."
    elif p < alpha:
        score = f"**kém hơn** có ý nghĩa thống kê (p = {_fmt_p(p)}, median {median:+.2f}%)."
    else:
        score = f"khác biệt **không có ý nghĩa thống kê** (p = {_fmt_p(p)} ≥ {alpha}, median {median:+.2f}%)."
    sp = ov["std_wilcoxon_p"]
    if sp is not None and sp < alpha:
        direction = "ổn định hơn" if ov["median_std_change_pct"] < 0 else "kém ổn định hơn"
        stability = f" Giữa các seed, TabM-mini {direction} có ý nghĩa (std p = {_fmt_p(sp)})."
    elif sp is not None:
        stability = f" Độ ổn định giữa các seed không khác biệt có ý nghĩa (std p = {_fmt_p(sp)})."
    else:
        stability = ""
    return f"Điểm số: {score}{stability}"


def to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# So sánh ExcelFormer + TabM-mini vs ExcelFormer Baseline (`{summary['group']}`)",
        "",
        f"- **Baseline:** `{summary['baseline_dir']}`",
        f"- **TabM-mini:** `{summary['improved_dir']}`",
        "- **Độ đo gốc:** ROC AUC / Accuracy (`↑` cao hơn tốt hơn); Regression dùng RMSE (`↓` thấp hơn tốt hơn, "
        "nên `% Cải thiện` dương nghĩa là **giảm RMSE**, còn `Δ Score` dương nghĩa là **tốt hơn baseline**).",
        "",
    ]

    matched_any = any(part["n_matched_datasets"] > 0 for part in summary["mix_types"].values())
    if not matched_any:
        lines += [
            "> **Chưa có cặp kết quả đối chiếu nào với baseline.**",
            "> Hãy chạy `bash experiments/run_tabm.sh` (bước 1 train ExcelFormer gốc), "
            "sau đó chạy lại `python experiments/compare_baseline.py` để xem bảng so sánh.",
            "",
        ]
        return "\n".join(lines)

    lines += [
        "## 1. Tổng hợp mức cải thiện so với Baseline",
        "",
        "| Mix Type | Số tập khớp | Win / Tie / Loss | Avg Rank (Base → TabM) | Mean % Cải thiện | Median % Cải thiện | "
        "Clf: Δ AUC (trung bình) | Reg: % giảm RMSE (TB / Median) | Wilcoxon p (all) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mix_type, part in summary["mix_types"].items():
        ov = part["overall"]
        if ov is None:
            continue
        clf = part["classification"]
        reg = part["regression"]
        clf_str = f"{clf['mean_delta_score']:+.4f} ({clf['mean_rel_gain_pct']:+.2f}%)" if clf else "-"
        reg_str = f"{reg['mean_rel_gain_pct']:+.2f}% / {reg['median_rel_gain_pct']:+.2f}%" if reg else "-"
        lines.append(
            f"| `{mix_type}` | {part['n_matched_datasets']} | "
            f"**{ov['wins']}** / {ov['ties']} / {ov['losses']} ({ov['win_rate_pct']:.1f}%) | "
            f"{ov['baseline_rank_mean']:.2f} → **{ov['improved_rank_mean']:.2f}** | "
            f"**{ov['mean_rel_gain_pct']:+.2f}%** | {ov['median_rel_gain_pct']:+.2f}% | "
            f"{clf_str} | {reg_str} | {_fmt_p(ov['wilcoxon_p'])} |"
        )
    lines += [
        "",
        "*Ghi chú:* Trên Regression, các tập dữ liệu có thang đo RMSE rất khác nhau (từ `~0.07` đến `~21,500`), "
        "nên mức cải thiện tổng hợp được đo bằng `% giảm RMSE` theo từng tập thay vì cộng thô `Δ RMSE`.",
        "",
    ]

    lines += [
        "## 2. Kiểm định thống kê (mỗi tập dữ liệu là một quan sát)",
        "",
        "- **Wilcoxon signed-rank** trên `% cải thiện` của từng tập: TabM-mini có tốt hơn một cách hệ thống không.",
        "- **Sign test** trên số tập Win/Loss (bỏ tập hoà): ít giả định hơn Wilcoxon.",
        "- **Std giữa các seed:** số tập có std nhỏ hơn, và Wilcoxon trên `log(std TabM / std gốc)`.",
        "",
        "| Mix Type | Win/Loss | Wilcoxon p | Sign test p | Seed-pair tốt hơn | Tệ nhất / Tốt nhất | "
        "Std nhỏ hơn | Std thay đổi (median) | Std Wilcoxon p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mix_type, part in summary["mix_types"].items():
        ov = part["overall"]
        if ov is None:
            continue
        std_change = "-" if ov["median_std_change_pct"] is None else f"{ov['median_std_change_pct']:+.1f}%"
        lines.append(
            f"| `{mix_type}` | {ov['wins']}/{ov['losses']} | {_fmt_p(ov['wilcoxon_p'])} | "
            f"{_fmt_p(ov['sign_test_p'])} | {ov['seed_pairs_better']}/{ov['seed_pairs']} | "
            f"{ov['worst_rel_gain_pct']:+.2f}% / {ov['best_rel_gain_pct']:+.2f}% | "
            f"{ov['std_smaller']}/{ov['std_compared']} | {std_change} | {_fmt_p(ov['std_wilcoxon_p'])} |"
        )
    lines.append("")
    for mix_type, part in summary["mix_types"].items():
        if part["overall"] is not None:
            lines.append(f"- **`{mix_type}`:** {_verdict(part['overall'])}")
    lines.append("")

    for mix_type, part in summary["mix_types"].items():
        lines += [f"## 3. Chi tiết cho `{mix_type}`", ""]
        if part["missing_in_baseline"]:
            lines.append(f"- *Chưa có kết quả baseline cho {len(part['missing_in_baseline'])} tập:* "
                         f"{', '.join(part['missing_in_baseline'][:8])}"
                         + ("..." if len(part["missing_in_baseline"]) > 8 else ""))
        if part["missing_in_improved"]:
            lines.append(f"- *Chưa có kết quả TabM-mini cho {len(part['missing_in_improved'])} tập:* "
                         f"{', '.join(part['missing_in_improved'][:8])}"
                         + ("..." if len(part["missing_in_improved"]) > 8 else ""))

        ov = part["overall"]
        clf = part["classification"]
        reg = part["regression"]
        cost = part["cost"]
        if ov is not None:
            lines.append(
                f"- **Toàn bộ ({ov['n_datasets']} tập):** Win/Tie/Loss = **{ov['wins']}/{ov['ties']}/{ov['losses']}**, "
                f"Avg Rank: `{ov['baseline_rank_mean']:.2f} ± {ov['baseline_rank_std']:.2f}` → "
                f"`{ov['improved_rank_mean']:.2f} ± {ov['improved_rank_std']:.2f}`, "
                f"Wilcoxon $p$ = `{_fmt_p(ov['wilcoxon_p'])}`."
            )
            if "baseline_ge_paper" in ov:
                lines.append(
                    f"- **Đối chiếu Paper Table 14 (`{part['paper_column']}`):** "
                    f"Baseline ≥ paper trên `{ov['baseline_ge_paper']}/{ov['n_with_paper']}` tập; "
                    f"TabM-mini ≥ paper trên **`{ov['improved_ge_paper']}/{ov['n_with_paper']}`** tập."
                )
        if clf is not None:
            lines.append(
                f"- **Classification ({clf['n_datasets']} tập):** Mean score `{clf['mean_baseline_score']:.4f}` → "
                f"**`{clf['mean_improved_score']:.4f}`** (`Δ = {clf['mean_delta_score']:+.4f}`, "
                f"Win/Tie/Loss = {clf['wins']}/{clf['ties']}/{clf['losses']}, Wilcoxon $p$ = `{_fmt_p(clf['wilcoxon_p'])}`)."
            )
        if reg is not None:
            lines.append(
                f"- **Regression ({reg['n_datasets']} tập):** Mean `% giảm RMSE` = **`{reg['mean_rel_gain_pct']:+.2f}%`** "
                f"(Median `{reg['median_rel_gain_pct']:+.2f}%`, Win/Tie/Loss = {reg['wins']}/{reg['ties']}/{reg['losses']}, "
                f"Wilcoxon $p$ = `{_fmt_p(reg['wilcoxon_p'])}`)."
            )
        if cost:
            pieces = []
            if "baseline_mean_params" in cost:
                pieces.append(
                    f"Tham số TB: `{cost['baseline_mean_params']:,.0f}` → `{cost['improved_mean_params']:,.0f}` "
                    f"(`+{cost['params_increase_pct']:.2f}%`)"
                )
            if "baseline_mean_seconds" in cost:
                pieces.append(
                    f"Thời gian/run TB: `{cost['baseline_mean_seconds']:.1f}s` → `{cost['improved_mean_seconds']:.1f}s` "
                    f"(`{cost['runtime_ratio']:.2f}x`)"
                )
            if pieces:
                lines.append("- **Chi phí:** " + "; ".join(pieces) + ".")

        if part["rows"]:
            lines += [
                "",
                "| Dataset | Metric | Seeds | Baseline (mean ± std) | TabM-mini (mean ± std) | Δ Score | % Cải thiện | Seeds > | KQ |",
                "|---|---|---:|---:|---:|---:|---:|---:|:-:|",
            ]
            for r in part["rows"]:
                m = r["metric"]
                lines.append(
                    f"| {r['dataset']} | {r['display_metric']} | {r['n_seeds']} | "
                    f"{_fmt_val(r['baseline_display'], m)} ± {_fmt_val(r['baseline_std'], m)} | "
                    f"{_fmt_val(r['improved_display'], m)} ± {_fmt_val(r['improved_std'], m)} | "
                    f"{_fmt_delta(r['delta_score'], m)} | {r['rel_gain_pct']:+.2f}% | "
                    f"{r['seeds_better']} | {r['outcome']} |"
                )
            lines.append("")

    return "\n".join(lines)


def write_comparison(
    baseline_dir: Path,
    improved_dir: Path,
    group: str = "small",
    mix_types: list[str] | None = None,
    expected_seeds: int = len(config.SEEDS),
) -> dict[str, Any]:
    """Build comparison files (.json, .csv, .md) in improved_dir and print the Markdown summary."""
    summary = compare_dirs(baseline_dir, improved_dir, group=group, mix_types=mix_types, expected_seeds=expected_seeds)
    improved_dir.mkdir(parents=True, exist_ok=True)

    json_path = improved_dir / "summary_vs_baseline.json"
    csv_path = improved_dir / "summary_vs_baseline.csv"
    md_path = improved_dir / "summary_vs_baseline.md"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "mix_type", "dataset", "task", "metric", "n_seeds",
            "baseline_mean", "baseline_std", "improved_mean", "improved_std",
            "baseline_display", "improved_display", "delta_score", "rel_gain_pct",
            "seeds_better", "outcome", "baseline_rank", "improved_rank", "paper",
        ])
        for mix_type, part in summary["mix_types"].items():
            for r in part["rows"]:
                writer.writerow([
                    mix_type, r["dataset"], r["task"], r["metric"], r["n_seeds"],
                    r["baseline_mean"], r["baseline_std"], r["improved_mean"], r["improved_std"],
                    r["baseline_display"], r["improved_display"], r["delta_score"], r["rel_gain_pct"],
                    r["seeds_better"], r["outcome"], r["baseline_rank"], r["improved_rank"], r["paper"],
                ])

    markdown = to_markdown(summary)
    md_path.write_text(markdown, encoding="utf-8")
    print("\n" + markdown, flush=True)
    print(f"Summary vs baseline saved to: {md_path} (+ .csv, .json)", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline",
        default=str(config.RESULTS_DIR / config.BASELINE_RESULTS_SUBDIR),
        help="baseline results folder",
    )
    parser.add_argument(
        "--improved",
        default=str(config.RESULTS_DIR / config.TABM_MINI_RESULTS_SUBDIR),
        help="improved (TabM-mini) results folder",
    )
    parser.add_argument("--group", choices=["small", "large"], default="small")
    parser.add_argument("--mix-types", nargs="+", choices=config.ALL_MIX_TYPES, default=config.MIX_TYPES)
    parser.add_argument("--expected-seeds", type=int, default=len(config.SEEDS))
    args = parser.parse_args()

    write_comparison(
        baseline_dir=Path(args.baseline).expanduser().resolve(),
        improved_dir=Path(args.improved).expanduser().resolve(),
        group=args.group,
        mix_types=args.mix_types,
        expected_seeds=args.expected_seeds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
