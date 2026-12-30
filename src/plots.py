"""Generate the 3 required Stage 1 plots in exp_30m_clean/results/plots/."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_all_plots(
    screening_csv: Path,
    final_csv: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scr = _read_csv(screening_csv) if screening_csv.exists() else []
    fin = _read_csv(final_csv) if final_csv.exists() else []

    # Plot 1: Phase 1A strategy contribution (L=4, BF16, T=0 vs Base LoopLM Exp 1)
    if scr:
        base_rows = [r for r in scr if r["exp"] == "exp1_base_looplm" and r["precision"] == "bf16" and int(r["n_loops"]) == 4 and float(r["temperature"]) == 0.0]
        base_ood = float(base_rows[0]["acc_ood_mean"]) if base_rows else 0.0
        labels, deltas, accs, colors = [], [], [], []
        for r in scr:
            if r["precision"] != "bf16":
                continue
            nl = int(r["n_loops"])
            if r["exp"].startswith("exp0") and nl != 1:
                continue
            if not r["exp"].startswith("exp0") and nl != 4:
                continue
            if float(r["temperature"]) > 0:
                label = f"{r['exp']}\n(T={r['temperature']})"
            else:
                label = r["exp"]
            ood = float(r["acc_ood_mean"])
            labels.append(label)
            accs.append(ood * 100.0)
            deltas.append((ood - base_ood) * 100.0)
            if r["exp"].startswith("exp0"):
                colors.append("#7f8c8d")
            elif r["exp"] == "exp1_base_looplm":
                colors.append("#3498db")
            elif (ood - base_ood) * 100.0 >= 1.0:
                colors.append("#27ae60")
            else:
                colors.append("#e74c3c")

        if labels:
            fig, ax = plt.subplots(figsize=(10.5, 5.0))
            x = np.arange(len(labels))
            bars = ax.bar(x, accs, color=colors, edgecolor="#222222", linewidth=0.7)
            ax.axhline(base_ood * 100.0, color="#3498db", linestyle="--", linewidth=1.2, label=f"Exp 1 baseline ({base_ood*100:.1f}%)")
            ax.axhline((base_ood * 100.0) + 1.0, color="#27ae60", linestyle=":", linewidth=1.2, label="Filter Gate (+1.0 pp)")
            for b, d in zip(bars, deltas):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%\n({d:+.1f})", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
            ax.set_ylabel("OOD Mean Accuracy (%)")
            ax.set_title("Phase 1A Screening (seed=42, BF16): Strategy Contribution vs Exp 1")
            ax.legend(fontsize=8.5)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "phase1a_strategy_contribution.png", dpi=160)
            plt.close(fig)

    # Plot 2: Loop depth profile L0 -> L2 -> L4 -> L8 (BF16 vs Q4 W4A16)
    src_rows = fin if fin else scr
    if src_rows:
        grouped: Dict[tuple, List[float]] = defaultdict(list)
        for r in src_rows:
            if float(r["temperature"]) != 0.0:
                continue
            key = (r["exp"], r["precision"], int(r["n_loops"]))
            grouped[key].append(float(r["acc_ood_mean"]) * 100.0)

        loop_exps = sorted({k[0] for k in grouped if not k[0].startswith("exp0")})
        if loop_exps:
            fig, ax = plt.subplots(figsize=(9.5, 5.2))
            palette = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf"]
            for idx, exp in enumerate(loop_exps):
                c = palette[idx % len(palette)]
                for prec, ls, marker in [("bf16", "-", "o"), ("q4_w4a16", "--", "s")]:
                    xs = sorted(k[2] for k in grouped if k[0] == exp and k[1] == prec)
                    if not xs:
                        continue
                    ys = [np.mean(grouped[(exp, prec, x)]) for x in xs]
                    errs = [np.std(grouped[(exp, prec, x)]) for x in xs]
                    ax.errorbar(xs, ys, yerr=errs, label=f"{exp} ({prec})", color=c, linestyle=ls, marker=marker, capsize=3)
            ax.set_xticks([0, 2, 4, 8])
            ax.set_xlabel("Loop Depth (L)")
            ax.set_ylabel("OOD Mean Accuracy (%)")
            ax.set_title("Depth Extrapolation L0 -> L8: BF16 vs Q4 (W4A16, group_size=32)")
            ax.legend(fontsize=8, ncol=2)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "depth_profile_bf16_vs_q4.png", dpi=160)
            plt.close(fig)

        # Plot 3: Accuracy vs FLOPs/token (BF16, T=0)
        pts = defaultdict(list)
        flops_map = {}
        for r in src_rows:
            if r["precision"] != "bf16" or float(r["temperature"]) != 0.0:
                continue
            key = (r["exp"], int(r["n_loops"]))
            pts[key].append(float(r["acc_ood_mean"]) * 100.0)
            flops_map[key] = float(r["flops_per_token"]) / 1e6  # MFLOPs/tok

        if pts:
            fig, ax = plt.subplots(figsize=(9.0, 5.2))
            for (exp, nl), vals in sorted(pts.items()):
                x = flops_map[(exp, nl)]
                y = float(np.mean(vals))
                marker = "^" if exp.startswith("exp0") else "o"
                color = "#e67e22" if exp == "exp0b_dense_match" else ("#7f8c8d" if exp == "exp0a_dense_30m" else ("#27ae60" if exp == "exp_final" else "#2980b9"))
                ax.scatter([x], [y], s=95, marker=marker, color=color, edgecolors="#222222", linewidth=0.7)
                ax.annotate(f"{exp} (L={nl})", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
            ax.set_xlabel("Forward FLOPs per token (MFLOPs)")
            ax.set_ylabel("OOD Mean Accuracy (%)")
            ax.set_title("Accuracy vs Compute (FLOPs/token, BF16)")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "accuracy_vs_flops.png", dpi=160)
            plt.close(fig)
