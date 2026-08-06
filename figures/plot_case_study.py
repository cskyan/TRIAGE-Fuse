# -*- coding: utf-8 -*-
"""Split TRIAGE-PPI case study into main Fig. 7 and per-case supplementary figures."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd


COLORS = {
    "triage": "#2F5F8F",
    "residue": "#4C78A8",
    "interface": "#59A14F",
    "pair": "#9C6ADE",
    "error": "#D08C60",
    "pair_raw": "#A8ADB5",
    "neutral_dark": "#3F3F46",
    "neutral_mid": "#7A7F87",
    "neutral_light": "#D9DEE7",
    "grid": "#EEF1F4",
}

CASE_LABELS = {
    "case1": "Coherent true-positive",
    "case2": "Local-evidence rescue",
    "case3": "Boundary/error case",
}

CASE_DETAIL_TITLES = {
    "case1": "Coherent true-positive",
    "case2": "Local-evidence rescue",
    "case3": "Boundary/error case with conflicting evidence",
}


def apply_style():
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7
    plt.rcParams["axes.linewidth"] = 0.65
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["xtick.major.width"] = 0.55
    plt.rcParams["ytick.major.width"] = 0.55


def save_all(fig, prefix: Path, dpi: int = 600):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(prefix) + ".svg", bbox_inches="tight")
    fig.savefig(str(prefix) + ".pdf", bbox_inches="tight")
    fig.savefig(str(prefix) + ".png", dpi=dpi, bbox_inches="tight")


def load_data(input_dir: Path):
    summary = pd.read_csv(input_dir / "tableS_case_summary.tsv", sep="\t")
    l1 = pd.read_csv(input_dir / "fig7_l1_hotspot_tracks.tsv", sep="\t")
    l2 = pd.read_csv(input_dir / "fig7_l2_topm_support.tsv", sep="\t")
    summary["case_order"] = summary["case_id"].map({"case1": 1, "case2": 2, "case3": 3})
    summary = summary.sort_values("case_order").reset_index(drop=True)
    return summary, l1, l2


def panel_label(ax, label: str):
    ax.text(-0.08, 1.06, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold")


def plot_decision_shift(ax, summary: pd.DataFrame):
    panel_label(ax, "a")
    y_positions = np.arange(len(summary))[::-1]
    threshold = float(summary["threshold_auto"].iloc[0])
    ax.axvline(threshold, color="#B9BEC7", lw=0.9, ls=(0, (3, 3)), zorder=0)
    ax.text(threshold + 0.015, y_positions[0] + 0.47, f"auto threshold\n{threshold:.3f}", fontsize=5.8, color=COLORS["neutral_mid"], va="top")

    for y, (_, row) in zip(y_positions, summary.iterrows()):
        p0 = float(row["p_pair_raw"])
        p1 = float(row["p_triage"])
        color = COLORS["error"] if row["case_id"] == "case3" else COLORS["triage"]
        ax.annotate(
            "",
            xy=(p1, y),
            xytext=(p0, y),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.25, shrinkA=5, shrinkB=5),
            zorder=2,
        )
        ax.scatter([p0], [y], s=30, color=COLORS["pair_raw"], edgecolor="white", linewidth=0.4, zorder=3, label="p_pair_raw" if y == y_positions[0] else None)
        ax.scatter([p1], [y], s=36, color=color, edgecolor="white", linewidth=0.4, zorder=4, label="p_TRIAGE" if y == y_positions[0] else None)
        if row["case_id"] == "case2":
            ax.text(
                0.50,
                y + 0.33,
                f"p_pair={p0:.3f} -> p_TRIAGE={p1:.3f}\nDelta={p1 - p0:+.3f}",
                fontsize=6.1,
                color=COLORS["neutral_dark"],
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#DDE3EA", lw=0.45),
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([CASE_LABELS[c] for c in summary["case_id"]], fontsize=6.4)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.7, len(summary) - 0.25)
    ax.set_xlabel("Probability", fontsize=6.6)
    ax.set_title("Decision shift from pair-only to TRIAGE", fontsize=7.6, pad=4)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.45)
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.4)
    ax.tick_params(axis="both", labelsize=6.1, length=2)


def plot_gate_summary(ax, summary: pd.DataFrame):
    panel_label(ax, "b")
    y_positions = np.arange(len(summary))[::-1]
    height = 0.22
    for y, (_, row) in zip(y_positions, summary.iterrows()):
        left = 0.0
        for key, color in [("g_res", COLORS["residue"]), ("g_interface", COLORS["interface"]), ("g_pair", COLORS["pair"])]:
            value = float(row[key])
            ax.barh(y, value, left=left, height=height, color=color, edgecolor="white", linewidth=0.5)
            if value > 0.17:
                ax.text(left + value / 2, y, f"{value:.2f}", ha="center", va="center", fontsize=5.9, color="white")
            left += value
        ax.scatter([1.08], [y], s=22 + 45 * float(row["evidence_reliability"]), color=COLORS["triage"], alpha=0.78, edgecolor="white", linewidth=0.4)
        ax.text(1.15, y + 0.06, f"R={float(row['evidence_reliability']):.2f}", fontsize=5.8, color=COLORS["neutral_dark"], va="center")
        ax.text(1.15, y - 0.12, f"H={float(row['gate_entropy']):.2f}", fontsize=5.6, color=COLORS["neutral_mid"], va="center")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([CASE_LABELS[c] for c in summary["case_id"]], fontsize=6.4)
    ax.set_xlim(0, 1.42)
    ax.set_ylim(-0.65, len(summary) - 0.35)
    ax.set_xlabel("Gate weight", fontsize=6.6)
    ax.set_title("Gate and reliability summary", fontsize=7.6, pad=4)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.45)
    ax.tick_params(axis="both", labelsize=6.1, length=2)
    ax.text(0.02, -0.55, "Residue", color=COLORS["residue"], fontsize=5.8)
    ax.text(0.34, -0.55, "Interface", color=COLORS["interface"], fontsize=5.8)
    ax.text(0.68, -0.55, "Pair", color=COLORS["pair"], fontsize=5.8)
    ax.text(1.08, -0.55, "Reliability / entropy", color=COLORS["neutral_mid"], fontsize=5.8)


def plot_case2_l1(ax, l1: pd.DataFrame):
    sub = l1[l1["case_id"] == "case2"].copy()
    ax.set_title("Case 2 L1 Top-K hotspots", fontsize=6.8, pad=2)
    max_len = int(sub["residue_index"].max())
    for role, offset in [("A", 1.0), ("B", 0.0)]:
        r = sub[sub["chain_role"] == role].sort_values("residue_index")
        top = r[r["is_topk"].astype(int) == 1].sort_values("p_residue", ascending=False).head(12)
        ax.hlines(offset, 1, max_len, color="#C9D1DC", lw=0.75)
        ax.vlines(top["residue_index"], offset, offset + top["p_residue"].astype(float) * 0.78, color=COLORS["residue"], lw=0.75, alpha=0.95)
        ax.scatter(top["residue_index"], offset + top["p_residue"].astype(float) * 0.78, s=12, color=COLORS["residue"], edgecolor="white", linewidth=0.25, zorder=3)
        ax.text(max_len * 1.01, offset + 0.06, role, ha="left", va="center", fontsize=6.4, color=COLORS["neutral_dark"])
    ax.set_xlim(1, max_len * 1.05)
    ax.set_ylim(-0.25, 1.9)
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.grid(axis="x", color=COLORS["grid"], lw=0.4)
    ax.tick_params(axis="x", labelsize=5.8, length=2)
    ax.spines["left"].set_visible(False)


def plot_case2_l2(ax, l2: pd.DataFrame):
    sub = l2[l2["case_id"] == "case2"].copy()
    prob = sub["interface_prob"].to_numpy(float)
    sizes = 10 + 48 * (prob - prob.min()) / max(1e-8, prob.max() - prob.min())
    ax.scatter(
        sub["residue_A_index"],
        sub["residue_B_index"],
        c=prob,
        s=sizes,
        cmap="Greens",
        vmin=0,
        vmax=1,
        edgecolor="#2F4F36",
        linewidth=0.18,
        alpha=0.9,
    )
    ax.set_title("Case 2 L2 Top-M support", fontsize=6.8, pad=2)
    ax.set_xlabel("Protein A residue", fontsize=6.3, labelpad=1)
    ax.set_ylabel("Protein B residue", fontsize=6.3, labelpad=1)
    ax.grid(color=COLORS["grid"], lw=0.4)
    ax.tick_params(axis="both", labelsize=5.8, length=2)
    ax.text(
        0.03,
        0.97,
        f"Top-M={len(sub)}\nprob {prob.min():.2f}-{prob.max():.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.7,
        color=COLORS["neutral_dark"],
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#DDE3EA", lw=0.4, alpha=0.92),
    )


def plot_rescue_route(ax_container, summary: pd.DataFrame, l1: pd.DataFrame, l2: pd.DataFrame):
    import matplotlib.pyplot as plt

    panel_label(ax_container, "c")
    ax_container.set_axis_off()
    ax_container.set_title("Representative local-evidence rescue route", fontsize=7.6, pad=4)
    row = summary[summary["case_id"] == "case2"].iloc[0]
    ax_container.text(
        0.02,
        0.98,
        f"p_pair={row['p_pair_raw']:.3f}   p_TRIAGE={row['p_triage']:.3f}   Delta={row['delta_triage_vs_pair']:+.3f}",
        transform=ax_container.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=COLORS["neutral_dark"],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#DDE3EA", lw=0.45),
    )
    bbox = ax_container.get_position()
    fig = ax_container.figure
    ax_l1 = fig.add_axes([bbox.x0 + 0.08 * bbox.width, bbox.y0 + 0.58 * bbox.height, 0.84 * bbox.width, 0.24 * bbox.height])
    ax_l2 = fig.add_axes([bbox.x0 + 0.08 * bbox.width, bbox.y0 + 0.08 * bbox.height, 0.84 * bbox.width, 0.34 * bbox.height])
    plot_case2_l1(ax_l1, l1)
    plot_case2_l2(ax_l2, l2)


def plot_main(input_dir: Path, output_prefix: Path):
    import matplotlib.pyplot as plt

    summary, l1, l2 = load_data(input_dir)
    fig = plt.figure(figsize=(7.1, 4.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.23, 2.25], left=0.07, right=0.985, top=0.82, bottom=0.17, wspace=0.42)
    fig.suptitle("Compact case analyses illustrate traceable fusion decisions", x=0.07, y=0.97, ha="left", fontsize=9.5, fontweight="bold", color=COLORS["neutral_dark"])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    plot_decision_shift(ax_a, summary)
    plot_gate_summary(ax_b, summary)
    plot_rescue_route(ax_c, summary, l1, l2)
    save_all(fig, output_prefix)
    plt.close(fig)


def draw_score_card(ax, row, label: str):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    color = COLORS["error"] if row["case_id"] == "case3" else COLORS["triage"]
    ax.text(-0.04, 1.08, label, fontsize=9, fontweight="bold", transform=ax.transAxes)
    ax.text(0.0, 0.97, CASE_DETAIL_TITLES[row["case_id"]], fontsize=8.0, fontweight="bold", color=color, va="top")
    ax.text(0.0, 0.86, f"{row['pair_id'].replace('pair_', '#')}", fontsize=7.0, color=COLORS["neutral_dark"])
    ax.text(0.0, 0.78, f"{row['protein_A']} - {row['protein_B']}", fontsize=6.4, color=COLORS["neutral_mid"])
    items = [
        ("Outcome", f"{int(row['label'])} -> {row['pred_outcome']}"),
        ("p_pair", f"{row['p_pair_raw']:.3f}"),
        ("p_TRIAGE", f"{row['p_triage']:.3f}"),
        ("Delta", f"{row['delta_triage_vs_pair']:+.3f}"),
        ("Reliability", f"{row['evidence_reliability']:.3f}"),
        ("Entropy", f"{row['gate_entropy']:.3f}"),
    ]
    ax.plot([0, 1], [0.70, 0.70], color=COLORS["neutral_light"], lw=0.7)
    for i, (k, v) in enumerate(items):
        y = 0.61 - i * 0.08
        ax.text(0.0, y, k, fontsize=6.5, color=COLORS["neutral_mid"])
        ax.text(0.98, y, v, fontsize=6.6, color=COLORS["neutral_dark"], ha="right")


def plot_detail_l1(ax, l1_case: pd.DataFrame):
    ax.set_title("L1 residue hotspot evidence", fontsize=7.5, pad=3)
    ax.set_ylim(-0.15, 2.15)
    max_len = int(l1_case["residue_index"].max())
    ax.set_xlim(1, max_len)
    ax.set_yticks([0.45, 1.45])
    ax.set_yticklabels(["B", "A"], fontsize=6.3)
    ax.set_xlabel("Residue index", fontsize=6.4, labelpad=1)
    ax.set_ylabel("Protein", fontsize=6.4, labelpad=2)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.45)
    for role, offset in [("A", 1.05), ("B", 0.05)]:
        sub = l1_case[l1_case["chain_role"] == role].sort_values("residue_index")
        x = sub["residue_index"].to_numpy(float)
        y = sub["p_residue"].to_numpy(float)
        yy = offset + y * 0.72
        ax.fill_between(x, offset, yy, color=COLORS["residue"], alpha=0.18, lw=0)
        ax.plot(x, yy, color=COLORS["residue"], lw=0.7)
        top = sub[sub["is_topk"].astype(int) == 1]
        ax.scatter(top["residue_index"], offset + top["p_residue"].astype(float) * 0.72, s=7, color=COLORS["triage"], edgecolor="white", linewidth=0.2, zorder=3)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", labelsize=6.0, length=2)


def plot_detail_l2(ax, l2_case: pd.DataFrame):
    prob = l2_case["interface_prob"].to_numpy(float)
    sizes = 9 + 46 * (prob - prob.min()) / max(1e-8, prob.max() - prob.min())
    ax.scatter(l2_case["residue_A_index"], l2_case["residue_B_index"], c=prob, s=sizes, cmap="Greens", vmin=0, vmax=1, alpha=0.92, edgecolor="#2F4F36", linewidth=0.18)
    ax.set_title("L2 sparse interface support", fontsize=7.5, pad=3)
    ax.set_xlabel("Protein A residue", fontsize=6.4, labelpad=1)
    ax.set_ylabel("Protein B residue", fontsize=6.4, labelpad=1)
    ax.grid(color=COLORS["grid"], lw=0.45)
    ax.tick_params(axis="both", labelsize=6.0, length=2)
    ax.text(0.03, 0.97, f"Top-M={len(l2_case)}\nprob {prob.min():.2f}-{prob.max():.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=5.7, color=COLORS["neutral_dark"], bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#DDE3EA", lw=0.4, alpha=0.92))


def plot_detail_gate(ax, row):
    ax.set_title("Gate and reliability", fontsize=7.5, pad=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Weight", fontsize=6.4, labelpad=1)
    left = 0
    for label, key, color in [("Res", "g_res", COLORS["residue"]), ("Interface", "g_interface", COLORS["interface"]), ("Pair", "g_pair", COLORS["pair"])]:
        v = float(row[key])
        ax.barh(0.68, v, left=left, height=0.18, color=color, edgecolor="white", linewidth=0.4)
        if v > 0.15:
            ax.text(left + v / 2, 0.68, f"{v:.2f}", ha="center", va="center", color="white", fontsize=5.9)
        left += v
    rel = float(row["evidence_reliability"])
    ax.barh(0.32, rel, height=0.11, color=COLORS["triage"], alpha=0.75)
    ax.barh(0.32, 1 - rel, left=rel, height=0.11, color="#E7EBF0")
    ax.text(0, 0.84, "Gate", fontsize=6.1, color=COLORS["neutral_mid"])
    ax.text(0, 0.47, f"Reliability = {rel:.2f}", fontsize=6.1, color=COLORS["neutral_mid"])
    ax.text(0, 0.08, f"Entropy = {float(row['gate_entropy']):.2f}", fontsize=6.1, color=COLORS["neutral_mid"])
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.0, length=2)


def plot_supplement(input_dir: Path, output_prefix: Path, case_id: str):
    import matplotlib.pyplot as plt

    summary, l1, l2 = load_data(input_dir)
    row = summary[summary["case_id"] == case_id].iloc[0]
    fig = plt.figure(figsize=(7.1, 2.55))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 2.05, 1.85, 1.35], left=0.055, right=0.985, top=0.82, bottom=0.22, wspace=0.42)
    fig.suptitle(CASE_DETAIL_TITLES[case_id], x=0.055, y=0.97, ha="left", fontsize=9.0, fontweight="bold", color=COLORS["neutral_dark"])
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    draw_score_card(axes[0], row, "")
    plot_detail_l1(axes[1], l1[l1["case_id"] == case_id])
    plot_detail_l2(axes[2], l2[l2["case_id"] == case_id])
    plot_detail_gate(axes[3], row)
    save_all(fig, output_prefix)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Draw split main Fig. 7 and per-case supplementary details.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".mplconfig"))
    apply_style()
    input_dir = Path(args.input_dir)
    plot_main(input_dir, out_dir / "fig7_case_summary_main")
    for case_id in ("case1", "case2", "case3"):
        plot_supplement(input_dir, out_dir / f"figS_{case_id}_detail", case_id)


if __name__ == "__main__":
    main()
