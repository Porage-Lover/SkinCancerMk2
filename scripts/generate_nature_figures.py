from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"

# Strict npj Digital Medicine readability floor: >= 5.0 pt at 180 mm print width
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.4,
        "axes.labelsize": 6.2,
        "axes.titlesize": 7.4,
        "xtick.labelsize": 5.3,
        "ytick.labelsize": 5.3,
        "legend.fontsize": 5.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "lines.linewidth": 1.15,
    }
)

OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#000000",
    "gray": "#595959",
    "light_gray": "#D9D9D9",
    "bg_tint": "#F5F7FA",
    "warn_tint": "#FDF3E7",
    "safe_tint": "#EAF5F0",
    "alert_tint": "#FDEEE9",
}

BOX_PAD = 0.010


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path.name} & {png_path.name}")


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(s)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _cluster_ci(y: np.ndarray, s: np.ndarray, pids: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(pids, return_inverse=True)
    n_g = len(uniq)
    pos = [np.where(inv == g)[0] for g in range(n_g)]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([pos[g] for g in rng.integers(0, n_g, size=n_g)])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        vals.append(_fast_auc(yb, s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str = "#FFFFFF",
    ec: str = "#333333",
    lw: float = 0.85,
    title_color: str = "#000000",
    title_size: float = 5.9,
    body_size: float = 5.2,
    ls: str = "-",
) -> None:
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={BOX_PAD},rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h * 0.78 if body else y + h / 2,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.36,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#222222",
            linespacing=1.28,
            zorder=4,
        )


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#333333",
    lw: float = 0.85,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=4.0,head_width=2.4",
            color=color,
            linewidth=lw,
            linestyle=ls,
            mutation_scale=1.0,
            zorder=zorder,
        )
    )


def _poly_arrow(
    ax,
    pts: list[tuple[float, float]],
    color: str = "#333333",
    lw: float = 0.85,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, zorder=zorder)
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls, zorder=zorder)


# ==============================================================================
# Figure 1 — Decluttered Study Design & Leakage-Controlled Four-Pillar Framework
# ==============================================================================
def generate_fig1_study_design(stats: dict) -> None:
    ab = stats["final_freeze"]["vlm500_clean"]["abstention_per_archive_mondrian"]
    fig, ax = plt.subplots(figsize=(180 / 25.4, 102 / 25.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.axis("off")

    headers = [
        (0.125, "1. Cohorts & Firewalls"),
        (0.388, "2. Encoders & Readout Audit"),
        (0.638, "3. Conformal & Shift Regimes"),
        (0.880, "4. Open-Weights VLM Audit"),
    ]
    for sx, slabel in headers:
        ax.text(sx, 1.012, slabel, ha="center", va="center", fontsize=6.1, fontweight="bold", color=OI["gray"])
        ax.plot([sx - 0.098, sx + 0.098], [0.986, 0.986], color=OI["light_gray"], lw=0.8)

    # Column 1 (trimmed ~40% of micro-text)
    _box(
        ax, 0.015, 0.660, 0.220, 0.235,
        "Internal Tier-A (4 Archives)",
        "MILK10k • BALD • Derm7pt • PAD-20\n5,287 train • 746 val • 1,099 cal\n1,099 biopsy-proven test",
        fc=OI["bg_tint"], ec=OI["blue"], body_size=5.0,
    )
    _box(
        ax, 0.015, 0.375, 0.220, 0.215,
        "External Tier-B (3 Clinics)",
        "MRA-MIDAS • DDI • DDI-2\n0% in training (frozen transfer)\n1,139 test • 2,261 shift lesions",
        fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500",
    )
    _box(
        ax, 0.015, 0.105, 0.220, 0.195,
        "Leakage & Equity Firewalls",
        "401-stem overlap filter (−5 eval)\nClinician FST excluded from inputs\nAK=0 & AK=1 harmonized endpoints",
        fc=OI["alert_tint"], ec=OI["vermilion"], title_color=OI["vermilion"], ls="--",
    )

    # Column 2
    _box(
        ax, 0.278, 0.635, 0.220, 0.260,
        "Primary Head-11 & Encoders",
        "3 LoRA backbones (DermFM-Zero,\nDermLIP-PanDerm, DINOv2)\nPrimary: Head-11 " + r"$P_{11}(\mathrm{mal})$" + " & " + r"$l_{\mathrm{mel}}$",
        fc=OI["bg_tint"], ec=OI["blue"],
    )
    _box(
        ax, 0.278, 0.335, 0.220, 0.230,
        "5-Arm Causal Readout Audit",
        "Co-tr. • Pure bin. • Bin.+concepts\nMel.-w10 bin. • Biopsy-only H11\n5× MC-dropout probes isolate readout",
        fc="#FFFFFF", ec=OI["blue"], lw=1.05,
    )
    _box(
        ax, 0.278, 0.105, 0.220, 0.160,
        "Equity & Clinical Utility",
        "2×2 Modality × Ontology FST audit\nOverall vs. external Tier-B DCA",
        fc="#FFFFFF", ec=OI["gray"],
    )

    # Column 3
    _box(
        ax, 0.540, 0.625, 0.196, 0.270,
        "Per-Archive Severity CRC",
        "Cluster-Max & exact Dunn 100-draw\n" + r"$\alpha_{\mathrm{fn}}=0.05$" + " • zero cross-site pooling\n2×2 score × weight (" + r"$w_{\mathrm{mel}}$" + ") audit",
        fc=OI["safe_tint"], ec=OI["green"], title_color="#005F45", lw=1.05, title_size=5.8, body_size=5.1,
    )
    _box(
        ax, 0.540, 0.335, 0.196, 0.220,
        "Four-Regime Shift (Head-11)",
        "1. Covariate WCP (515-D & low-D)\n2. Val-recalibrated LS-CP (MLLS)\n3. Per-stratum DR-ACI vs. NexCP\n4. Local calibration & Beta sizing",
        fc="#FFFFFF", ec=OI["green"], title_color="#005F45", title_size=5.8, body_size=5.0,
    )
    _box(
        ax, 0.540, 0.105, 0.196, 0.160,
        "Conformal Triage Sets",
        "Monitor: {benign} • Biopsy: {mal.}\nAbstain / refer: {ben., mal.} / " + r"$\emptyset$",
        fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500", title_size=5.8, body_size=5.1,
    )

    # Column 4
    _box(
        ax, 0.776, 0.625, 0.209, 0.270,
        "Native CUDA bf16 VLM Suite",
        "N=500 (218 FST IV–VI, 113 acral)\n6 open VLMs / 3 lineages (3B–32B)\nP1–P4 prompts + LoRA MG-4B",
        fc=OI["bg_tint"], ec=OI["purple"], title_color="#7A3E60", lw=1.05, title_size=5.7, body_size=5.1,
    )
    _box(
        ax, 0.776, 0.335, 0.209, 0.220,
        "Dual-View, CoT & Abstention",
        "4B/7B/27B/32B Dual-View Paired-139\n220-tok CoT-500 • Verbal JSON ties\nAbstention zone (n=" + f"{ab['n_abst']}" + ", 18 models)",
        fc="#FFFFFF", ec=OI["purple"], title_color="#7A3E60", title_size=5.7, body_size=5.0,
    )
    _box(
        ax, 0.776, 0.105, 0.209, 0.160,
        "External Transfer & Stats",
        "Strict Tier-A → Tier-B transfer\nCluster-bootstrap Holm P primary",
        fc="#FFFFFF", ec=OI["gray"], title_size=5.7, body_size=5.1,
    )

    p = BOX_PAD + 0.003
    _arrow(ax, 0.235 + p, 0.778, 0.278 - p, 0.778, color=OI["blue"])
    _poly_arrow(ax, [(0.235 + p, 0.482), (0.256, 0.482), (0.256, 0.700), (0.278 - p, 0.700)], color=OI["orange"], ls="--")
    ax.text(
        0.256, 0.590, "frozen inference", ha="center", va="center", rotation=90,
        fontsize=5.0, color="#9C6500", style="italic",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=5,
    )
    _arrow(ax, 0.388, 0.635 - p, 0.388, 0.565 + p, color=OI["blue"])
    _arrow(ax, 0.388, 0.335 - p, 0.388, 0.265 + p, color=OI["gray"])
    _poly_arrow(ax, [(0.498 + p, 0.470), (0.519, 0.470), (0.519, 0.760), (0.540 - p, 0.760)], color=OI["green"], lw=0.95)
    _arrow(ax, 0.498 + p, 0.440, 0.540 - p, 0.440, color=OI["green"], lw=0.95)
    _arrow(ax, 0.638, 0.625 - p, 0.638, 0.555 + p, color=OI["green"])
    _arrow(ax, 0.638, 0.335 - p, 0.638, 0.265 + p, color=OI["orange"])
    _poly_arrow(ax, [(0.498 + p, 0.505), (0.512, 0.505), (0.512, 0.942), (0.880, 0.942), (0.880, 0.895 + p)], color=OI["purple"], lw=0.9)
    ax.text(
        0.696, 0.960,
        "Zero-shot & Tier-A LoRA encoders benchmarked head-to-head on VLM-500 & abstention zone",
        ha="center", va="center", fontsize=5.0, color="#7A3E60", style="italic",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=5,
    )
    _arrow(ax, 0.880, 0.625 - p, 0.880, 0.555 + p, color=OI["purple"])
    _arrow(ax, 0.880, 0.335 - p, 0.880, 0.265 + p, color=OI["gray"])

    ax.plot([0.125, 0.125, 0.638, 0.880], [0.105 - p, 0.022, 0.022, 0.022], color=OI["vermilion"], ls=":", lw=0.9, zorder=1)
    _arrow(ax, 0.638, 0.022, 0.638, 0.105 - p, color=OI["vermilion"], ls=":", lw=0.9)
    _arrow(ax, 0.880, 0.022, 0.880, 0.105 - p, color=OI["vermilion"], ls=":", lw=0.9)
    ax.text(
        0.505, 0.056,
        "Skin-tone labels routed strictly downstream for conformal strata & equity auditing (never classifier inputs)",
        ha="center", va="center", fontsize=5.1, color=OI["vermilion"], style="italic",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.94), zorder=5,
    )
    _save(fig, "fig1_study_design")


# ==============================================================================
# Figure 2 — Binary-Head Subspace Collapse, Zero-Split Severity CRC & Utility
# ==============================================================================
def generate_fig2_transfer_melanoma_dca(stats: dict) -> None:
    fig = plt.figure(figsize=(180 / 25.4, 158 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    p1 = stats["natcomm_phase1"]
    ff = stats["final_freeze"]
    ca = ff["five_arm_causal_ablation"]["arms"]
    ucrc = ff["unified_crc_and_dca"]
    fst_dec = ff["fst_modality_ontology_decomposition"]

    # Panel a: 5-Arm Causal Readout Collapse across ALL 7 strata (clean IV-VI label over dark-blue bar!)
    ax_a = fig.add_subplot(gs[0, 0])
    cohorts_a = [
        ("OVERALL", "All\n(173)"),
        ("TIER_A_INTERNAL", "Tier-A\n(127)"),
        ("TIER_B_EXTERNAL", "Tier-B\n(46)"),
        ("CLINICAL_ONLY", "Clin.\n(16)"),
        ("FST_I_III", "I–III\n(36)"),
        ("FST_IV_VI", "IV–VI\n(6)"),
        ("ACRAL_GLABROUS", "Acral\n(24)"),
    ]
    xa = np.arange(len(cohorts_a))
    bw = 0.20
    c_bin, c_bin_lo, c_bin_hi = [], [], []
    a2_bin, a2_lo, a2_hi = [], [], []
    a0_mc5, a0_lo, a0_hi = [], [], []
    c_h11, c_h11_lo, c_h11_hi = [], [], []
    p_hol = []
    for ck, _ in cohorts_a:
        dc = ca["cotrained_v2"]["melanoma_vs_benign"][ck]
        da2 = ca["arm2_mel_weighted_binary"]["melanoma_vs_benign"][ck]
        da0 = ca["arm0_pure_binary"]["melanoma_vs_benign"][ck]
        c_bin.append(dc["bin_auroc"])
        c_bin_lo.append(max(0.0, dc["bin_auroc"] - dc["bin_ci"][0]))
        c_bin_hi.append(max(0.0, dc["bin_ci"][1] - dc["bin_auroc"]))
        a2_bin.append(da2["bin_auroc"])
        a2_lo.append(max(0.0, da2["bin_auroc"] - da2["bin_ci"][0]))
        a2_hi.append(max(0.0, da2["bin_ci"][1] - da2["bin_auroc"]))
        a0_mc5.append(da0["mc5_probe_auroc"])
        a0_lo.append(max(0.0, da0["mc5_probe_auroc"] - da0["mc5_probe_ci"][0]))
        a0_hi.append(max(0.0, da0["mc5_probe_ci"][1] - da0["mc5_probe_auroc"]))
        c_h11.append(dc["head11_lmel_auroc"])
        c_h11_lo.append(max(0.0, dc["head11_lmel_auroc"] - dc["head11_lmel_ci"][0]))
        c_h11_hi.append(max(0.0, dc["head11_lmel_ci"][1] - dc["head11_lmel_auroc"]))
        p_hol.append(dc["boot_holm_p_head11_vs_bin"])

    ax_a.bar(xa - 1.5 * bw, c_bin, width=bw, color=OI["orange"], edgecolor="#222222", lw=0.35, label="Co-tr. binary")
    ax_a.bar(xa - 0.5 * bw, a2_bin, width=bw, color=OI["vermilion"], edgecolor="#222222", lw=0.35, label=r"Mel-$w_{10}$ binary")
    ax_a.bar(xa + 0.5 * bw, a0_mc5, width=bw, color=OI["sky"], edgecolor="#222222", lw=0.35, label="Pure-bin. MC-5 probe")
    ax_a.bar(xa + 1.5 * bw, c_h11, width=bw, color=OI["blue"], edgecolor="#222222", lw=0.35, label=r"Co-tr. Head-11 ($l_{\mathrm{mel}}$)")
    for offs_e, vals_e, lo_e, hi_e in [
        (-1.5 * bw, c_bin, c_bin_lo, c_bin_hi),
        (-0.5 * bw, a2_bin, a2_lo, a2_hi),
        (0.5 * bw, a0_mc5, a0_lo, a0_hi),
        (1.5 * bw, c_h11, c_h11_lo, c_h11_hi),
    ]:
        ax_a.errorbar(xa + offs_e, vals_e, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=0.5, capsize=1.0, zorder=5)
    for i, (bv, hv, hhi, hp) in enumerate(zip(c_bin, c_h11, c_h11_hi, p_hol)):
        star = "*" if hp < 0.05 else ""
        if abs(hv - bv) >= 0.04:
            # Place strictly centered over the dark-blue Head-11 bar (never over the sky Arm 0 bar!)
            x_lbl = i + 1.5 * bw + (0.04 if i == 5 else 0.0)
            y_lbl = min(1.03, hv + hhi + 0.014)
            ax_a.text(
                x_lbl, y_lbl, f"+{hv - bv:.2f}{star}", ha="center", va="bottom",
                fontsize=4.3, fontweight="bold", color=OI["blue"],
                bbox=dict(facecolor="white", edgecolor="none", pad=0.1, alpha=0.88), zorder=7,
            )
    ax_a.axhline(0.5, color="#888888", lw=0.65, ls=":")
    ax_a.set_xticks(xa, [c[1] for c in cohorts_a], fontsize=4.7)
    ax_a.set_ylabel("Melanoma vs. benign AUROC", fontsize=6.0)
    ax_a.set_ylim(0.10, 1.18)
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_a.text(
        0.50, 0.97, "Pooled heads collapse externally; MC-5 probe & Head-11 recover (* boot Holm P<0.05)",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=4.2, color=OI["gray"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4),
    )
    ax_a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.005), fontsize=4.5, columnspacing=0.45, handletextpad=0.3)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.15)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Unified 2x2 Factorial Zero-Split Per-Archive Severity-Weighted CRC (fst_derm=False, strictly from final_freeze)
    ax_b = fig.add_subplot(gs[0, 1])
    crc = ucrc["per_archive_crc_sweep"]

    cats_b = ["All mel.\n(n=173)", "Tier-B mel.\n(n=46)", "Clin. mel.\n(n=16)", "Ov. Spec.\n(n=1,116)", "TB Spec.\n(n=783)"]
    xb = np.arange(len(cats_b))
    c_bin = crc["binary_base"]["cluster_max"]
    c_h10_w1 = crc["head11_rho10_w1"]["cluster_max"]
    c_bw10 = crc["binary_w10"]["cluster_max"]
    c_r10 = crc["head11_rho10_w10"]["cluster_max"]

    series_b = [
        ("Binary base (w=1)", [100 * c_bin["melanoma"]["all_sens"], 100 * c_bin["melanoma"]["tier_b_sens"], 100 * c_bin["melanoma"]["clinical_sens"], 100 * c_bin["overall"]["spec"], 100 * c_bin["tier_b"]["spec"]], OI["orange"]),
        ("Head-11 (ρ=10, w=1, unclmp.)", [100 * c_h10_w1["melanoma"]["all_sens"], 100 * c_h10_w1["melanoma"]["tier_b_sens"], 100 * c_h10_w1["melanoma"]["clinical_sens"], 100 * c_h10_w1["overall"]["spec"], 100 * c_h10_w1["tier_b"]["spec"]], OI["sky"]),
        ("Binary CRC (w=10)", [100 * c_bw10["melanoma"]["all_sens"], 100 * c_bw10["melanoma"]["tier_b_sens"], 100 * c_bw10["melanoma"]["clinical_sens"], 100 * c_bw10["overall"]["spec"], 100 * c_bw10["tier_b"]["spec"]], OI["purple"]),
        ("Head-11 CRC (ρ=10, w=10)", [100 * c_r10["melanoma"]["all_sens"], 100 * c_r10["melanoma"]["tier_b_sens"], 100 * c_r10["melanoma"]["clinical_sens"], 100 * c_r10["overall"]["spec"], 100 * c_r10["tier_b"]["spec"]], OI["blue"]),
    ]
    bw4 = 0.19
    offs4 = [-1.5 * bw4, -0.5 * bw4, 0.5 * bw4, 1.5 * bw4]
    for (lbl, vals, col), off in zip(series_b, offs4):
        bars = ax_b.bar(xb + off, vals, width=bw4, color=col, edgecolor="#222222", lw=0.4, label=lbl)
        for rect, v in zip(bars, vals):
            if lbl in ("Binary base (w=1)", "Head-11 CRC (ρ=10, w=10)"):
                txt = "100" if v >= 99.95 else f"{v:.1f}"
                dx_lbl = -0.04 if "Binary" in lbl else 0.01
                ax_b.text(
                    rect.get_x() + rect.get_width() / 2 + dx_lbl,
                    v + 2.0,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=4.5,
                    fontweight="bold" if "ρ=10, w=10" in lbl else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85),
                    zorder=5,
                )
    ax_b.axhline(95.0, color="#555555", lw=0.75, ls=":")
    ax_b.set_xticks(xb, cats_b, fontsize=5.1)
    ax_b.set_ylabel("Sensitivity or specificity (%)", fontsize=6.0)
    ax_b.set_ylim(0, 128)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    tb_clmp_pct = 100.0 * c_r10["tier_b"]["clamped_frac"]
    ax_b.text(0.50, 0.98, f"2×2 per-archive Cluster-Max: score gain (w=1) vs. w=10 clamping ({tb_clmp_pct:.1f}% TB)", transform=ax_b.transAxes, ha="center", va="top", fontsize=4.5, color=OI["gray"], bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4))
    ax_b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.6, columnspacing=0.35)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.12)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: MILK10k Colorimetric Bins (blue Head-11 callouts!) vs External Tier-B FST (with 95% CIs!)
    ax_c = fig.add_subplot(gs[1, 0])
    opt = p1["epidemiological_audits"]["milk10k_optical_proxy"]
    st_fst = p1["epidemiological_audits"]["straddling_fst_sensitivity"]
    tb_f13_h11 = fst_dec["external_tier_b_overall"]["fst_i_iii"]
    tb_f46_h11 = fst_dec["external_tier_b_overall"]["fst_iv_vi"]

    # Compute exact 2,000-boot binary 95% CIs on external Tier-B FST I-III & IV-VI
    df_h11 = pd.read_parquet(PROCESSED_DIR / "predictions_head11_all.parquet")
    m_te = (df_h11["split"] == "test") & (df_h11["biopsy_proven"] == True) & (df_h11["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    te_h11 = df_h11.loc[m_te]
    te_tb = te_h11[te_h11["source_dataset"].isin(["mra_midas", "ddi", "ddi2"])]
    s_tb13 = te_tb[te_tb["fst_clinician"].isin([1, 2, 3])]
    s_tb46 = te_tb[te_tb["fst_clinician"].isin([4, 5, 6])]
    ci_b13 = _cluster_ci(s_tb13["malignancy_binary"].to_numpy(int), s_tb13["p_mal"].to_numpy(float), s_tb13["patient_uid"].astype(str).to_numpy())
    ci_b46 = _cluster_ci(s_tb46["malignancy_binary"].to_numpy(int), s_tb46["p_mal"].to_numpy(float), s_tb46["patient_uid"].astype(str).to_numpy())

    tones = [("tone_1", "Tone 1\n(n=15)"), ("tone_2", "Tone 2\n(n=70)"), ("tone_3", "Tone 3\n(n=475)"), ("tone_4", "Tone 4\n(n=149)"), ("tone_5", "Tone 5\n(n=49)")]
    xc = np.arange(len(tones) + 2)
    bin_c = [opt[k]["binary_auroc"] for k, _ in tones] + [st_fst["tier_b_strict_fst_i_iii"]["binary_auroc"], st_fst["tier_b_strict_fst_iv_vi"]["binary_auroc"]]
    h11_c = [opt[k]["head11_auroc"] for k, _ in tones] + [tb_f13_h11["auroc"], tb_f46_h11["auroc"]]
    bin_lo = [max(0.0, opt[k]["binary_auroc"] - opt[k]["binary_ci"][0]) for k, _ in tones]
    bin_hi = [max(0.0, opt[k]["binary_ci"][1] - opt[k]["binary_auroc"]) for k, _ in tones]
    h11_lo = [max(0.0, opt[k]["head11_auroc"] - opt[k]["head11_ci"][0]) for k, _ in tones]
    h11_hi = [max(0.0, opt[k]["head11_ci"][1] - opt[k]["head11_auroc"]) for k, _ in tones]
    ax_c.errorbar(xc[:5] - 0.06, bin_c[:5], yerr=[bin_lo, bin_hi], fmt="o-", color=OI["orange"], markersize=3.5, lw=1.05, elinewidth=0.65, capsize=1.5, label="Binary equal-logit")
    ax_c.errorbar(xc[:5] + 0.06, h11_c[:5], yerr=[h11_lo, h11_hi], fmt="s-", color=OI["blue"], markersize=3.5, lw=1.05, elinewidth=0.65, capsize=1.5, label="Head-11 P(mal)")

    ax_c.bar(xc[5:] - 0.17, bin_c[5:], width=0.30, color=OI["orange"], edgecolor="#222222", lw=0.45)
    ax_c.bar(xc[5:] + 0.17, h11_c[5:], width=0.30, color=OI["blue"], edgecolor="#222222", lw=0.45)
    tb_b_lo = [max(0.0, bin_c[5] - ci_b13[0]), max(0.0, bin_c[6] - ci_b46[0])]
    tb_b_hi = [max(0.0, ci_b13[1] - bin_c[5]), max(0.0, ci_b46[1] - bin_c[6])]
    tb_h_lo = [max(0.0, tb_f13_h11["auroc"] - tb_f13_h11["ci"][0]), max(0.0, tb_f46_h11["auroc"] - tb_f46_h11["ci"][0])]
    tb_h_hi = [max(0.0, tb_f13_h11["ci"][1] - tb_f13_h11["auroc"]), max(0.0, tb_f46_h11["ci"][1] - tb_f46_h11["auroc"])]
    ax_c.errorbar(xc[5:] - 0.17, bin_c[5:], yerr=[tb_b_lo, tb_b_hi], fmt="none", ecolor="#222222", elinewidth=0.65, capsize=1.5, zorder=5)
    ax_c.errorbar(xc[5:] + 0.17, h11_c[5:], yerr=[tb_h_lo, tb_h_hi], fmt="none", ecolor="#222222", elinewidth=0.65, capsize=1.5, zorder=5)

    ax_c.axvline(4.5, color="#888888", lw=0.8, ls="--")
    # Standardize ALL callouts to blue Head-11 & keep Tone 5 safely left of x=4.5
    ax_c.text(3.06, 1.002, f"{h11_c[3]:.3f}", ha="center", va="bottom", fontsize=4.8, color=OI["blue"], fontweight="bold")
    ax_c.text(3.92, h11_c[4] - 0.020, f"{h11_c[4]:.3f}", ha="right", va="top", fontsize=4.7, color=OI["blue"], fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.12, alpha=0.88))
    ax_c.text(5.17, tb_f13_h11["ci"][1] + 0.012, f"{h11_c[5]:.3f}", ha="center", va="bottom", fontsize=4.8, color=OI["blue"], fontweight="bold")
    ax_c.text(6.17, tb_f46_h11["ci"][1] + 0.012, f"{h11_c[6]:.3f}", ha="center", va="bottom", fontsize=4.8, color=OI["blue"], fontweight="bold")

    ax_c.text(2.0, 0.548, "MILK10k paired dermoscopy\n(95% CIs; darker tones →)", ha="center", va="center", fontsize=4.8, color=OI["gray"], style="italic")
    ax_c.text(5.5, 0.995, "External Tier-B\nclin./multi-mod. FST", ha="center", va="center", fontsize=4.8, color=OI["vermilion"], style="italic")
    ax_c.set_xticks(xc, [l for _, l in tones] + [f"TB I–III\n(n={tb_f13_h11['n']})", f"TB IV–VI\n(n={tb_f46_h11['n']})"], fontsize=4.9)
    ax_c.set_ylabel("Malignancy AUROC", fontsize=6.0)
    ax_c.set_ylim(0.50, 1.07)
    ax_c.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0)
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.10)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel d: Primary Head-11 Calibration + Clean Overall vs. External Tier-B Cluster-Max Base DCA
    sub_d = gs[1, 1].subgridspec(1, 2, wspace=0.40)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    p_h11 = te_h11["p_mal11_ak1"].to_numpy(dtype=np.float64)
    y_h11 = te_h11["malignancy_binary"].to_numpy(dtype=np.float64)
    is_tb = te_h11["source_dataset"].isin(["mra_midas", "ddi", "ddi2"]).to_numpy()
    ep_nat = p1["subspace_collapse"]["endpoints"]["native"]["cohorts"]
    ece_ta = ep_nat["TIER_A_INTERNAL"]["head11_sum_cal"]["ece"]
    ece_tb = ep_nat["TIER_B_EXTERNAL"]["head11_sum_cal"]["ece"]
    bins = np.linspace(0.0, 1.0, 11)
    for mask_sub, lbl_s, col_s, mk_s in [
        (~is_tb, f"Tier-A (ECE {ece_ta:.3f})", OI["green"], "o"),
        (is_tb, f"Tier-B (ECE {ece_tb:.3f})", OI["vermilion"], "s"),
    ]:
        bx, by = [], []
        ps, ys = p_h11[mask_sub], y_h11[mask_sub]
        for i in range(10):
            mk = (ps >= bins[i]) & (ps <= bins[i + 1] if i == 9 else ps < bins[i + 1])
            if np.sum(mk) >= 5:
                bx.append(float(np.mean(ps[mk])))
                by.append(float(np.mean(ys[mk])))
        ax_d1.plot(bx, by, f"{mk_s}-", color=col_s, markersize=2.8, lw=1.0, label=lbl_s)
    ax_d1.plot([0, 1], [0, 1], color="#888888", lw=0.7, ls="--")
    cal_ov = ep_nat["OVERALL"]["head11_sum_cal"]
    citl_s = f"{cal_ov['citl']:+.3f}".replace("-", "−")
    ax_d1.text(
        0.04, 0.96, f"Head-11\nSlope {cal_ov['slope']:.3f}\nCITL {citl_s}\nECE {cal_ov['ece']:.3f}",
        transform=ax_d1.transAxes, va="top", ha="left", fontsize=4.8,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_d1.set_xlabel("Predicted risk", fontsize=5.8)
    ax_d1.set_ylabel("Observed fraction", fontsize=5.8)
    ax_d1.set_xlim(-0.02, 1.02)
    ax_d1.set_ylim(-0.02, 1.02)
    ax_d1.grid(True, color="#EAEAEA", lw=0.5)
    ax_d1.legend(frameon=True, facecolor="#FFFFFF", edgecolor=OI["light_gray"], loc="lower right", fontsize=4.8, handlelength=0.85, borderpad=0.22)
    ax_d1.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.34, y=1.10)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    # Right subpanel: Overall vs. External Tier-B Cluster-Max Base DCA (dropped Prior 2% and CRC 10%)
    dca_ov = ucrc["cluster_max_dca"]["overall"]["by_prevalence"]
    dca_tb = ucrc["cluster_max_dca"]["tier_b"]["by_prevalence"]
    xs_pt = np.array([0.02, 0.05, 0.10, 0.15, 0.20])
    pt_keys = ["pt_02", "pt_05", "pt_10", "pt_15", "pt_20"]
    for pk, plbl, col_p in [("20pct", "20%", OI["blue"]), ("10pct", "10%", OI["green"]), ("2pct", "2%", OI["vermilion"])]:
        ov_nb = [dca_ov[pk][k]["base_nb"] for k in pt_keys]
        tb_nb = [dca_tb[pk][k]["base_nb"] for k in pt_keys]
        ta_nb = [dca_ov[pk][k]["treat_all_nb"] for k in pt_keys]
        ax_d2.plot(xs_pt, ov_nb, "o-", color=col_p, lw=1.05, markersize=2.4, label=f"Ov. {plbl}")
        ax_d2.plot(xs_pt, tb_nb, "s--", color=col_p, lw=0.90, markersize=2.1, alpha=0.85)
        ax_d2.plot(xs_pt, ta_nb, ":", color=col_p, lw=0.80, alpha=0.75)
    ax_d2.plot([], [], "s--", color="#444444", lw=0.90, markersize=2.1, label="Tier-B")
    ax_d2.plot([], [], ":", color="#444444", lw=0.85, label="Treat-all")
    ax_d2.axhline(0.0, color="#000000", lw=0.75)
    ax_d2.set_xlabel(r"Threshold prob. ($p_t$)", fontsize=5.8)
    ax_d2.set_ylabel("Net clinical benefit", fontsize=5.8)
    ax_d2.set_xlim(0.01, 0.21)
    ax_d2.set_ylim(-0.15, 0.20)
    ax_d2.set_xticks([0.02, 0.05, 0.10, 0.15, 0.20], [".02", ".05", ".10", ".15", ".20"], fontsize=5.0)
    ax_d2.grid(True, color="#EAEAEA", lw=0.5)
    ax_d2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.6, handlelength=0.95, columnspacing=0.35)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    _save(fig, "fig2_transfer_melanoma_dca")


# ==============================================================================
# Figure 3 — Unified Head-11 Four-Regime Shift Taxonomy & Beta-PAC Bounds
# ==============================================================================
def generate_fig3_shift_stress_test(stats: dict) -> None:
    fig = plt.figure(figsize=(180 / 25.4, 160 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.54, wspace=0.30)

    p1 = stats["natcomm_phase1"]
    ff_p2 = stats["final_freeze"]["pillar2_head11_unified"]
    wcp_ff = ff_p2["table2b_head11"]["rows"]
    lscp_ff = ff_p2["lscp_head11_recalibrated"]["targets"]
    nexcp = ff_p2["nexcp_head11"]
    aci_ff = ff_p2["aci_and_stratified_dr_head11"]["targets"]
    lsh = ff_p2["lowshot_head11"]

    # Panel a: Unified Head-11 Harmonized Local Calibration + 515-D WCP + Global/Paired LS-CP
    ax_a = fig.add_subplot(gs[0, 0])
    order = ["25", "50", "100", "200", "50pct"]
    x_labels = ["25", "50", "100", "200", "50%\n(480/211)"]
    xs = np.arange(1, len(order) + 1, dtype=float)
    for ck, lbl, col, ls, mk in [
        ("FST_IV_VI", "Tier-B IV–VI Sens.", OI["vermilion"], "-", "o"),
        ("FST_IV_VI", "Tier-B IV–VI Spec.", OI["vermilion"], "--", "s"),
        ("MRA_MIDAS", "MRA-MIDAS Sens.", OI["blue"], "-", "^"),
        ("MRA_MIDAS", "MRA-MIDAS Spec.", OI["blue"], "--", "D"),
    ]:
        metric = "sens" if "Sens" in lbl else "spec"
        mu = np.array([100.0 * lsh[ck][k][f"{metric}_mean"] for k in order])
        sd = np.array([100.0 * lsh[ck][k][f"{metric}_sd"] for k in order])
        ax_a.plot(xs, mu, color=col, ls=ls, marker=mk, markersize=3.0, lw=1.05, label=lbl)
        ax_a.fill_between(xs, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=col, alpha=0.11, lw=0)

    mra_wcp = wcp_ff["MRA_MIDAS"]["wcp_label_free"]
    ax_a.scatter([0.05], [100.0 * mra_wcp["sensitivity"]], marker="*", s=54, color=OI["green"], edgecolor="#000000", lw=0.4, zorder=6, label="WCP 515-D MRA Sens.")
    ax_a.scatter([0.05], [100.0 * mra_wcp["specificity"]], marker="*", s=54, facecolor="white", edgecolor=OI["green"], lw=0.85, zorder=6, label="WCP 515-D MRA Spec.")

    mra_ls = 100.0 * lscp_ff["MRA_MIDAS_PAIRED"]["modality_val_temp_1param"]["sens"]
    f4_ls = 100.0 * lscp_ff["FST_IV_VI"]["global"]["sens"]
    ax_a.scatter([0.38], [mra_ls], marker="v", s=34, color=OI["purple"], edgecolor="#222222", lw=0.45, zorder=6, label="Val-T LS-CP MRA-P")
    ax_a.scatter([0.38], [f4_ls], marker="v", s=34, color=OI["vermilion"], edgecolor="#222222", lw=0.55, zorder=6, label="Global LS-CP IV–VI")
    ax_a.text(0.42, f4_ls + 26.5, f"Global LS-CP IV–VI\n({f4_ls:.1f}% sens.)", fontsize=4.6, color=OI["vermilion"], ha="left", va="bottom", fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.88))
    ax_a.annotate("", xy=(0.38, f4_ls + 2.5), xytext=(0.52, f4_ls + 26.0), arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.65), zorder=6)
    ax_a.axvline(0.65, color="#CCCCCC", lw=0.75, ls=":")
    ax_a.axhline(95.0, color="#666666", lw=0.65, ls=":")
    f4_50_sp = 100.0 * lsh["FST_IV_VI"]["50pct"]["spec_mean"]
    ax_a.text(
        0.97, 0.56,
        f"Head-11 unified shift:\nWCP 515-D clamps DDI/DDI-2\nLocal 50% IV–VI: {f4_50_sp:.1f}% sp.",
        transform=ax_a.transAxes, ha="right", va="center", fontsize=4.7,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_a.set_xticks(np.concatenate([[0.22], xs]), ["0\n(WCP/LS)"] + x_labels, fontsize=5.0)
    ax_a.set_xlim(-0.30, 5.35)
    ax_a.set_xlabel("External calibration budget (local biopsies)", fontsize=5.8)
    ax_a.set_ylabel("Rate ± SD (%)", fontsize=6.0)
    ax_a.set_ylim(-3, 107)
    ax_a.grid(True, color="#EAEAEA", lw=0.5)
    ax_a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.7, columnspacing=0.40, handlelength=1.0)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.18)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Unified Head-11 Streaming Selective-Labeling ACI (True Per-Stratum alpha_{t,g} DR+Bank) vs NexCP
    ax_b = fig.add_subplot(gs[0, 1])
    aci_cohorts = [
        ("Pooled\n(2,261)", "TIER_B_POOLED"),
        ("MRA\n(960)", "MRA_MIDAS"),
        ("DDI\n(656)", "DDI"),
        ("DDI-2\n(645)", "DDI2"),
        ("IV–VI\n(422)", "FST_IV_VI"),
    ]
    xf = np.arange(len(aci_cohorts))
    regimes = [
        ("Naive ACI (0%)", "naive_0pct", OI["gray"], "aci", "o"),
        ("NexCP (0%)", "selective_0pct", OI["purple"], "nex", "v"),
        ("IPW-NexCP (10%)", "ipw_heuristic_10pct", OI["sky"], "nex", "P"),
        ("IPW ACI (10%)", "ipw_10pct", OI["orange"], "aci", "s"),
        ("Strat. DR (10%)", "guarded_dr_stratified_10pct", OI["blue"], "aci", "^"),
        ("Oracle ACI (UB)", "oracle_ub", OI["green"], "aci", "D"),
    ]
    offs_r = np.linspace(-0.32, 0.32, len(regimes))
    for r_i, (r_lbl, r_key, r_col, kind, mk) in enumerate(regimes):
        if kind == "aci":
            mu_r = np.array([100.0 * aci_ff[ck][r_key]["sensitivity_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * aci_ff[ck][r_key]["sensitivity_sd"] for _, ck in aci_cohorts])
        else:
            mu_r = np.array([100.0 * nexcp[ck][r_key]["rho_0.99"]["sens_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * nexcp[ck][r_key]["rho_0.99"]["sens_sd"] for _, ck in aci_cohorts])
        ax_b.errorbar(
            xf + offs_r[r_i], mu_r, yerr=[np.minimum(sd_r, mu_r), np.minimum(sd_r, 100.0 - mu_r)],
            fmt=mk, color=r_col, mec="#222222", mew=0.4, markersize=3.2, capsize=1.4, lw=0.75, label=r_lbl,
        )
    f4_dr = aci_ff["FST_IV_VI"]["guarded_dr_stratified_10pct"]
    ax_b.text(
        4.0, 72.5,
        f"IV–VI static n=10\nclamp ({100*f4_dr['q1_freeze_frac_mean']:.0f}% q1 frz,\n{100*f4_dr['alpha_freeze_frac_mean']:.0f}% α frz)",
        ha="center", va="bottom", fontsize=4.2, color=OI["blue"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4),
    )
    ax_b.axhline(95.0, color="#666666", lw=0.7, ls=":")
    ax_b.set_xticks(xf, [c[0] for c in aci_cohorts], fontsize=4.9)
    ax_b.set_xlabel("External target stream (Head-11, delay d = 10, 20 perms)", fontsize=5.6)
    ax_b.set_ylabel("Cumulative sensitivity ± SD (%)", fontsize=6.0)
    ax_b.set_ylim(68, 104.5)
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.6, columnspacing=0.28, handletextpad=0.16)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.18)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: Clean 2-Subpanel Stacked Layout (Top: Downward MLLS Brier %; Bottom: Global vs 1-param Val-T LS-CP Sens %)
    sub_c = gs[1, 0].subgridspec(2, 1, height_ratios=[0.78, 1.32], hspace=0.18)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[1, 0], sharex=ax_c1)

    ls_order = [
        ("MRA_MIDAS", "MRA"),
        ("MRA_MIDAS_PAIRED", "MRA-P\n(n=241b)"),
        ("TIER_B_POOLED", "Pooled"),
        ("DDI", "DDI"),
        ("DDI2", "DDI-2"),
        ("FST_IV_VI", "IV–VI"),
    ]
    xc3 = np.arange(len(ls_order))
    brier_chg = [lscp_ff[k]["brier_pct_change"] for k, _ in ls_order]
    glob_sens = [100.0 * lscp_ff[k]["global"]["sens"] for k, _ in ls_order]
    val_t_sens = [100.0 * lscp_ff[k]["modality_val_temp_1param"]["sens"] for k, _ in ls_order]

    # Top subpanel: Negative MLLS Brier change plotted strictly downward below 0
    b_top = ax_c1.bar(xc3, brier_chg, width=0.50, color=OI["green"], edgecolor="#222222", lw=0.4, label="MLLS Brier Δ (%)")
    ax_c1.axhline(0.0, color="#222222", lw=0.7)
    for rect, v in zip(b_top, brier_chg):
        ax_c1.text(rect.get_x() + rect.get_width() / 2, v - 2.5 if v < 0 else v + 2.0, f"{v:+.0f}%".replace("-", "−"), ha="center", va="top" if v < 0 else "bottom", fontsize=4.3, color="#005F45", fontweight="bold")
    ax_c1.set_ylim(-74, 14)
    ax_c1.set_yticks([-60, -30, 0])
    ax_c1.set_ylabel("Brier Δ (%)", fontsize=5.3)
    ax_c1.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c1.tick_params(labelbottom=False)
    ax_c1.legend(frameon=False, loc="lower left", fontsize=4.6)
    ax_c1.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.15)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    # Bottom subpanel: Global vs Out-of-Sample Val 1-Param Temp LS-CP Sensitivity (%)
    bw2 = 0.34
    b_gl = ax_c2.bar(xc3 - bw2 / 2, glob_sens, width=bw2, color=OI["orange"], edgecolor="#222222", lw=0.4, label="Global LS-CP sens.")
    b_vt = ax_c2.bar(xc3 + bw2 / 2, val_t_sens, width=bw2, color=OI["vermilion"], edgecolor="#222222", lw=0.4, label="Mod. val-T LS-CP sens.")
    for rect, v in zip(b_gl, glob_sens):
        ax_c2.text(rect.get_x() + rect.get_width() / 2 - 0.05, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=3.9, color="#9C6500", fontweight="bold")
    for idx_v, (rect, v) in enumerate(zip(b_vt, val_t_sens)):
        lbl_v = f"{v:.1f}"
        ax_c2.text(rect.get_x() + rect.get_width() / 2 + 0.05, v + 2.0, lbl_v, ha="center", va="bottom", fontsize=3.9, color=OI["vermilion"], fontweight="bold")
    ax_c2.axhline(95.0, color="#555555", lw=0.75, ls=":")
    ax_c2.set_xticks(xc3, [l for _, l in ls_order], fontsize=4.8)
    ax_c2.set_ylabel("Cancer sens. (%)", fontsize=5.5)
    ax_c2.set_ylim(0, 114)
    ax_c2.set_yticks([0, 25, 50, 75, 100])
    ax_c2.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c2.legend(frameon=False, ncol=2, loc="upper right", fontsize=4.4, columnspacing=0.4)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    # Panel d: Practical Per-Stratum Beta-Order-Statistic Sizing Curve
    ax_d = fig.add_subplot(gs[1, 1])
    ns = np.arange(10, 181)
    pac95 = []
    overshoot = []
    for n in ns:
        k = math.ceil((n + 1) * 0.95)
        if k > n:
            pac95.append(100.0)
            overshoot.append(100.0)
        else:
            pac95.append(100.0 * float(beta_dist.ppf(0.05, k, n + 1 - k)))
            overshoot.append(100.0 * float(1.0 - beta_dist.cdf(0.99, k, n + 1 - k)))
    pac95_a = np.asarray(pac95)
    over_a = np.asarray(overshoot)
    ax_d.axvspan(2, 18.5, color=OI["alert_tint"], alpha=0.85, zorder=0)
    ax_d.axvline(19, color=OI["vermilion"], lw=0.85, ls="--", zorder=2)
    ax_d.axvline(79, color=OI["green"], lw=0.95, ls="-.", zorder=2)
    ax_d.plot(ns[ns >= 19], pac95_a[ns >= 19], color=OI["blue"], lw=1.25, label=r"95%-PAC sens. floor ($F_{\mathrm{Beta}}^{-1}(0.05)$)")
    ax_d.plot(ns[ns >= 19], over_a[ns >= 19], color=OI["orange"], lw=1.1, ls="--", label=r"Overshoot prob. $P(\mathrm{Sens} \geq 99\%)$")
    ax_d.axhline(90.0, color="#888888", lw=0.65, ls=":")
    ax_d.text(10.2, 52.0, "Clamp\n(n<19)", ha="center", va="center", fontsize=4.4, color=OI["vermilion"], fontweight="bold")
    bp79 = next(r for r in p1["four_regime_shift"]["beta_pac_accrual_law"] if r["n_cal_mal"] == 79)
    ax_d.annotate(
        "Per-stratum sizing example\n"
        + r"$n_{\mathrm{mal}} \geq 79$ patients / stratum:"
        + f"\n{bp79['biopsies_mra']} MRA • {bp79['biopsies_ddi']} DDI\n"
        + f"{bp79['biopsies_fst46']} IV–VI • {bp79['biopsies_ddi2']} DDI-2 biopsies\n(90.5% floor; <2.5% overshoot)",
        xy=(79, 90.48), xytext=(94, 48.0),
        fontsize=4.5, color="#005F45", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=OI["safe_tint"], edgecolor=OI["green"], lw=0.5),
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=0.85),
        zorder=6,
    )
    ax_d.set_xlabel(r"Per-stratum malignant patients ($n_{\mathrm{cal,mal}}$)", fontsize=5.8)
    ax_d.set_ylabel("Probability / floor (%)", fontsize=6.0)
    ax_d.set_xlim(2, 182)
    ax_d.set_ylim(-2, 105)
    ax_d.grid(True, color="#EAEAEA", lw=0.5)
    ax_d.legend(frameon=False, ncol=1, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.9)
    ax_d.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.16)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    _save(fig, "fig3_shift_stress_test")


# ==============================================================================
# Figure 4 — 2x2 VLM Parity, Construct Reversal, Dual-View/CoT & Abstention Zone
# ==============================================================================
def generate_fig4_vlm500_benchmark(stats: dict) -> None:
    fig = plt.figure(figsize=(180 / 25.4, 158 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    p2 = stats["natcomm_phase2"]
    zs2d = p2["zeroshot_encoders_2d"]
    c2a = p2["construct_alignment_2a"]
    dv2b = p2["dual_view_139_2b"]
    cot2c = p2["cot_500_2c"]
    lora_fm = p2["medgemma4b_res_mod_parity_2b"]["conditions"]["lora_mg4_448_fixedmod"]
    enc = p2["encoder_baselines_vlm500"]

    # Panel a: Comparative VLM & Encoder Subgroups
    ax_a = fig.add_subplot(gs[0, 0])
    cohorts_a = [("overall", "All\n(500)"), ("tier_a", "Tier-A\n(197)"), ("tier_b", "Tier-B\n(303)"), ("fst_iv_vi", "IV–VI\n(218)"), ("acral", "Acral\n(113)")]
    models_a = [
        ("ZS DermLIP (0 LoRA)", zs2d["dermlip_panderm_zeroshot"]["native"], OI["green"], "s"),
        ("ZS MG-27B (P1)", c2a["medgemma_27b_it"]["prompts"]["P1_mal_aligned"]["native"], OI["orange"], "^"),
        ("ZS Qwen-32B (P1)", c2a["qwen2_5_vl_32b"]["prompts"]["P1_mal_aligned"]["native"], OI["sky"], "v"),
        ("LoRA MG-4B (SV bin.)", lora_fm["native"], OI["vermilion"], "D"),
        ("LoRA Head-11 Enc.", enc["head11_rho1"]["native"], OI["blue"], "o"),
    ]
    xa = np.arange(len(cohorts_a))
    offs = np.linspace(-0.28, 0.28, len(models_a))
    for i, (lbl, nd, col, mk) in enumerate(models_a):
        ys = [nd[ck]["auroc"] for ck, _ in cohorts_a]
        lo = [max(0.0, nd[ck]["auroc"] - nd[ck]["auroc_ci"][0]) for ck, _ in cohorts_a]
        hi = [max(0.0, nd[ck]["auroc_ci"][1] - nd[ck]["auroc"]) for ck, _ in cohorts_a]
        ax_a.errorbar(xa + offs[i], ys, yerr=[lo, hi], fmt=mk, color=col, mec="#222222", mew=0.35, markersize=3.5, capsize=1.3, lw=0.75, label=lbl)
    ax_a.annotate(
        "ZS DermLIP 0.758\n(boot Holm P=0.015 vs MG-27B)",
        xy=(3 + offs[0], 0.7581), xytext=(1.95, 0.945),
        fontsize=4.6, fontweight="bold", color="#005F45",
        bbox=dict(boxstyle="round,pad=0.15", facecolor=OI["safe_tint"], edgecolor=OI["green"], lw=0.45),
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=0.75), zorder=6,
    )
    ax_a.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax_a.set_xticks(xa, [l for _, l in cohorts_a], fontsize=5.0)
    ax_a.set_ylabel("AUROC (95% cluster CI)", fontsize=6.0)
    ax_a.set_ylim(0.38, 1.04)
    ax_a.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_a.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.8, columnspacing=0.38, handletextpad=0.2)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.15)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Prompt-Construct Misalignment Reversal (P3 -> P1) + Verbalized Tie Collapse
    ax_b = fig.add_subplot(gs[0, 1])
    v_order = [
        ("medgemma_27b_it", "MG-27B"),
        ("medgemma_4b_it", "MG-4B"),
        ("qwen2_5_vl_32b", "Q-32B"),
        ("qwen2_5_vl_3b_instruct", "Q-3B"),
        ("qwen2_5_vl_7b", "Q-7B"),
        ("llama_3_2_11b_vision", "Llama-11B"),
    ]
    yb = np.arange(len(v_order))
    for i, (tag, lbl) in enumerate(v_order):
        e = c2a[tag]
        p3 = e["prompts"]["P3_biopsy_orig"]["native"]["overall"]["auroc"]
        p1v = e["prompts"]["P1_mal_aligned"]["native"]["overall"]["auroc"]
        hp = e["p1_vs_p3_overall"]["boot_holm_p"]
        col_arr = OI["green"] if p1v >= p3 else OI["vermilion"]
        ax_b.annotate("", xy=(p1v, i), xytext=(p3, i), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=col_arr, lw=1.35, shrinkA=3.5, shrinkB=4.0), zorder=3)
        ax_b.scatter([p3], [i], s=26, facecolor="white", edgecolor="#222222", lw=0.85, zorder=4)
        ax_b.scatter([p1v], [i], s=30, facecolor=col_arr, edgecolor="#222222", lw=0.5, zorder=5)
        vb_spec = 100.0 * e["verbalized_mal_json"]["split_conformal_5fold"]["overall"]["spec"]
        p1_spec = 100.0 * e["prompts"]["P1_mal_aligned"]["split_conformal_5fold"]["overall"]["spec"]
        star = "*" if hp < 0.05 else ""
        x_txt = max(p1v, p3) + 0.012
        ax_b.text(x_txt, i, f"{p1v - p3:+.3f}{star} | spec {p1_spec:.0f}%→{vb_spec:.0f}%", va="center", ha="left", fontsize=4.8, color="#222222")
    ax_b.axvline(0.5, color="#888888", lw=0.6, ls=":")
    ax_b.set_yticks(yb, [l for _, l in v_order], fontsize=5.1)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Overall VLM-500 AUROC (arrow: P3 → P1)", fontsize=5.8)
    ax_b.set_xlim(0.47, 0.99)
    ax_b.grid(axis="x", color="#EAEAEA", lw=0.5)
    ax_b.text(0.98, 0.06, "Right: 5-fold spec.\nP1 log-odds → verbal JSON\n(* boot Holm P<0.05)", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=4.7, color=OI["gray"], bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4))
    leg_b = [
        plt.Line2D([0], [0], marker="o", mfc="white", mec="#222222", mew=0.85, lw=0, ms=4.2, label="P3 (biopsy)"),
        plt.Line2D([0], [0], marker="o", mfc=OI["green"], mec="#222222", mew=0.5, lw=0, ms=4.4, label="P1 ≥ P3"),
        plt.Line2D([0], [0], marker="o", mfc=OI["vermilion"], mec="#222222", mew=0.5, lw=0, ms=4.4, label="P1 < P3"),
    ]
    ax_b.legend(handles=leg_b, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.8, columnspacing=0.4, handletextpad=0.2)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.16, y=1.15)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: Flagship Dual-View Paired-139 (P1) & Controlled Test-Time CoT-500
    sub_c = gs[1, 0].subgridspec(1, 2, wspace=0.38)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    dv_tags = [("medgemma_4b_it", "MG4"), ("medgemma_27b_it", "MG27"), ("qwen2_5_vl_7b", "Q7"), ("qwen2_5_vl_32b", "Q32")]
    dv_raw_bp = [dv2b[t]["P1_mal_aligned"]["boot_p"] for t, _ in dv_tags]
    order_dv = np.argsort(dv_raw_bp)
    dv_boot_holm = [1.0] * len(dv_tags)
    prev = 0.0
    for rank, idx_d in enumerate(order_dv):
        adj_p = min(1.0, max(prev, dv_raw_bp[idx_d] * (len(dv_tags) - rank)))
        dv_boot_holm[idx_d] = adj_p
        prev = adj_p

    xc1 = np.arange(len(dv_tags))
    for i, (t, lbl) in enumerate(dv_tags):
        r = dv2b[t]["P1_mal_aligned"]
        sv, dv = r["single_auroc"], r["dual_auroc"]
        hp = dv_boot_holm[i]
        ax_c1.plot([i, i], [sv, dv], color=OI["blue"], lw=1.2, zorder=2)
        ax_c1.scatter([i], [sv], s=24, facecolor="white", edgecolor="#222222", lw=0.8, zorder=4, label="Single" if i == 0 else None)
        ax_c1.scatter([i], [dv], s=28, facecolor=OI["blue"], edgecolor="#222222", lw=0.5, zorder=5, label="Dual" if i == 0 else None)
        if hp < 0.05:
            ax_c1.text(i, dv + 0.018, "*", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=OI["blue"])
    enc_p139 = enc["head11_rho1"]["native"]["paired"]["auroc"]
    ax_c1.axhline(enc_p139, color=OI["purple"], lw=0.95, ls="--")
    ax_c1.text(3.35, enc_p139 + 0.012, f"Head-11 {enc_p139:.3f}", ha="right", va="bottom", fontsize=4.7, color=OI["purple"], fontweight="bold")
    ax_c1.axhline(0.5, color="#888888", lw=0.55, ls=":")
    ax_c1.set_xticks(xc1, [l for _, l in dv_tags], fontsize=4.9)
    ax_c1.set_xlim(-0.5, 3.5)
    ax_c1.set_ylim(0.35, 0.92)
    ax_c1.set_ylabel("Paired-139 AUROC (P1)", fontsize=5.6)
    ax_c1.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.8, columnspacing=0.35, handletextpad=0.2)
    ax_c1.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.34, y=1.10)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    for i, (t, lbl) in enumerate(dv_tags):
        d_v = c2a[t]["prompts"]["P1_mal_aligned"]["native"]["overall"]["auroc"]
        c_v = cot2c[t]["native"]["overall"]["auroc"]
        ax_c2.plot([i, i], [d_v, c_v], color=OI["orange"], lw=1.2, zorder=2)
        ax_c2.scatter([i], [d_v], s=24, facecolor="white", edgecolor="#222222", lw=0.8, zorder=4, label="Direct P1" if i == 0 else None)
        ax_c2.scatter([i], [c_v], s=28, facecolor=OI["orange"], edgecolor="#222222", lw=0.5, zorder=5, label="CoT-220" if i == 0 else None)
    ax_c2.axhline(0.5, color="#888888", lw=0.55, ls=":")
    ax_c2.text(0.50, 0.06, "All 4 CoT Δ: n.s.\n(boot Holm P ≥ 0.24)", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=4.6, color=OI["gray"])
    ax_c2.set_xticks(xc1, [l for _, l in dv_tags], fontsize=4.9)
    ax_c2.set_xlim(-0.5, 3.5)
    ax_c2.set_ylim(0.45, 0.78)
    ax_c2.set_ylabel("VLM-500 AUROC (CoT)", fontsize=5.6)
    ax_c2.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.8, columnspacing=0.3, handletextpad=0.2)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    # Panel d: Exact 18 Adjudicators inside PRIMARY p_mal11_ak1 Per-Archive Abstention Zone (dynamic Holm summary!)
    ax_d = fig.add_subplot(gs[1, 1])
    ac = stats["final_freeze"]["vlm500_clean"]["abstention_per_archive_mondrian"]
    enc_a = ac["encoder_auroc"]
    adj = ac["adjudicators"]
    adj_list = [
        ("zs_qwen3b_P4", "ZS Qwen-3B (P4)", OI["sky"]),
        ("zs_qwen3b_P2", "ZS Qwen-3B (P2)", OI["sky"]),
        ("zs_dermlip_panderm", "ZS DermLIP", OI["green"]),
        ("lora_mg4_448_fixedmod", "LoRA MG-4B (SV)", OI["vermilion"]),
        ("zs_mg27b_P2", "ZS MG-27B (P2)", OI["purple"]),
        ("zs_qwen32b_P4", "ZS Qwen-32B (P4)", OI["sky"]),
        ("zs_mg27b_cot", "ZS MG-27B (CoT)", OI["orange"]),
        ("zs_mg4b_P4", "ZS MG-4B (P4)", OI["purple"]),
        ("zs_qwen32b_cot", "ZS Qwen-32B (CoT)", OI["orange"]),
        ("zs_qwen3b_P1", "ZS Qwen-3B (P1)", OI["sky"]),
        ("zs_mg27b_P1", "ZS MG-27B (P1)", OI["purple"]),
        ("zs_qwen32b_P1", "ZS Qwen-32B (P1)", OI["sky"]),
        ("zs_dermfm_zero", "ZS DermFM-Zero", OI["green"]),
        ("zs_mg4b_P1", "ZS MG-4B (P1)", OI["purple"]),
        ("zs_qwen7b_cot", "ZS Qwen-7B (CoT)", OI["orange"]),
        ("zs_qwen7b_P1", "ZS Qwen-7B (P1)", OI["sky"]),
        ("zs_mg4b_cot", "ZS MG-4B (CoT)", OI["orange"]),
        ("zs_llama11b_P1", "ZS Llama-11B (P1)", OI["gray"]),
    ]
    adj_list = sorted(adj_list, key=lambda x: adj[x[0]]["auroc"], reverse=True)
    yd = np.arange(len(adj_list))
    vals_d = [adj[k]["auroc"] for k, _, _ in adj_list]
    blends_d = [adj[k]["rank_blend_auroc"] for k, _, _ in adj_list]
    cols_d = [c for _, _, c in adj_list]
    ps_raw = [adj[k]["boot_p_vs_enc"] for k, _, _ in adj_list]
    ps_holm = [adj[k]["boot_holm_p_vs_enc"] for k, _, _ in adj_list]

    ax_d.barh(yd, vals_d, height=0.68, color=cols_d, alpha=0.84, edgecolor="#222222", lw=0.35)
    ax_d.scatter(blends_d, yd, marker="D", s=12, facecolor="white", edgecolor="#000000", lw=0.65, zorder=5, label="50/50 rank blend w/ Enc.")
    ax_d.axvline(enc_a, color=OI["blue"], lw=1.2, ls="--", label=f"Encoder ({enc_a:.3f})")
    ax_d.axvline(0.5, color="#888888", lw=0.6, ls=":")
    for i, (v, pr, ph, col_i) in enumerate(zip(vals_d, ps_raw, ps_holm, cols_d)):
        sig = "‡" if ph < 0.05 else ("†" if pr < 0.05 else "")
        # High-contrast label inside bar (never crossing dashed encoder line)
        dark_bg = col_i in (OI["green"], OI["vermilion"], OI["purple"], OI["gray"]) and v > 0.56
        x_txt = min(v - 0.005, enc_a - 0.007) if v > enc_a - 0.003 else v - 0.005
        ax_d.text(x_txt, i, f"{v:.3f}{sig}", va="center", ha="right", fontsize=4.1, color="#FFFFFF" if dark_bg else "#111111", fontweight="bold", zorder=6)
    ax_d.set_yticks(yd, [l for _, l, _ in adj_list], fontsize=4.3)
    ax_d.invert_yaxis()
    n_m = int(ac["n_adjudicators"])
    n_gains = max(int(ac["n_holm_standalone_better"]), int(ac["n_holm_blend_better"]))
    n_worse = int(ac["n_holm_standalone_worse"])
    ax_d.set_xlabel(f"Per-arch. abstention AUROC (n={ac['n_abst']}, {ac['n_mal']} mal.; {n_gains}/{n_m} Holm gains; {n_worse}/{n_m} worse)", fontsize=4.3)
    ax_d.set_xlim(0.45, 0.78)
    ax_d.grid(axis="x", color="#EAEAEA", lw=0.5)
    ax_d.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.7, columnspacing=0.4, handletextpad=0.2)
    ax_d.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.26, y=1.12)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    _save(fig, "fig4_vlm500_benchmark")


def main() -> int:
    stats = json.loads((PROCESSED_DIR / "paper_stats_verified.json").read_text(encoding="utf-8"))
    generate_fig1_study_design(stats)
    generate_fig2_transfer_melanoma_dca(stats)
    generate_fig3_shift_stress_test(stats)
    generate_fig4_vlm500_benchmark(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
