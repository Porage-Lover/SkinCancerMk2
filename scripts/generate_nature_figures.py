from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import beta as beta_dist

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"

# Strict Nature Communications readability floor: >= 5.0 pt everywhere at 180 mm print width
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
    title_size: float = 5.7,
    body_size: float = 5.0,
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
            y + h * 0.35,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#222222",
            linespacing=1.22,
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
# Figure 1 — Study Design & Leakage-Controlled Four-Pillar Framework
# ==============================================================================
def generate_fig1_study_design() -> None:
    fig, ax = plt.subplots(figsize=(180 / 25.4, 106 / 25.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.axis("off")

    headers = [
        (0.125, "1. Cohorts & Firewalls"),
        (0.388, "2. Encoders & Subspace Head"),
        (0.638, "3. Conformal & Shift Theory"),
        (0.878, "4. 2×2 VLM Parity & Uncertainty"),
    ]
    for sx, slabel in headers:
        ax.text(sx, 1.012, slabel, ha="center", va="center", fontsize=6.1, fontweight="bold", color=OI["gray"])
        ax.plot([sx - 0.098, sx + 0.098], [0.986, 0.986], color=OI["light_gray"], lw=0.8)

    # Column 1
    _box(
        ax, 0.015, 0.655, 0.220, 0.240,
        "Internal Tier-A Archives",
        "MILK10k (5,240) • BALD (666)\nDerm7pt (1,011) • PAD-UFES (1,891)\n5,287 train • 749 val • 1,099 test\n(104 acral • 6 FST IV–VI test)",
        fc=OI["bg_tint"], ec=OI["blue"],
    )
    _box(
        ax, 0.015, 0.365, 0.220, 0.225,
        "External Tier-B Clinics",
        "MRA-MIDAS (1,196) • DDI (656)\nDDI-2 (665) — 0% in training\n1,139 in-scope test • 2,261 shift\n(212 FST IV–VI • 9 acral test)",
        fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500",
    )
    _box(
        ax, 0.015, 0.105, 0.220, 0.195,
        "Leakage & Equity Firewalls",
        "401-stem overlap filter (−5 eval)\nClinician FST excluded from inputs\nAK=0 & AK=1 endpoint harmony\n4 internal + 1 ext. clusters locked",
        fc=OI["alert_tint"], ec=OI["vermilion"], title_color=OI["vermilion"], ls="--",
    )

    # Column 2
    _box(
        ax, 0.278, 0.625, 0.220, 0.270,
        "Three Rank-16 LoRA Encoders",
        "• DermFM-Zero (ViT-L/16)\n• DermLIP-PanDerm (ViT-B/16)\n• DINOv2 (ViT-B/14, general)\nDual-view + 4 metadata tokens\n+ 2 frozen zero-shot encoders",
        fc=OI["bg_tint"], ec=OI["blue"],
    )
    _box(
        ax, 0.278, 0.315, 0.220, 0.245,
        "Binary vs. 11-Class Subspace",
        "Primary: Equal-logit binary head\n(749-val T*=0.7413; OOF 0.9557)\nFrozen 11-class melanoma logit\n" + r"$l_{\mathrm{mel}}$ rescues +0.18–0.30 AUROC" + "\nSeverity-weighted risk score " + r"$r_\rho$",
        fc="#FFFFFF", ec=OI["blue"], lw=1.05,
    )
    _box(
        ax, 0.278, 0.105, 0.220, 0.145,
        "Optics & Spectrum-Shift DCA",
        "MILK10k tone proxy (optics check)\nPrevalence-adjusted DCA (2%–50%)\nPrimary-care 2% break-even spec.",
        fc="#FFFFFF", ec=OI["gray"],
    )

    # Column 3
    _box(
        ax, 0.540, 0.610, 0.196, 0.285,
        "Zero-Split Severity CRC",
        "Per-archive Cluster-Max & Dunn\n" + r"$\alpha_{\mathrm{fn}}=0.05$ • zero cross-site pool" + "\nSeverity-weighted CRC (" + r"$w_{\mathrm{mel}}$" + ")\n94.8% mel. (clamps sparse sites)\n2×2 factorial score × weight audit",
        fc=OI["safe_tint"], ec=OI["green"], title_color="#005F45", lw=1.05, title_size=5.6, body_size=5.0,
    )
    _box(
        ax, 0.540, 0.315, 0.196, 0.230,
        "Four-Regime Shift Taxonomy",
        "1. Covariate WCP (" + r"$p_\infty^{\mathrm{mal}}$" + " refusal)\n2. Label-Shift CP (MLLS failure)\n3. Streaming ACI vs. NexCP\n4. Beta-PAC onboarding bound\n(" + r"$n_{\mathrm{mal}} \geq 79$" + " / stratum)",
        fc="#FFFFFF", ec=OI["green"], title_color="#005F45", title_size=5.6, body_size=5.0,
    )
    _box(
        ax, 0.540, 0.105, 0.196, 0.145,
        "Conformal Triage Sets",
        "Low-risk monitor: {benign}\nAbstain / refer: {ben., mal.} / " + r"$\emptyset$" + "\nHigh-risk biopsy: {malignant}",
        fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500", title_size=5.6, body_size=5.0,
    )

    # Column 4
    _box(
        ax, 0.776, 0.610, 0.209, 0.285,
        "2×2 VLM Design (CUDA bf16)",
        "All 218 FST IV–VI + 113 acral (N=500)\n6 open VLMs / 3 lineages (3B–32B):\nQwen2.5-VL • MedGemma • Llama-3.2\n4-prompt construct audit (P1–P4)\n+ Tier-A LoRA MedGemma-4B",
        fc=OI["bg_tint"], ec=OI["purple"], title_color="#7A3E60", lw=1.05, title_size=5.5, body_size=5.0,
    )
    _box(
        ax, 0.776, 0.315, 0.209, 0.230,
        "Dual-View, CoT & Tie Audit",
        "27B/32B Dual-View Paired-139 (P1)\n220-tok CoT-500 → forced log-odds\nConstruct-aligned JSON tie collapse\nAbstention-zone complementarity\n(n=212 encoder abstentions)",
        fc="#FFFFFF", ec=OI["purple"], title_color="#7A3E60", title_size=5.5, body_size=5.0,
    )
    _box(
        ax, 0.776, 0.105, 0.209, 0.145,
        "Nested Frontier Reference",
        "Nested 120-case subset\nCloud Gemini 3.5 Flash & Flash-Lite\n(dual-view + verbalized scores)",
        fc="#FFFFFF", ec=OI["gray"], title_size=5.5, body_size=5.0,
    )

    p = BOX_PAD + 0.003
    _arrow(ax, 0.235 + p, 0.775, 0.278 - p, 0.775, color=OI["blue"])
    _poly_arrow(ax, [(0.235 + p, 0.478), (0.256, 0.478), (0.256, 0.695), (0.278 - p, 0.695)], color=OI["orange"], ls="--")
    ax.text(
        0.256, 0.586, "frozen inference", ha="center", va="center", rotation=90,
        fontsize=4.9, color="#9C6500", style="italic",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=5,
    )
    _arrow(ax, 0.388, 0.625 - p, 0.388, 0.560 + p, color=OI["blue"])
    _arrow(ax, 0.388, 0.315 - p, 0.388, 0.250 + p, color=OI["gray"])
    _poly_arrow(ax, [(0.498 + p, 0.460), (0.519, 0.460), (0.519, 0.750), (0.540 - p, 0.750)], color=OI["green"], lw=0.95)
    _arrow(ax, 0.498 + p, 0.430, 0.540 - p, 0.430, color=OI["green"], lw=0.95)
    _arrow(ax, 0.638, 0.610 - p, 0.638, 0.545 + p, color=OI["green"])
    _arrow(ax, 0.638, 0.315 - p, 0.638, 0.250 + p, color=OI["orange"])
    _poly_arrow(ax, [(0.498 + p, 0.495), (0.512, 0.495), (0.512, 0.942), (0.880, 0.942), (0.880, 0.895 + p)], color=OI["purple"], lw=0.9)
    ax.text(
        0.696, 0.960,
        "Zero-shot & Tier-A LoRA encoders benchmarked head-to-head on VLM-500 & abstention zone",
        ha="center", va="center", fontsize=5.0, color="#7A3E60", style="italic",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=5,
    )
    _arrow(ax, 0.880, 0.610 - p, 0.880, 0.545 + p, color=OI["purple"])
    _arrow(ax, 0.880, 0.315 - p, 0.880, 0.250 + p, color=OI["gray"])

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
    oa = stats["option_a_v2_stats"]
    t1 = oa["table1_matched_749"]

    # Panel a: Binary-Head Subspace Collapse (binary p_mal vs frozen head_11class l_mel)
    ax_a = fig.add_subplot(gs[0, 0])
    mvb = p1["subspace_collapse"]["melanoma_vs_benign"]
    cohorts_a = [
        ("OVERALL", "All\n(173 m.)"),
        ("TIER_A_INTERNAL", "Tier-A\n(127 m.)"),
        ("TIER_B_EXTERNAL", "Tier-B\n(46 m.)"),
        ("CLINICAL_ONLY", "Clinical\n(16 m.)"),
        ("FST_I_III", f"FST I–III\n({mvb['FST_I_III']['n_mel']} m.)"),
        ("FST_IV_VI", f"FST IV–VI\n({mvb['FST_IV_VI']['n_mel']} m.)"),
    ]
    xa = np.arange(len(cohorts_a))
    bw = 0.35
    b_vals, b_lo, b_hi = [], [], []
    h_vals, h_lo, h_hi = [], [], []
    p_hol = []
    for ck, _ in cohorts_a:
        d = mvb[ck]
        bv = d["binary_p_mal_auroc"]
        hv = d["head11_l_mel_auroc"]
        b_vals.append(bv)
        b_lo.append(max(0.0, bv - d["binary_p_mal_ci"][0]))
        b_hi.append(max(0.0, d["binary_p_mal_ci"][1] - bv))
        h_vals.append(hv)
        h_lo.append(max(0.0, hv - d["head11_l_mel_ci"][0]))
        h_hi.append(max(0.0, d["head11_l_mel_ci"][1] - hv))
        p_hol.append(d["cluster_boot_holm_p"])

    ax_a.bar(xa - bw / 2 - 0.015, b_vals, width=bw, color=OI["orange"], edgecolor="#222222", lw=0.45, label=r"Binary head ($p_{\mathrm{mal}}$)")
    ax_a.bar(xa + bw / 2 + 0.015, h_vals, width=bw, color=OI["blue"], edgecolor="#222222", lw=0.45, label=r"Frozen 11-class ($l_{\mathrm{mel}}$)")
    ax_a.errorbar(xa - bw / 2 - 0.015, b_vals, yerr=[b_lo, b_hi], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.6, zorder=5)
    ax_a.errorbar(xa + bw / 2 + 0.015, h_vals, yerr=[h_lo, h_hi], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.6, zorder=5)
    for i, (bv, hv, hhi, hp) in enumerate(zip(b_vals, h_vals, h_hi, p_hol)):
        star = "*" if hp < 0.05 else ""
        ax_a.text(i + bw / 2 + 0.015, min(0.995, hv + hhi + 0.018), f"+{hv - bv:.2f}{star}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=OI["blue"])
    ax_a.axhline(0.5, color="#888888", lw=0.65, ls=":")
    ax_a.set_xticks(xa, [c[1] for c in cohorts_a], fontsize=5.0)
    ax_a.set_ylabel("Melanoma vs. benign AUROC", fontsize=6.0)
    ax_a.set_ylim(0.18, 1.16)
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_a.text(
        0.50, 0.97, "* Cluster-boot Holm P < 0.05 (zero retraining)",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=4.9, color=OI["gray"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4),
    )
    ax_a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, columnspacing=0.6)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.12)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Zero-Split Per-Archive Severity-Weighted CRC (Cluster-Max) vs Binary Base & Pooled Floor
    ax_b = fig.add_subplot(gs[0, 1])
    crc = p1["severity_crc_and_patient_cluster"]["per_archive_crc_sweep"]
    sm_flr = t1["equal_logit_primary"]["stratified_melanoma"]
    ov_flr = t1["equal_logit_primary"]["cohorts"]["OVERALL"]["conformal_mel_floor"]

    cats_b = ["All mel.\n(n=173)", "Tier-B mel.\n(n=46)", "Clin. mel.\n(n=16)", "Ov. Spec.\n(n=1,116)", "TB Spec.\n(n=783)"]
    xb = np.arange(len(cats_b))
    c_bin = crc["binary_base"]["cluster_max"]
    c_r3 = crc["head11_rho3_w5"]["cluster_max"]
    c_r10 = crc["head11_rho10_w10"]["cluster_max"]
    tb_flr = t1["equal_logit_primary"]["cohorts"]["TIER_B_EXTERNAL"]["conformal_mel_floor"]

    series_b = [
        ("Binary base (per-arch.)", [100 * c_bin["melanoma"]["all_sens"], 100 * c_bin["melanoma"]["tier_b_sens"], 100 * c_bin["melanoma"]["clinical_sens"], 100 * c_bin["overall"]["spec"], 100 * c_bin["tier_b"]["spec"]], OI["orange"]),
        ("Head-11 CRC (ρ=3, w=5)", [100 * c_r3["melanoma"]["all_sens"], 100 * c_r3["melanoma"]["tier_b_sens"], 100 * c_r3["melanoma"]["clinical_sens"], 100 * c_r3["overall"]["spec"], 100 * c_r3["tier_b"]["spec"]], OI["sky"]),
        ("Head-11 CRC (ρ=10, w=10)", [100 * c_r10["melanoma"]["all_sens"], 100 * c_r10["melanoma"]["tier_b_sens"], 100 * c_r10["melanoma"]["clinical_sens"], 100 * c_r10["overall"]["spec"], 100 * c_r10["tier_b"]["spec"]], OI["blue"]),
        ("Pooled 7-arch. floor", [100 * sm_flr["all_melanoma"]["floor_sensitivity"], 100 * sm_flr["tier_b"]["floor_sensitivity"], 100 * sm_flr["clinical_only"]["floor_sensitivity"], 100 * ov_flr["specificity"], 100 * tb_flr["specificity"]], OI["purple"]),
    ]
    bw4 = 0.19
    offs4 = [-1.5 * bw4, -0.5 * bw4, 0.5 * bw4, 1.5 * bw4]
    for (lbl, vals, col), off in zip(series_b, offs4):
        bars = ax_b.bar(xb + off, vals, width=bw4, color=col, edgecolor="#222222", lw=0.4, label=lbl)
        for j, (rect, v) in enumerate(zip(bars, vals)):
            if lbl in ("Binary base (per-arch.)", "Head-11 CRC (ρ=10, w=10)"):
                txt = "100" if v >= 99.95 else f"{v:.1f}"
                dx_lbl = -0.04 if "Binary" in lbl else 0.01
                ax_b.text(
                    rect.get_x() + rect.get_width() / 2 + dx_lbl,
                    v + 2.0,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=4.5,
                    fontweight="bold" if "ρ=10" in lbl else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85),
                    zorder=5,
                )
    ax_b.axhline(95.0, color="#555555", lw=0.75, ls=":")
    ax_b.set_xticks(xb, cats_b, fontsize=5.1)
    ax_b.set_ylabel("Sensitivity or specificity (%)", fontsize=6.0)
    ax_b.set_ylim(0, 128)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.text(0.50, 0.98, "Per-archive Cluster-Max vs. cross-clinic pooled floor", transform=ax_b.transAxes, ha="center", va="top", fontsize=4.9, color=OI["gray"], bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4))
    ax_b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.9, columnspacing=0.45)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.12)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: MILK10k Optical Colorimetric Proxy vs Strictly External Tier-B Clinical/Multi-Mod. FST
    ax_c = fig.add_subplot(gs[1, 0])
    opt = p1["epidemiological_audits"]["milk10k_optical_proxy"]
    st_fst = p1["epidemiological_audits"]["straddling_fst_sensitivity"]
    tb_f13 = st_fst["tier_b_strict_fst_i_iii"]
    tb_f46 = st_fst["tier_b_strict_fst_iv_vi"]
    tones = [("tone_1", "Tone 1\n(n=15)"), ("tone_2", "Tone 2\n(n=70)"), ("tone_3", "Tone 3\n(n=475)"), ("tone_4", "Tone 4\n(n=149)"), ("tone_5", "Tone 5\n(n=49)")]
    xc = np.arange(len(tones) + 2)
    bin_c = [opt[k]["binary_auroc"] for k, _ in tones] + [tb_f13["binary_auroc"], tb_f46["binary_auroc"]]
    h11_c = [opt[k]["head11_auroc"] for k, _ in tones] + [tb_f13["head11_auroc"], tb_f46["head11_auroc"]]
    ax_c.plot(xc[:5], bin_c[:5], "o-", color=OI["orange"], markersize=3.8, lw=1.15, label="Binary equal-logit")
    ax_c.plot(xc[:5], h11_c[:5], "s-", color=OI["blue"], markersize=3.8, lw=1.15, label="Head-11 P(mal)")
    ax_c.bar(xc[5:] - 0.17, bin_c[5:], width=0.30, color=OI["orange"], edgecolor="#222222", lw=0.45)
    ax_c.bar(xc[5:] + 0.17, h11_c[5:], width=0.30, color=OI["blue"], edgecolor="#222222", lw=0.45)
    ax_c.axvline(4.5, color="#888888", lw=0.8, ls="--")
    ax_c.text(3, max(bin_c[3], h11_c[3]) + 0.018, f"{bin_c[3]:.3f}", ha="center", va="bottom", fontsize=4.9, color=OI["orange"], fontweight="bold")
    ax_c.text(4.00, bin_c[4] + 0.024, f"{bin_c[4]:.3f}", ha="center", va="bottom", fontsize=4.8, color=OI["orange"], fontweight="bold")
    for idx_v in (5, 6):
        ax_c.text(idx_v + 0.17, h11_c[idx_v] + 0.016, f"{h11_c[idx_v]:.3f}", ha="center", va="bottom", fontsize=4.9, color=OI["blue"], fontweight="bold")
    ax_c.text(2.0, 0.56, "MILK10k paired dermoscopy\n(darker colorimetric tones →)", ha="center", va="center", fontsize=5.0, color=OI["gray"], style="italic")
    ax_c.text(5.5, 0.965, "External Tier-B\nclin./multi-mod. FST", ha="center", va="center", fontsize=4.9, color=OI["vermilion"], style="italic")
    ax_c.set_xticks(xc, [l for _, l in tones] + [f"TB I–III\n(n={tb_f13['n']})", f"TB IV–VI\n(n={tb_f46['n']})"], fontsize=4.9)
    ax_c.set_ylabel("Malignancy AUROC", fontsize=6.0)
    ax_c.set_ylim(0.50, 1.05)
    ax_c.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0)
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.10)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel d: Calibration (Tier-A vs Tier-B) + Prevalence-Adjusted & 2% Spectrum-Shift DCA
    sub_d = gs[1, 1].subgridspec(1, 2, wspace=0.40)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    df_eq = pd.read_parquet(PROCESSED_DIR / "predictions_equal_logit_m749.parquet")
    m_te = (df_eq["split"] == "test") & (df_eq["biopsy_proven"] == True) & (df_eq["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    te_eq = df_eq.loc[m_te]
    p_eq = te_eq["p_mal"].to_numpy(dtype=np.float64)
    y_eq = te_eq["malignancy_binary"].to_numpy(dtype=np.float64)
    is_tb = te_eq["source_dataset"].isin(["mra_midas", "ddi", "ddi2"]).to_numpy()
    ece_ta = t1["equal_logit_primary"]["cohorts"]["TIER_A_INTERNAL"]["calibration"]["ece"]
    ece_tb = t1["equal_logit_primary"]["cohorts"]["TIER_B_EXTERNAL"]["calibration"]["ece"]
    bins = np.linspace(0.0, 1.0, 11)
    for mask_sub, lbl_s, col_s, mk_s in [
        (~is_tb, f"Tier-A ({ece_ta:.3f})", OI["green"], "o"),
        (is_tb, f"Tier-B ({ece_tb:.3f})", OI["vermilion"], "s"),
    ]:
        bx, by = [], []
        ps, ys = p_eq[mask_sub], y_eq[mask_sub]
        for i in range(10):
            mk = (ps >= bins[i]) & (ps <= bins[i + 1] if i == 9 else ps < bins[i + 1])
            if np.sum(mk) >= 5:
                bx.append(float(np.mean(ps[mk])))
                by.append(float(np.mean(ys[mk])))
        ax_d1.plot(bx, by, f"{mk_s}-", color=col_s, markersize=2.8, lw=1.0, label=lbl_s)
    ax_d1.plot([0, 1], [0, 1], color="#888888", lw=0.7, ls="--")
    cal_ov = t1["equal_logit_primary"]["cohorts"]["OVERALL"]["calibration"]
    citl_s = f"{cal_ov['citl']:+.3f}".replace("-", "−")
    ax_d1.text(
        0.04, 0.96, f"Slope {cal_ov['slope']:.3f}\nCITL {citl_s}\nECE {cal_ov['ece']:.3f}",
        transform=ax_d1.transAxes, va="top", ha="left", fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_d1.set_xlabel("Predicted risk", fontsize=5.8)
    ax_d1.set_ylabel("Observed fraction", fontsize=5.8)
    ax_d1.set_xlim(-0.02, 1.02)
    ax_d1.set_ylim(-0.02, 1.02)
    ax_d1.grid(True, color="#EAEAEA", lw=0.5)
    ax_d1.legend(frameon=True, facecolor="#FFFFFF", edgecolor=OI["light_gray"], loc="lower right", fontsize=4.9, handlelength=0.85, borderpad=0.22)
    ax_d1.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.34, y=1.10)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    # Right: Pure Cluster-Max Prevalence-Adjusted DCA (zero lesion-level splice; clean ticks!)
    dca_eq = oa["equal_logit_dca"]["overall_by_prev"]
    sp_dca = p1["epidemiological_audits"]["primary_care_2pct_spectrum_shift_dca"]
    spec_cm = p1["epidemiological_audits"]["specialist_dca_cluster_max"]
    pts_x = np.array([0.05, 0.10, 0.15, 0.20])
    pt_keys = ["pt_05", "pt_10", "pt_15", "pt_20"]
    for pk, plbl, col_p in [("20pct", "20%", OI["blue"]), ("10pct", "10%", OI["green"])]:
        base_nb = [spec_cm[pk][k]["base_cluster_max_nb"] for k in pt_keys]
        ta_nb = [spec_cm[pk][k]["treat_all_nb"] for k in pt_keys]
        ax_d2.plot(pts_x, base_nb, "o-", color=col_p, lw=1.05, markersize=2.5, label=f"Base {plbl}")
        ax_d2.plot(pts_x, ta_nb, ":", color=col_p, lw=0.85)
    xs_2 = np.array([0.02, 0.05, 0.10, 0.15, 0.20])
    k_2 = ["pt_02", "pt_05", "pt_10", "pt_15", "pt_20"]
    nb_2 = [sp_dca[k]["by_benign_spec_multiplier"]["mult_1.0x"]["base_nb"] for k in k_2]
    ta_2 = [sp_dca[k]["treat_all_nb"] for k in k_2]
    ax_d2.plot(xs_2, nb_2, "o-", color=OI["vermilion"], lw=1.05, markersize=2.5, label="Base 2%")
    ax_d2.plot(xs_2, ta_2, ":", color=OI["vermilion"], lw=0.85)
    prior2 = [dca_eq["2pct"][k]["prior_shift_cal_nb"] for k in pt_keys]
    ax_d2.plot(pts_x, prior2, "--", color=OI["vermilion"], lw=0.95, label="Prior 2%")
    crc10 = [spec_cm["10pct"][k]["crc_cluster_max_nb"] for k in pt_keys]
    ax_d2.plot(pts_x, crc10, "-.", color=OI["purple"], lw=1.0, label="CRC 10%")
    ax_d2.plot([], [], ":", color="#444444", lw=0.9, label="Treat-all")
    ax_d2.axhline(0.0, color="#000000", lw=0.75)
    ax_d2.set_xlabel(r"Threshold prob. ($p_t$)", fontsize=5.8)
    ax_d2.set_ylabel("Net clinical benefit", fontsize=5.8)
    ax_d2.set_xlim(0.01, 0.21)
    ax_d2.set_ylim(-0.15, 0.20)
    ax_d2.set_xticks([0.02, 0.05, 0.10, 0.15, 0.20], [".02", ".05", ".10", ".15", ".20"], fontsize=5.0)
    ax_d2.grid(True, color="#EAEAEA", lw=0.5)
    ax_d2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.8, handlelength=0.9, columnspacing=0.4)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    _save(fig, "fig2_transfer_melanoma_dca")


# ==============================================================================
# Figure 3 — Four-Regime Conformal Shift Taxonomy & Beta-PAC Accrual Law
# ==============================================================================
def generate_fig3_shift_stress_test(stats: dict) -> None:
    fig = plt.figure(figsize=(180 / 25.4, 158 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    sh = stats["shift_conformal_adaptation"]
    p1 = stats["natcomm_phase1"]
    lscp = p1["four_regime_shift"]["label_shift_cp"]
    nexcp = p1["four_regime_shift"]["nonexchangeable_cp"]
    curve = stats["tier_b_conformal_transfer_and_adaptation"]["low_shot_adaptation_curve"]

    # Panel a: Harmonized External Local Calibration (fst_stratified_dermoscopy_enabled=False) + WCP + Label-Shift CP
    ax_a = fig.add_subplot(gs[0, 0])
    order = ["25", "50", "100", "200", "50pct"]
    x_labels = ["25", "50", "100", "200", "50%\n(480/211)"]
    xs = np.arange(1, len(order) + 1, dtype=float)
    lsh = p1["four_regime_shift"]["low_shot_harmonized_curve"]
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

    mra_wcp = sh["wcp_by_target"]["MRA_MIDAS"]["wcp_label_free"]
    ax_a.scatter([0.05], [100.0 * mra_wcp["sensitivity"]], marker="*", s=54, color=OI["green"], edgecolor="#000000", lw=0.4, zorder=6, label="WCP 515-D MRA Sens.")
    ax_a.scatter([0.05], [100.0 * mra_wcp["specificity"]], marker="*", s=54, facecolor="white", edgecolor=OI["green"], lw=0.85, zorder=6, label="WCP 515-D MRA Spec.")

    # Plot Label-Shift CP marginal sensitivity (diagnostic falsification of pure label shift)
    lscp_t = lscp["targets"]
    ax_a.scatter([0.38], [100.0 * lscp_t["MRA_MIDAS"]["marginal_lscp_sens"]], marker="v", s=34, color=OI["purple"], edgecolor="#222222", lw=0.45, zorder=6, label="Marg. LS-CP MRA")
    ax_a.scatter([0.38], [100.0 * lscp_t["FST_IV_VI"]["marginal_lscp_sens"]], marker="v", s=34, color=OI["vermilion"], edgecolor="#222222", lw=0.55, zorder=6, label="Marg. LS-CP IV–VI")
    ax_a.text(0.45, 100.0 * lscp_t["FST_IV_VI"]["marginal_lscp_sens"] + 2.0, "Marg. LS-CP IV–VI\n(20.8% sens.)", fontsize=4.7, color=OI["vermilion"], ha="left", va="bottom", fontweight="bold")
    ax_a.axvline(0.65, color="#CCCCCC", lw=0.75, ls=":")
    ax_a.axhline(95.0, color="#666666", lw=0.65, ls=":")
    ax_a.text(
        0.97, 0.56,
        "LS-CP Brier −61% DDI-2,\nbut marg. cov. 85–91%\n& mel. sens. 0% (DDI-2/IV–VI)",
        transform=ax_a.transAxes, ha="right", va="center", fontsize=4.8,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_a.set_xticks(np.concatenate([[0.22], xs]), ["0\n(WCP/LS)"] + x_labels, fontsize=5.0)
    ax_a.set_xlim(-0.30, 5.35)
    ax_a.set_xlabel("External calibration budget (local biopsies)", fontsize=5.8)
    ax_a.set_ylabel("Rate ± SD (%)", fontsize=6.0)
    ax_a.set_ylim(-3, 107)
    ax_a.grid(True, color="#EAEAEA", lw=0.5)
    ax_a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.9, columnspacing=0.45, handlelength=1.0)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.18)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Streaming Selective-Labeling ACI vs Nonexchangeable CP (Barber 2023)
    ax_b = fig.add_subplot(gs[0, 1])
    aci_cohorts = [
        ("Pooled\n(2,261)", "TIER_B_POOLED"),
        ("MRA-MIDAS\n(960)", "MRA_MIDAS"),
        ("DDI\n(656)", "DDI"),
        ("DDI-2\n(645)", "DDI2"),
    ]
    xf = np.arange(len(aci_cohorts))
    regimes = [
        ("Naive ACI (0%)", "naive_selective", OI["gray"], "fb", "o"),
        ("NexCP (0%)", "selective_0pct", OI["purple"], "nex", "v"),
        ("NexCP (10%)", "audited_10pct", OI["sky"], "nex", "P"),
        ("IPW ACI (10%)", "ipw_audit_10pct", OI["orange"], "fb", "s"),
        ("Guarded DR (10%)", "audit_10pct", OI["blue"], "eg", "^"),
        ("Oracle ACI (UB)", "oracle", OI["green"], "fb", "D"),
    ]
    offs_r = np.linspace(-0.30, 0.30, len(regimes))
    for r_i, (r_lbl, r_key, r_col, kind, mk) in enumerate(regimes):
        if kind == "fb":
            mu_r = np.array([100.0 * sh["online_aci_feedback_regimes"][ck][r_key]["sensitivity_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * sh["online_aci_feedback_regimes"][ck][r_key]["sensitivity_sd"] for _, ck in aci_cohorts])
        elif kind == "nex":
            mu_r = np.array([100.0 * nexcp[ck][r_key]["rho_0.99"]["sens_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * nexcp[ck][r_key]["rho_0.99"]["sens_sd"] for _, ck in aci_cohorts])
        else:
            # Plot true streaming Guarded DR+Bank (standalone on MRA-MIDAS, never silently substituting WCP!)
            mu_r = np.array([
                100.0 * (
                    sh["ess_gated_dr_aci_by_target"][ck]["dr_aci_bank_standalone"][r_key]["sensitivity_mean"]
                    if "dr_aci_bank_standalone" in sh["ess_gated_dr_aci_by_target"][ck]
                    else sh["ess_gated_dr_aci_by_target"][ck]["routed"][r_key]["sensitivity_mean"]
                )
                for _, ck in aci_cohorts
            ])
            sd_r = np.array([
                100.0 * (
                    sh["ess_gated_dr_aci_by_target"][ck]["dr_aci_bank_standalone"][r_key]["sensitivity_sd"]
                    if "dr_aci_bank_standalone" in sh["ess_gated_dr_aci_by_target"][ck]
                    else sh["ess_gated_dr_aci_by_target"][ck]["routed"][r_key]["sensitivity_sd"]
                )
                for _, ck in aci_cohorts
            ])
        ax_b.errorbar(
            xf + offs_r[r_i], mu_r, yerr=[np.minimum(sd_r, mu_r), np.minimum(sd_r, 100.0 - mu_r)],
            fmt=mk, color=r_col, mec="#222222", mew=0.4, markersize=3.5, capsize=1.6, lw=0.8, label=r_lbl,
        )
    ax_b.axhline(95.0, color="#666666", lw=0.7, ls=":")
    ax_b.set_xticks(xf, [c[0] for c in aci_cohorts], fontsize=5.1)
    ax_b.set_xlabel("External target stream (delay d = 10 cases, 20 permutations)", fontsize=5.8)
    ax_b.set_ylabel("Cumulative sensitivity ± SD (%)", fontsize=6.0)
    ax_b.set_ylim(72, 104.5)
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.8, columnspacing=0.35, handletextpad=0.2)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.18)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: 10%-Audit Component Ablation Trade-Off
    ax_c = fig.add_subplot(gs[1, 0])
    ab10 = sh["eg_dr_aci_component_ablation_10pct"]
    variants = [
        ("ipw_baseline_a005", "IPW (0.05)", OI["gray"], "o"),
        ("ipw_baseline_a001", "IPW (0.01)", OI["orange"], "s"),
        ("aipw_sqrt_bank_a005", "DR+Bank (0.05)", OI["sky"], "^"),
        ("full_dr_bank_unguarded_a001", "Unguarded (0.01)", OI["vermilion"], "X"),
        ("full_dr_bank_a001", "Guarded DR+Bank (0.01)", OI["blue"], "D"),
    ]
    cohort_offsets = [
        ("TIER_B_POOLED", "Pooled", "-", "#555555", (27.8, 96.4), (0.35, -0.18), (-0.35, 0.18)),
        ("DDI", "DDI", "--", "#C86D51", (2.8, 91.5), (0.35, -0.35), (0.0, 0.0)),
        ("DDI2", "DDI-2", ":", "#3A7CA5", (15.5, 99.3), (-0.35, 0.35), (0.0, 0.0)),
    ]
    for ck, clbl, ls, c_line, lbl_xy, (dx_f, dy_f), (dx_u, dy_u) in cohort_offsets:
        xs_c = [100.0 * ab10[ck][vk]["effective_specificity_mean"] for vk, _, _, _ in variants]
        ys_c = [100.0 * ab10[ck][vk]["sensitivity_mean"] for vk, _, _, _ in variants]
        ax_c.plot(xs_c, ys_c, color=c_line, ls=ls, lw=0.85, alpha=0.7, zorder=1)
        ax_c.annotate(
            clbl, xy=(xs_c[-1] + dx_f, ys_c[-1] + dy_f), xytext=lbl_xy,
            fontsize=5.1, fontweight="bold", color=c_line,
            arrowprops=dict(arrowstyle="-", color=c_line, lw=0.7, shrinkA=1, shrinkB=4), zorder=6,
        )
        for v_i, ((vk, _, col, mk), xv, yv) in enumerate(zip(variants, xs_c, ys_c)):
            ffrac = ab10[ck][vk]["q1_freeze_frac_mean"]
            sz = 18.0 + 92.0 * ffrac
            x_plot, y_plot = (xv + dx_f, yv + dy_f) if v_i == 4 else ((xv + dx_u, yv + dy_u) if v_i == 3 else (xv, yv))
            ax_c.scatter([x_plot], [y_plot], s=sz, color=col, marker=mk, edgecolor="#222222", lw=0.45, zorder=4)
    ax_c.axhline(95.0, color="#666666", lw=0.7, ls=":")
    ax_c.set_xlabel("Effective specificity after audit workload (%)", fontsize=5.8)
    ax_c.set_ylabel("Cumulative sensitivity (%)", fontsize=6.0)
    ax_c.set_xlim(1.5, 34.5)
    ax_c.set_ylim(83.5, 101.6)
    ax_c.grid(True, color="#EAEAEA", lw=0.5)
    leg_c = [plt.Line2D([0], [0], marker=mk, color=col, mec="#222222", mew=0.4, lw=0, markersize=3.8, label=lbl) for _, lbl, col, mk in variants]
    ax_c.legend(handles=leg_c, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.9, columnspacing=0.4, handletextpad=0.2)
    # Bubble-area key for freeze fraction
    for bx_k, f_k, lbl_k in [(3.5, 0.0, "0%"), (7.8, 0.30, "30%"), (12.8, 0.60, "60%")]:
        ax_c.scatter([bx_k], [84.7], s=18.0 + 92.0 * f_k, color="#CCCCCC", edgecolor="#333333", lw=0.45, zorder=5)
        ax_c.text(bx_k + 1.1, 84.7, lbl_k, ha="left", va="center", fontsize=4.5, color=OI["gray"])
    ax_c.text(2.4, 86.2, r"Bubble area = $q_1=1$ freeze %:", ha="left", va="bottom", fontsize=4.6, color=OI["gray"], style="italic")
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.16)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel d: Beta-Order-Statistic PAC Hospital Onboarding Law (PURE THEORY — replaces bug-fix panel!)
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
        "Illustrative uniform PAC bound\n"
        + r"$n_{\mathrm{mal}} \geq 79$ patients / stratum:"
        + f"\n{bp79['biopsies_mra']} MRA • {bp79['biopsies_ddi']} DDI\n"
        + f"{bp79['biopsies_fst46']} IV–VI • {bp79['biopsies_ddi2']} DDI-2 biopsies\n(90.48% floor; n=78 spike 4.37%)",
        xy=(79, 90.48), xytext=(94, 48.0),
        fontsize=4.6, color="#005F45", fontweight="bold",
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
    lora = p2["lora_medgemma4b_run2"]
    enc = p2["encoder_baselines_vlm500"]

    # Panel a: Complete 2x2 Parity Matrix (Zero-Shot vs Tier-A LoRA x Encoders vs VLMs)
    ax_a = fig.add_subplot(gs[0, 0])
    cohorts_a = [("overall", "All\n(500)"), ("tier_a", "Tier-A\n(197)"), ("tier_b", "Tier-B\n(303)"), ("fst_iv_vi", "IV–VI\n(218)"), ("acral", "Acral\n(113)")]
    models_a = [
        ("ZS DermLIP (0 LoRA)", zs2d["dermlip_panderm_zeroshot"]["native"], OI["green"], "s"),
        ("ZS MG-27B (P1)", c2a["medgemma_27b_it"]["prompts"]["P1_mal_aligned"]["native"], OI["orange"], "^"),
        ("ZS Qwen-32B (P1)", c2a["qwen2_5_vl_32b"]["prompts"]["P1_mal_aligned"]["native"], OI["sky"], "v"),
        ("LoRA MG-4B (Tier-A)", lora["native"], OI["vermilion"], "D"),
        ("LoRA Head-11 Enc.", enc["head11_rho1"]["native"], OI["blue"], "o"),
    ]
    xa = np.arange(len(cohorts_a))
    offs = np.linspace(-0.28, 0.28, len(models_a))
    for i, (lbl, nd, col, mk) in enumerate(models_a):
        ys = [nd[ck]["auroc"] for ck, _ in cohorts_a]
        lo = [max(0.0, nd[ck]["auroc"] - nd[ck]["auroc_ci"][0]) for ck, _ in cohorts_a]
        hi = [max(0.0, nd[ck]["auroc_ci"][1] - nd[ck]["auroc"]) for ck, _ in cohorts_a]
        ax_a.errorbar(xa + offs[i], ys, yerr=[lo, hi], fmt=mk, color=col, mec="#222222", mew=0.35, markersize=3.5, capsize=1.3, lw=0.75, label=lbl)
    # Highlight ZS DermLIP FST IV-VI win (0.7581) cleanly ABOVE without crossing MG-27B or Acral error bars!
    ax_a.annotate(
        "ZS DermLIP 0.758\n(Holm P=0.012 vs MG-27B)",
        xy=(3 + offs[0], 0.7581), xytext=(2.05, 0.945),
        fontsize=4.7, fontweight="bold", color="#005F45",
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

    # Panel b: Prompt-Construct Misalignment Reversal (P3 Biopsy -> P1 Malignancy) + Verbalized Tie Collapse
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
        hp = e["p1_vs_p3_overall"]["delong_holm_p"]
        col_arr = OI["green"] if p1v >= p3 else OI["vermilion"]
        ax_b.annotate("", xy=(p1v, i), xytext=(p3, i), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=col_arr, lw=1.35, shrinkA=3.5, shrinkB=4.0), zorder=3)
        ax_b.scatter([p3], [i], s=26, facecolor="white", edgecolor="#222222", lw=0.85, zorder=4, label="P3 (biopsy prompt)" if i == 0 else None)
        ax_b.scatter([p1v], [i], s=30, facecolor=col_arr, edgecolor="#222222", lw=0.5, zorder=5, label="P1 (malignancy aligned)" if i == 0 else None)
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
    ax_b.text(0.98, 0.06, "Right: 5-fold spec.\nP1 log-odds → verbal JSON\n(* Holm P<0.05)", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=4.7, color=OI["gray"], bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.4))
    leg_b = [
        plt.Line2D([0], [0], marker="o", mfc="white", mec="#222222", mew=0.85, lw=0, ms=4.2, label="P3 (biopsy)"),
        plt.Line2D([0], [0], marker="o", mfc=OI["green"], mec="#222222", mew=0.5, lw=0, ms=4.4, label="P1 ≥ P3"),
        plt.Line2D([0], [0], marker="o", mfc=OI["vermilion"], mec="#222222", mew=0.5, lw=0, ms=4.4, label="P1 < P3"),
    ]
    ax_b.legend(handles=leg_b, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.8, columnspacing=0.4, handletextpad=0.2)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.16, y=1.15)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: Flagship Dual-View Paired-139 (2B, P1) & Controlled Test-Time CoT-500 (2C)
    sub_c = gs[1, 0].subgridspec(1, 2, wspace=0.38)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    dv_tags = [("medgemma_4b_it", "MG4"), ("medgemma_27b_it", "MG27"), ("qwen2_5_vl_7b", "Q7"), ("qwen2_5_vl_32b", "Q32")]
    xc1 = np.arange(len(dv_tags))
    for i, (t, lbl) in enumerate(dv_tags):
        r = dv2b[t]["P1_mal_aligned"]
        sv, dv = r["single_auroc"], r["dual_auroc"]
        hp = r["delong_holm_p"]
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

    # Right subpanel: Direct P1 vs 220-token CoT-500 (Overall AUROC)
    for i, (t, lbl) in enumerate(dv_tags):
        d_v = c2a[t]["prompts"]["P1_mal_aligned"]["native"]["overall"]["auroc"]
        c_v = cot2c[t]["native"]["overall"]["auroc"]
        ax_c2.plot([i, i], [d_v, c_v], color=OI["orange"], lw=1.2, zorder=2)
        ax_c2.scatter([i], [d_v], s=24, facecolor="white", edgecolor="#222222", lw=0.8, zorder=4, label="Direct P1" if i == 0 else None)
        ax_c2.scatter([i], [c_v], s=28, facecolor=OI["orange"], edgecolor="#222222", lw=0.5, zorder=5, label="CoT-220" if i == 0 else None)
    ax_c2.axhline(0.5, color="#888888", lw=0.55, ls=":")
    ax_c2.text(0.50, 0.06, "All 4 CoT Δ: n.s.\n(Holm P ≥ 0.24)", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=4.7, color=OI["gray"])
    ax_c2.set_xticks(xc1, [l for _, l in dv_tags], fontsize=4.9)
    ax_c2.set_xlim(-0.5, 3.5)
    ax_c2.set_ylim(0.45, 0.78)
    ax_c2.set_ylabel("VLM-500 AUROC (CoT)", fontsize=5.6)
    ax_c2.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_c2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.8, columnspacing=0.3, handletextpad=0.2)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    # Panel d: Conformal-Abstention Complementarity — ALL 13 adjudicators with Holm significance!
    ax_d = fig.add_subplot(gs[1, 1])
    ac = p2["abstention_complementarity_phase2"]["head11_rho10"]
    enc_a = ac["encoder_auroc"]
    adj = ac["adjudicators"]
    adj_list = [
        ("medgemma_4b_tierA_lora", "LoRA MG-4B (Tier-A)", OI["vermilion"]),
        ("dermlip_panderm_zeroshot", "ZS DermLIP-PanDerm", OI["green"]),
        ("qwen2_5_vl_3b_instruct_P1", "ZS Qwen-3B (P1)", OI["sky"]),
        ("qwen2_5_vl_32b_cot", "ZS Qwen-32B (CoT)", OI["orange"]),
        ("medgemma_27b_it_P1", "ZS MG-27B (P1)", OI["purple"]),
        ("medgemma_4b_it_cot", "ZS MG-4B (CoT)", OI["orange"]),
        ("medgemma_27b_it_cot", "ZS MG-27B (CoT)", OI["orange"]),
        ("qwen2_5_vl_32b_P1", "ZS Qwen-32B (P1)", OI["sky"]),
        ("medgemma_4b_it_P1", "ZS MG-4B (P1)", OI["purple"]),
        ("qwen2_5_vl_7b_cot", "ZS Qwen-7B (CoT)", OI["orange"]),
        ("dermfm_zero_zeroshot", "ZS DermFM-Zero", OI["green"]),
        ("qwen2_5_vl_7b_P1", "ZS Qwen-7B (P1)", OI["sky"]),
        ("llama_3_2_11b_vision_P1", "ZS Llama-11B (P1)", OI["gray"]),
    ]
    # Sort descending by AUROC cleanly
    adj_list = sorted(adj_list, key=lambda x: adj[x[0]]["auroc"], reverse=True)
    yd = np.arange(len(adj_list))
    vals_d = [adj[k]["auroc"] for k, _, _ in adj_list]
    blends_d = [adj[k]["rank_blend_auroc"] for k, _, _ in adj_list]
    cols_d = [c for _, _, c in adj_list]
    ps_raw = [adj[k]["delong_p_vs_encoder"] for k, _, _ in adj_list]
    ps_holm = [adj[k]["delong_holm_p_vs_encoder"] for k, _, _ in adj_list]

    ax_d.barh(yd, vals_d, height=0.66, color=cols_d, alpha=0.82, edgecolor="#222222", lw=0.4)
    ax_d.scatter(blends_d, yd, marker="D", s=15, facecolor="white", edgecolor="#000000", lw=0.7, zorder=5, label="50/50 rank blend w/ Enc.")
    ax_d.axvline(enc_a, color=OI["blue"], lw=1.2, ls="--", label=f"Encoder ({enc_a:.3f})")
    ax_d.axvline(0.5, color="#888888", lw=0.6, ls=":")
    for i, (v, pr, ph, col_i) in enumerate(zip(vals_d, ps_raw, ps_holm, cols_d)):
        sig = "‡" if ph < 0.05 else ("†" if pr < 0.05 else "")
        light_bg = col_i in (OI["orange"], OI["sky"]) or v <= 0.56
        ax_d.text(v - 0.006, i, f"{v:.3f}{sig}", va="center", ha="right", fontsize=4.4, color="#111111" if light_bg else "#FFFFFF", fontweight="bold")
    ax_d.set_yticks(yd, [l for _, l, _ in adj_list], fontsize=4.6)
    ax_d.invert_yaxis()
    ax_d.set_xlabel(f"Abstention-zone AUROC (n={ac['n_abst']}, {ac['n_mal_abst']} mal.; † raw P<0.05, 0/13 Holm)", fontsize=4.8)
    ax_d.set_xlim(0.45, 0.78)
    ax_d.grid(axis="x", color="#EAEAEA", lw=0.5)
    ax_d.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=4.8, columnspacing=0.4, handletextpad=0.2)
    ax_d.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.26, y=1.12)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    _save(fig, "fig4_vlm500_benchmark")


def main() -> int:
    stats = json.loads((PROCESSED_DIR / "paper_stats_verified.json").read_text(encoding="utf-8"))
    generate_fig1_study_design()
    generate_fig2_transfer_melanoma_dca(stats)
    generate_fig3_shift_stress_test(stats)
    generate_fig4_vlm500_benchmark(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
