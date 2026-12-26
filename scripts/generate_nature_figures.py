from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"

# Strict Nature Portfolio readability floor: >= 5.0 pt everywhere at final print width (180 mm)
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.labelsize": 6.5,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "legend.fontsize": 5.2,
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
    title_size: float = 5.9,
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
        y + h * 0.76 if body else y + h / 2,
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
            linespacing=1.18,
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
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=3.8,head_width=2.3",
            color=color,
            linewidth=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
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
        ax.plot(
            [p[0] for p in pts[:-1]],
            [p[1] for p in pts[:-1]],
            color=color,
            lw=lw,
            ls=ls,
            zorder=zorder,
        )
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls, zorder=zorder)


def generate_fig1_architecture() -> None:
    # Tall enough for >= 5.0 pt text and zero arrow/border collisions
    fig, ax = plt.subplots(figsize=(180 / 25.4, 114 / 25.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.axis("off")

    headers = [
        (0.090, "1. Input & Firewall"),
        (0.275, "2. Feedback & Routing"),
        (0.465, "3. Ensemble Fusion"),
        (0.675, "4. Shift-Adaptive Conformal"),
        (0.890, "5. Routed Guidelines"),
    ]
    for sx, slabel in headers:
        ax.text(sx, 0.992, slabel, ha="center", va="center", fontsize=6.2, fontweight="bold", color=OI["gray"])
        ax.plot([sx - 0.078, sx + 0.078], [0.968, 0.968], color=OI["light_gray"], lw=0.8)

    # Column 1 (x=0.02..0.16, padded outer x=0.01..0.17)
    _box(ax, 0.020, 0.625, 0.140, 0.220, "Imaging Modality", "Paired (derm + clinical)\nDermoscopy only\nClinical photo only\n(224×224 canonical)", fc=OI["bg_tint"], ec=OI["blue"])
    _box(ax, 0.020, 0.345, 0.140, 0.200, "Clinical Metadata", "Age, Sex, Anatomical\nSite, Derived Domain\n(4 embedded tokens)", fc=OI["bg_tint"], ec=OI["blue"])
    _box(ax, 0.020, 0.115, 0.140, 0.150, "Skin-Tone Firewall", "Clinician FST & MILK\ntone excluded from\nall classifier inputs", fc=OI["alert_tint"], ec=OI["vermilion"], title_color=OI["vermilion"], ls="--")

    # Column 2 (x=0.205..0.345, padded outer x=0.195..0.355)
    _box(ax, 0.205, 0.615, 0.140, 0.230, "MedSAM Feedback", "Non-blocking retake hint\n(not diagnostic filter)\nArea ≥ 0.005 (869/877)\nMONET: derm/paired only", fc="#FFFFFF", ec=OI["orange"], title_color="#9C6500")
    _box(ax, 0.205, 0.345, 0.140, 0.200, "Anatomical Router", "Deterministic site map:\n• Non-acral cutaneous\n• Acral glabrous\n• Nail / mucosal (OOS)", fc="#FFFFFF", ec=OI["blue"])
    _box(ax, 0.205, 0.115, 0.140, 0.150, "OOS Short-Circuit", "Immediate specialist\nreferral for subungual\nand mucosal lesions", fc=OI["alert_tint"], ec=OI["vermilion"], title_color=OI["vermilion"])

    # Column 3 (x=0.390..0.540, padded outer x=0.380..0.550)
    _box(ax, 0.390, 0.595, 0.150, 0.250, "LoRA Encoders", "• DermFM-Zero (ViT-L/16)\n• DermLIP-PanDerm\n  (ViT-B/16)\n• DINOv2 (ViT-B/14)\n(Clin. spec. tested sep.)", fc=OI["bg_tint"], ec=OI["blue"])
    _box(ax, 0.390, 0.275, 0.150, 0.240, "Dual-View Stack", "Missing-token masking\n6-token fusion Transformer\nval-fit L2 logistic stack\nTemperature-scaled risk", fc="#FFFFFF", ec=OI["blue"], lw=1.05)
    ax.text(0.465, 0.165, "Tier-A training only\n(MRA-MIDAS, DDI, DDI-2\n100% outside training)", ha="center", va="center", fontsize=5.0, color=OI["gray"], linespacing=1.2)

    # Column 4 (x=0.600..0.750, padded outer x=0.590..0.760) — cleanly separated vertical gaps!
    _box(
        ax,
        0.600,
        0.520,
        0.150,
        0.325,
        r"$p_\infty$-Gated Conformal",
        "Exact Vovk quantile $S_{(k)}$\n"
        + r"$\alpha_{\mathrm{fn}}$ = 0.05  |  $\alpha_{\mathrm{fp}}$ = 0.15"
        + "\n\nUnlabeled Tibshirani gate:\n"
        + r"• $\mathrm{med}(p_\infty)\leq\alpha_{\mathrm{fn}}$: WCP (0 lbl)"
        + "\n"
        + r"• $\mathrm{med}(p_\infty)>\alpha_{\mathrm{fn}}$: DR-ACI"
        + "\n---\nRef.: 50% site-cal Mondrian",
        fc=OI["safe_tint"],
        ec=OI["green"],
        title_color="#005F45",
        lw=1.05,
        body_size=4.60,
    )
    _box(ax, 0.610, 0.355, 0.140, 0.095, "Low-Risk Monitor", "Set = {benign}", fc="#FFFFFF", ec=OI["green"], title_color="#005F45", body_size=5.0)
    _box(ax, 0.610, 0.215, 0.140, 0.095, "Abstain / Refer", r"Set = {ben., mal.} / $\emptyset$", fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500", body_size=5.0)
    _box(ax, 0.610, 0.075, 0.140, 0.095, "High-Risk Biopsy", "Set = {malignant}", fc=OI["alert_tint"], ec=OI["vermilion"], title_color=OI["vermilion"], body_size=5.0)

    # Column 5 (x=0.815..0.975, padded outer x=0.805..0.985)
    _box(ax, 0.815, 0.640, 0.160, 0.205, "Dermoscopic Checklists", "7-point (non-acral) |\nBRAAFF (acral)\nBootstrapped Platt 95% CIs\nGated off if clinical-only", fc="#FFFFFF", ec=OI["purple"], title_color="#7A3E60")
    _box(ax, 0.815, 0.365, 0.160, 0.205, "Reference Retrieval", "Whitened nearest-3 bank\nBiopsy-proven train cases\n" + r"10th-pct & $n_{\mathrm{mal}}\geq 20$ guard" + "\nTransparent FST flag", fc="#FFFFFF", ec=OI["sky"], title_color="#00588A")
    _box(ax, 0.815, 0.085, 0.160, 0.210, "Category-Routed RAG", "Summed-family NCCN/AAD\n0.0% query cancer bleed\n0.0% benign surgical prose\nExtractive verbatim quotes", fc="#FFFFFF", ec=OI["gray"], title_color="#222222")

    # Padded outer edges: box_x - 0.010, box_x + w + 0.010, box_y - 0.010, box_y + h + 0.010
    p = BOX_PAD + 0.002
    _arrow(ax, 0.160 + p, 0.735, 0.205 - p, 0.735)
    _arrow(ax, 0.160 + p, 0.445, 0.205 - p, 0.445)
    _arrow(ax, 0.275, 0.615 - p, 0.275, 0.545 + p)
    _arrow(ax, 0.275, 0.345 - p, 0.275, 0.265 + p, color=OI["vermilion"], ls="--")
    _arrow(ax, 0.345 + p, 0.725, 0.390 - p, 0.725)
    _arrow(ax, 0.345 + p, 0.430, 0.390 - p, 0.430)
    _arrow(ax, 0.465, 0.595 - p, 0.465, 0.515 + p)

    # Dual-View Stack -> Conformal Controller (clean elbow into left side of Box 4)
    _poly_arrow(ax, [(0.540 + p, 0.405), (0.568, 0.405), (0.568, 0.680), (0.600 - p, 0.680)], color=OI["green"], lw=0.95)

    # Conformal Controller -> ALL THREE triage boxes via a clean vertical bus on the left!
    bus_x = 0.586
    ax.plot([0.675, 0.675], [0.520 - p, 0.482], color=OI["green"], lw=0.9, zorder=2)
    ax.plot([0.675, bus_x, bus_x], [0.482, 0.482, 0.122], color=OI["green"], lw=0.9, zorder=2)
    _arrow(ax, bus_x, 0.402, 0.610 - p, 0.402, color=OI["green"], lw=0.9)
    _arrow(ax, bus_x, 0.262, 0.610 - p, 0.262, color=OI["orange"], lw=0.9)
    _arrow(ax, bus_x, 0.122, 0.610 - p, 0.122, color=OI["vermilion"], lw=0.9)

    # LoRA Encoders -> Dermoscopic Checklists routed cleanly ABOVE Column 4 (zero overlap!)
    _poly_arrow(
        ax,
        [(0.465, 0.845 + p), (0.465, 0.896), (0.790, 0.896), (0.790, 0.742), (0.815 - p, 0.742)],
        color=OI["purple"],
        lw=0.85,
    )

    # Dual-View Stack -> Reference Retrieval routed cleanly BELOW Column 4's top box through the y=0.495 corridor!
    _poly_arrow(
        ax,
        [(0.540 + p, 0.355), (0.558, 0.355), (0.558, 0.494), (0.778, 0.494), (0.778, 0.468), (0.815 - p, 0.468)],
        color=OI["sky"],
        lw=0.85,
    )

    # Triage outputs -> Category-Routed RAG via right-side collector spine
    rag_bus_x = 0.782
    ax.plot([0.750 + p, rag_bus_x], [0.402, 0.402], color=OI["gray"], lw=0.8, zorder=2)
    ax.plot([0.750 + p, rag_bus_x], [0.262, 0.262], color=OI["gray"], lw=0.8, zorder=2)
    ax.plot([0.750 + p, rag_bus_x], [0.122, 0.122], color=OI["gray"], lw=0.8, zorder=2)
    ax.plot([rag_bus_x, rag_bus_x], [0.402, 0.122], color=OI["gray"], lw=0.8, zorder=2)
    _arrow(ax, rag_bus_x, 0.190, 0.815 - p, 0.190, color=OI["gray"], lw=0.85)

    # Skin-tone firewall bypass routed along bottom (y=0.032) and top (y=0.922), zero intersections!
    bypass_pts = [(0.090, 0.115 - p), (0.090, 0.032), (0.568, 0.032), (0.568, 0.922), (0.798, 0.922), (0.798, 0.515)]
    ax.plot([pt[0] for pt in bypass_pts], [pt[1] for pt in bypass_pts], color=OI["vermilion"], ls=":", lw=0.9, zorder=1)
    _arrow(ax, 0.675, 0.922, 0.675, 0.845 + p, color=OI["vermilion"], lw=0.9, ls=":")
    _arrow(ax, 0.798, 0.515, 0.815 - p, 0.515, color=OI["vermilion"], lw=0.85, ls=":")
    ax.text(
        0.580,
        0.942,
        "Clinician skin tone routed strictly downstream (conformal strata, retrieval filter when available, equity audit)",
        ha="center",
        va="center",
        fontsize=5.0,
        color=OI["vermilion"],
        style="italic",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.95),
        zorder=5,
    )

    _save(fig, "fig1_architecture")


def generate_fig2_external_conformal_and_adaptation(stats: dict) -> None:
    fig = plt.figure(figsize=(180 / 25.4, 158 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    # Panel a: 3 Backbones + Val. Logistic Stack AUROC/AUPRC (N=2,238)
    ax_a = fig.add_subplot(gs[0, 0])
    em = stats["multi_backbone_ensemble"]["methods"]
    specs_a = [
        ("DermFM-Zero", stats["backbones"]["dermfm_zero"], OI["blue"], "bb"),
        ("DermLIP-PanDerm", stats["backbones"]["dermlip_panderm"], OI["green"], "bb"),
        ("DINOv2 ViT-B/14", stats["backbones"]["dinov2_vitb14"], OI["orange"], "bb"),
        ("Val. Logistic Stack", em["val_logistic_stack"], OI["purple"], "ens"),
    ]
    cohorts = [("OVERALL", "Overall\n(N=2,238)"), ("FST_IV_VI", "FST IV–VI\n(N=218)"), ("ACRAL_GLABROUS", "Acral\n(N=113)")]
    x_base = np.arange(len(cohorts))
    offsets = [-0.27, -0.09, 0.09, 0.27]
    for i, (lbl, src, col, kind) in enumerate(specs_a):
        ay, alo, ahi, py, plo, phi = [], [], [], [], [], []
        for ck, _ in cohorts:
            if kind == "bb":
                d = src["overall"] if ck == "OVERALL" else src["by_fst_stratum"][ck] if ck == "FST_IV_VI" else src["by_anatomical_domain"][ck]
            else:
                d = src[ck]
            ay.append(d["auroc"]); alo.append(d["auroc"] - d["auroc_ci_low"]); ahi.append(d["auroc_ci_high"] - d["auroc"])
            py.append(d["auprc"]); plo.append(d["auprc"] - d["auprc_ci_low"]); phi.append(d["auprc_ci_high"] - d["auprc"])
        xp = x_base + offsets[i]
        ax_a.errorbar(xp - 0.035, ay, yerr=[alo, ahi], fmt="o", color=col, markersize=3.5, capsize=1.6, lw=0.85)
        ax_a.errorbar(xp + 0.035, py, yerr=[plo, phi], fmt="s", mfc="white", mec=col, ecolor=col, markersize=3.1, capsize=1.6, lw=0.75)
    ax_a.set_xticks(x_base, [lbl for _, lbl in cohorts], fontsize=5.4)
    ax_a.set_ylabel("Score (95% cluster CI)", fontsize=6.2)
    ax_a.set_ylim(0.18, 1.04)
    ax_a.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_a.axhline(0.5, color="#AAAAAA", lw=0.6, ls=":")
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.12, y=1.12)
    h1 = [plt.Line2D([0], [0], marker="o", color=c, lw=0.9, markersize=3.4, label=l) for l, _, c, _ in specs_a] + [
        plt.Line2D([0], [0], marker="o", color="#333333", lw=0, markersize=3.4, label="AUROC (filled)"),
        plt.Line2D([0], [0], marker="s", mfc="white", mec="#333333", lw=0, markersize=3.2, label="AUPRC (open)"),
    ]
    ax_a.legend(handles=h1, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), handletextpad=0.28, columnspacing=0.55, fontsize=5.0)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel b: Static Calibration Budget (left) + Dedicated Streaming Shift Control Sens ± SD (right, own y-axis!)
    sub_b = gs[0, 1].subgridspec(1, 2, wspace=0.34, width_ratios=[1.15, 1.25])
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    ax_b2 = fig.add_subplot(sub_b[0, 1])
    curve = stats["tier_b_conformal_transfer_and_adaptation"]["low_shot_adaptation_curve"]
    sh = stats["shift_conformal_adaptation"]
    order = ["0", "25", "50", "100", "200", "50pct"]
    x_labels = ["0\n(ZS)", "25", "50", "100", "200", "50%\n(480/211)"]
    xs = np.arange(len(order))

    for ck, lbl, col, ls, mk in [
        ("FST_IV_VI", "IV–VI Sens.", OI["vermilion"], "-", "o"),
        ("FST_IV_VI", "IV–VI Spec.", OI["vermilion"], "--", "s"),
        ("MRA_MIDAS", "MRA Sens.", OI["blue"], "-", "^"),
        ("MRA_MIDAS", "MRA Spec.", OI["blue"], "--", "D"),
    ]:
        metric = "sensitivity" if "Sens" in lbl else "specificity"
        mu = np.array([100.0 * curve[k]["cohorts"][ck][f"{metric}_mean"] for k in order])
        sd = np.array([100.0 * curve[k]["cohorts"][ck][f"{metric}_sd"] for k in order])
        ax_b1.plot(xs, mu, color=col, ls=ls, marker=mk, markersize=2.8, lw=1.0, label=lbl)
        ax_b1.fill_between(xs, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=col, alpha=0.11, lw=0)

    # Zero-label WCP on MRA-MIDAS (distinct filled/open stars for Sens vs Spec!)
    mra_wcp = sh["wcp_by_target"]["MRA_MIDAS"]["wcp_label_free"]
    ax_b1.scatter([0.14], [100.0 * mra_wcp["sensitivity"]], marker="*", s=46, color=OI["green"], edgecolor="#000000", lw=0.35, zorder=6, label="MRA WCP Sens.")
    ax_b1.scatter([0.14], [100.0 * mra_wcp["specificity"]], marker="*", s=46, facecolor="white", edgecolor=OI["green"], lw=0.75, zorder=6, label="MRA WCP Spec.")
    ax_b1.axhline(95.0, color="#666666", lw=0.6, ls=":")
    ax_b1.set_xticks(xs, x_labels, fontsize=4.8)
    ax_b1.set_xlabel("Static ext. cal. budget", fontsize=5.6)
    ax_b1.set_ylabel("Rate ± SD (%)", fontsize=6.0)
    ax_b1.set_ylim(-3, 105)
    ax_b1.grid(True, color="#EAEAEA", lw=0.5)
    ax_b1.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.26, y=1.12)
    ax_b1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=4.65, handlelength=0.9, columnspacing=0.75, handletextpad=0.25)
    ax_b1.spines["top"].set_visible(False); ax_b1.spines["right"].set_visible(False)

    # Dedicated streaming shift control strip with own y-axis (60–102%) and clipped upper error bars (<=100%)
    aci_cohorts = [
        ("Pool\n2,261", "TIER_B_POOLED"),
        ("MRA\n960", "MRA_MIDAS"),
        ("DDI\n656", "DDI"),
        ("DDI-2\n645", "DDI2"),
    ]
    regimes = [
        ("Naive π=0", "naive_selective", OI["light_gray"], "fb"),
        ("IPW 10%", "ipw_audit_10pct", OI["orange"], "fb"),
        (r"$p_\infty$-Gated 10%", "audit_10pct", OI["blue"], "eg"),
        ("Oracle (UB)", "oracle", OI["green"], "fb"),
    ]
    xf = np.arange(len(aci_cohorts))
    bw = 0.19
    for r_i, (r_lbl, r_key, r_col, src_kind) in enumerate(regimes):
        if src_kind == "fb":
            mu_r = np.array([100.0 * sh["online_aci_feedback_regimes"][ck][r_key]["sensitivity_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * sh["online_aci_feedback_regimes"][ck][r_key]["sensitivity_sd"] for _, ck in aci_cohorts])
        else:
            mu_r = np.array([100.0 * sh["ess_gated_dr_aci_by_target"][ck]["routed"][r_key]["sensitivity_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * sh["ess_gated_dr_aci_by_target"][ck]["routed"][r_key]["sensitivity_sd"] for _, ck in aci_cohorts])
        yerr_hi = np.minimum(sd_r, 100.0 - mu_r)
        yerr_lo = np.minimum(sd_r, mu_r)
        ax_b2.bar(
            xf + (r_i - 1.5) * bw,
            mu_r,
            width=bw,
            yerr=[yerr_lo, yerr_hi],
            capsize=1.2,
            error_kw=dict(lw=0.55, ecolor="#222222"),
            color=r_col,
            edgecolor="#222222",
            lw=0.35,
            label=r_lbl,
        )
    ax_b2.axhline(95.0, color="#666666", lw=0.6, ls=":")
    ax_b2.set_xticks(xf, [lbl for lbl, _ in aci_cohorts], fontsize=5.0)
    ax_b2.set_xlabel("Streaming shift control (d=10)", fontsize=5.4)
    ax_b2.set_ylabel("Sensitivity ± SD (%)", fontsize=5.6)
    ax_b2.set_ylim(60, 102)
    ax_b2.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=4.8, handlelength=0.8, columnspacing=0.45, handletextpad=0.25)
    ax_b2.spines["top"].set_visible(False); ax_b2.spines["right"].set_visible(False)

    # Panel c: Pareto curves (alpha_fn sweep 0.01–0.20; Standalone DermFM-Zero — NO clipping!)
    ax_c = fig.add_subplot(gs[1, 0])
    pareto_df = pd.read_csv(PROCESSED_DIR / "conformal_pareto.csv")
    for g_label, gdf, col, ls in [
        ("Overall (N=2,238)", pareto_df, OI["blue"], "-"),
        ("Non-acral FST IV–VI (n=215)", pareto_df[pareto_df["stratum_key"].str.contains("FST_IV_VI")], OI["vermilion"], "--"),
        ("Acral glabrous (N=113)", pareto_df[pareto_df["stratum_key"].str.contains("ACRAL_GLABROUS")], OI["green"], "-."),
    ]:
        xs_p, ys_p, a05_xy = [], [], None
        for alpha_fn, sub in gdf.groupby("alpha_fn"):
            n_tot = float(sub["n_test_total"].sum()); n_mal = float(sub["n_test_malignant"].sum())
            ref = float((sub["referral_burden"] * sub["n_test_total"]).sum() / n_tot)
            fnr = float((sub["fn_miscoverage_rate"] * sub["n_test_malignant"]).sum() / n_mal)
            xs_p.append(100.0 * ref); ys_p.append(100.0 * fnr)
            if abs(float(alpha_fn) - 0.05) < 1e-6:
                a05_xy = (100.0 * ref, 100.0 * fnr)
        ax_c.plot(xs_p, ys_p, color=col, linestyle=ls, lw=1.2, label=g_label)
        if a05_xy is not None:
            ax_c.scatter([a05_xy[0]], [a05_xy[1]], color=col, s=28, zorder=5, edgecolor="#000000", lw=0.55)
    ax_c.axhline(5.0, color="#666666", lw=0.7, ls=":")
    ax_c.text(46.0, 5.5, r"Safety target $\alpha_{\mathrm{fn}}$ = 5%", fontsize=5.2, color="#444444")
    ax_c.set_xlabel("Referral burden (% of lesions referred)", fontsize=6.0)
    ax_c.set_ylabel("False-negative miscoverage (%)", fontsize=6.0)
    ax_c.set_xlim(44, 100); ax_c.set_ylim(-0.6, 20.5)
    ax_c.grid(True, color="#EAEAEA", lw=0.5)
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.12)
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.1, title="Standalone DermFM-Zero", title_fontsize=5.2)
    ax_c.text(0.03, 0.08, r"Filled circles: $\alpha_{\mathrm{fn}}$ = 0.05", transform=ax_c.transAxes, fontsize=5.1, color=OI["gray"])
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel d: Calibration (Val. Logistic Stack, exact 3-decimal CITL) + Prevalence-Adjusted DCA with Treat-All/None
    sub_gs = gs[1, 1].subgridspec(1, 2, wspace=0.40)
    ax_d1 = fig.add_subplot(sub_gs[0, 0])
    ax_d2 = fig.add_subplot(sub_gs[0, 1])

    pred_ens = pd.read_parquet(PROCESSED_DIR / "predictions_ensemble.parquet")
    td = pred_ens[(pred_ens["split"] == "test") & (pred_ens["biopsy_proven"] == True) & (pred_ens["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")]  # noqa: E712
    y_t = td["malignancy_binary"].to_numpy(dtype=np.float64)
    p_t = td["p_mal"].to_numpy(dtype=np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    bx, by = [], []
    for i in range(10):
        mk = (p_t >= bins[i]) & (p_t <= bins[i + 1] if i == 9 else p_t < bins[i + 1])
        if np.any(mk):
            bx.append(float(np.mean(p_t[mk]))); by.append(float(np.mean(y_t[mk])))
    ax_d1.plot([0, 1], [0, 1], color="#888888", lw=0.7, ls="--")
    ax_d1.plot(bx, by, "o-", color=OI["purple"], markersize=3.1, lw=1.1)
    cal_m = em["val_logistic_stack"]["OVERALL"]["calibration"]
    ax_d1.text(
        0.04,
        0.96,
        f"Val. Logistic Stack\nSlope {cal_m['slope']:.3f}\nCITL {cal_m['citl']:+.3f}\nECE {cal_m['ece']:.3f}",
        transform=ax_d1.transAxes,
        va="top",
        ha="left",
        fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_d1.set_xlabel("Predicted risk", fontsize=5.8); ax_d1.set_ylabel("Observed fraction", fontsize=5.8)
    ax_d1.set_xlim(-0.02, 1.02); ax_d1.set_ylim(-0.02, 1.02)
    ax_d1.grid(True, color="#EAEAEA", lw=0.5)
    ax_d1.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.34)
    ax_d1.spines["top"].set_visible(False); ax_d1.spines["right"].set_visible(False)

    pdca = stats["multi_backbone_ensemble"]["prevalence_adjusted_dca_ensemble"]["prevalences"]
    pts = np.asarray(pdca["10pct"]["thresholds"])
    ax_d2.plot(pts, pdca["raw_52pct"]["conformal_nb"], color=OI["blue"], lw=1.05, label="Conf. 52.2%")
    ax_d2.plot(pts, pdca["10pct"]["conformal_nb"], color=OI["green"], lw=1.05, label="Conf. 10%")
    ax_d2.plot(pts, pdca["10pct"]["bayes_nb"], color=OI["green"], lw=0.85, ls="--", label="Prior-shift 10%")
    ax_d2.plot(pts, pdca["10pct"]["treat_all_nb"], color=OI["green"], lw=0.65, ls=":", alpha=0.8)
    ax_d2.plot(pts, pdca["5pct"]["conformal_nb"], color=OI["orange"], lw=1.0, label="Conf. 5%")
    ax_d2.plot(pts, pdca["2pct"]["conformal_nb"], color=OI["vermilion"], lw=1.05, label="Conf. 2%")
    ax_d2.plot(pts, pdca["2pct"]["bayes_nb"], color=OI["vermilion"], lw=0.85, ls="--", label="Prior-shift 2%")
    ax_d2.plot(pts, pdca["2pct"]["treat_all_nb"], color=OI["vermilion"], lw=0.65, ls=":", alpha=0.8, label="Treat all (dotted)")
    ax_d2.axhline(0.0, color="#000000", lw=0.7)
    ax_d2.text(0.197, 0.010, "Treat none", ha="right", va="bottom", fontsize=4.8, color="#222222")
    ax_d2.set_xlabel("Threshold prob. ($p_t$)", fontsize=5.8); ax_d2.set_ylabel("Net clinical benefit", fontsize=5.8)
    ax_d2.set_xlim(0.02, 0.20); ax_d2.set_ylim(-0.14, 0.54)
    ax_d2.grid(True, color="#EAEAEA", lw=0.5)
    ax_d2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.01), fontsize=4.6, handlelength=1.0, columnspacing=0.4, handletextpad=0.25)
    ax_d2.spines["top"].set_visible(False); ax_d2.spines["right"].set_visible(False)

    _save(fig, "fig2_external_conformal_and_adaptation")


def generate_fig3_vlm_fair_benchmark(stats: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 72 / 25.4), gridspec_kw={"width_ratios": [1.05, 1.25, 1.15]})
    plt.subplots_adjust(wspace=0.38, top=0.74)

    v500 = stats["vlm500_benchmark"]
    ov5 = v500["cohorts_500"]["OVERALL_500"]
    pool = pd.read_parquet(PROCESSED_DIR / "vlm500_pool.parquet")
    vpreds = pd.read_parquet(PROCESSED_DIR / "vlm500_predictions.parquet")
    ens = pd.read_parquet(PROCESSED_DIR / "predictions_ensemble.parquet")
    emap = dict(zip(ens["lesion_uid"].astype(str), ens["p_mal"].to_numpy(dtype=np.float64)))
    y = pool["malignancy_binary"].to_numpy(dtype=np.int64)
    p_ens = np.array([emap[str(u)] for u in pool["lesion_uid"]], dtype=np.float64)

    def _vcol(tag: str, col: str) -> np.ndarray:
        return vpreds[vpreds["model_tag"] == tag].set_index("lesion_uid").loc[pool["lesion_uid"], col].to_numpy(dtype=np.float64)

    p_q3 = _vcol("qwen2_5_vl_3b_instruct", "p_logprob")
    p_q7 = _vcol("qwen2_5_vl_7b", "p_logprob")
    p_q32 = _vcol("qwen2_5_vl_32b", "p_logprob")
    p_mg4 = _vcol("medgemma_4b_it", "p_logprob")
    p_mg27 = _vcol("medgemma_27b_it", "p_logprob")

    # Panel a: Square 1:1 ROC curves across all 5 harmonized native-bf16 VLMs + Ensemble
    ax_a = axes[0]
    for s_arr, key, lbl, col, ls in [
        (p_ens, "p_mal_ensemble", "Ensemble", OI["blue"], "-"),
        (p_q3, "qwen2_5_vl_3b_instruct_logprob", "Qwen-3B (lp)", OI["purple"], ":"),
        (p_q7, "qwen2_5_vl_7b_logprob", "Qwen-7B (lp)", OI["vermilion"], "--"),
        (p_q32, "qwen2_5_vl_32b_logprob", "Qwen-32B (lp)", OI["sky"], "-."),
        (p_mg4, "medgemma_4b_it_logprob", "MG-4B (lp)", OI["orange"], (0, (3, 1, 1, 1))),
        (p_mg27, "medgemma_27b_it_logprob", "MG-27B (lp)", OI["green"], (0, (5, 1))),
    ]:
        fpr, tpr, _ = roc_curve(y, s_arr)
        d = ov5[key]
        ax_a.plot(fpr, tpr, color=col, ls=ls, lw=1.05, label=f"{lbl} ({d['auroc']:.4f})")
    ax_a.plot([0, 1], [0, 1], color="#888888", lw=0.65, ls=":")
    ax_a.set_box_aspect(1)
    ax_a.set_xlabel("False-positive rate (1 − spec.)", fontsize=6.0)
    ax_a.set_ylabel("True-positive rate (sens.)", fontsize=6.0)
    ax_a.set_xlim(-0.02, 1.02); ax_a.set_ylim(-0.02, 1.02)
    ax_a.grid(True, color="#EAEAEA", lw=0.5)
    ax_a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=4.8, handlelength=1.1, columnspacing=0.45, handletextpad=0.25)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.18, y=1.30)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel b: 3B-32B Verbalized Tie Collapse vs Exact Logprobs (5-fold CV split conformal on N=500)
    ax_b = axes[1]
    ab_items = [
        (f"Ens.\n({ov5['p_mal_ensemble']['n_unique_scores']})", "p_mal_ensemble", OI["blue"]),
        (f"Q3\nlp\n({ov5['qwen2_5_vl_3b_instruct_logprob']['n_unique_scores']})", "qwen2_5_vl_3b_instruct_logprob", OI["purple"]),
        (f"Q3\nvb\n({ov5['qwen2_5_vl_3b_instruct_verbal']['n_unique_scores']})", "qwen2_5_vl_3b_instruct_verbal", "#E5BBD2"),
        (f"Q7\nlp\n({ov5['qwen2_5_vl_7b_logprob']['n_unique_scores']})", "qwen2_5_vl_7b_logprob", OI["vermilion"]),
        (f"Q7\nvb\n({ov5['qwen2_5_vl_7b_verbal']['n_unique_scores']})", "qwen2_5_vl_7b_verbal", "#F2A880"),
        (f"Q32\nlp\n({ov5['qwen2_5_vl_32b_logprob']['n_unique_scores']})", "qwen2_5_vl_32b_logprob", OI["sky"]),
        (f"Q32\nvb\n({ov5['qwen2_5_vl_32b_verbal']['n_unique_scores']})", "qwen2_5_vl_32b_verbal", "#BCE0F5"),
        (f"MG4\nlp\n({ov5['medgemma_4b_it_logprob']['n_unique_scores']})", "medgemma_4b_it_logprob", OI["orange"]),
        (f"MG4\nvb\n({ov5['medgemma_4b_it_verbal']['n_unique_scores']})", "medgemma_4b_it_verbal", "#F0C080"),
        (f"MG27\nlp\n({ov5['medgemma_27b_it_logprob']['n_unique_scores']})", "medgemma_27b_it_logprob", OI["green"]),
        (f"MG27\nvb\n({ov5['medgemma_27b_it_verbal']['n_unique_scores']})", "medgemma_27b_it_verbal", "#8CD1B8"),
    ]
    xb = np.arange(len(ab_items))
    abst_v = [100.0 * ov5[k]["cvplus_global"]["abstention_rate"] for _, k, _ in ab_items]
    spec_v = [100.0 * ov5[k]["cvplus_global"]["specificity"] for _, k, _ in ab_items]
    bars = ax_b.bar(xb, abst_v, width=0.68, color=[c for _, _, c in ab_items], edgecolor="#222222", lw=0.35, label="Abstention (%)")
    ax_b.plot(xb, spec_v, "D", mfc="white", mec="#000000", mew=0.55, markersize=2.6, zorder=5, label="Specificity (%)")
    for rect, av in zip(bars, abst_v):
        ax_b.text(rect.get_x() + rect.get_width() / 2, av + 1.8, f"{av:.0f}", ha="center", va="bottom", fontsize=4.3, rotation=0)
    ax_b.set_xticks(xb, [lbl for lbl, _, _ in ab_items], fontsize=4.1)
    ax_b.set_xlabel("Model & score (6-dec. unique count)", fontsize=5.6)
    ax_b.set_ylabel(r"5-fold Abst. (%)  |  $\diamond$ Spec. (%)", fontsize=5.8)
    ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=5.1, handlelength=0.9)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.16, y=1.30)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel c: Powered Subgroups (N=500) + Nested 120 — centered bar clusters, NO 1.1 tick, clean legend above!
    ax_c = axes[2]
    n120 = v500["nested_120_4way"]
    c_fst = v500["cohorts_500"]["FST_IV_VI_218"]
    c_acr = v500["cohorts_500"]["ACRAL_113"]
    groups_c = [
        ("All\n(500)", [ov5["p_mal_ensemble"]["auroc"], ov5["qwen2_5_vl_3b_instruct_logprob"]["auroc"], ov5["qwen2_5_vl_7b_logprob"]["auroc"], ov5["qwen2_5_vl_32b_logprob"]["auroc"], ov5["medgemma_27b_it_logprob"]["auroc"], ov5["medgemma_4b_it_logprob"]["auroc"]]),
        ("IV–VI\n(218)", [c_fst["p_mal_ensemble"]["auroc"], c_fst["qwen2_5_vl_3b_instruct_logprob"]["auroc"], c_fst["qwen2_5_vl_7b_logprob"]["auroc"], c_fst["qwen2_5_vl_32b_logprob"]["auroc"], c_fst["medgemma_27b_it_logprob"]["auroc"], c_fst["medgemma_4b_it_logprob"]["auroc"]]),
        ("Acral\n(113)", [c_acr["p_mal_ensemble"]["auroc"], c_acr["qwen2_5_vl_3b_instruct_logprob"]["auroc"], c_acr["qwen2_5_vl_7b_logprob"]["auroc"], c_acr["qwen2_5_vl_32b_logprob"]["auroc"], c_acr["medgemma_27b_it_logprob"]["auroc"], c_acr["medgemma_4b_it_logprob"]["auroc"]]),
        ("Nest.\n(120)", [n120["p_mal_ensemble"]["auroc"], n120["qwen2_5_vl_3b_instruct_logprob"]["auroc"], n120["qwen2_5_vl_7b_logprob"]["auroc"], n120["qwen2_5_vl_32b_logprob"]["auroc"], n120["medgemma_27b_it_logprob"]["auroc"], n120["medgemma_4b_it_logprob"]["auroc"], n120["gemini_3_5_flash_verbal"]["auroc"]]),
    ]
    bar_styles = [
        ("Ensemble", OI["blue"]),
        ("Q3B (lp)", OI["purple"]),
        ("Q7B (lp)", OI["vermilion"]),
        ("Q32B (lp)", OI["sky"]),
        ("MG-27B (lp)", OI["green"]),
        ("MG-4B (lp)", OI["orange"]),
        ("Gemini 3.5 F.", "#444444"),
    ]
    w = 0.115
    for g_idx, (_, vals) in enumerate(groups_c):
        m = len(vals)
        offsets_g = (np.arange(m) - (m - 1) / 2.0) * w
        for b_i, val in enumerate(vals):
            ax_c.bar(g_idx + offsets_g[b_i], val, width=w, color=bar_styles[b_i][1], edgecolor="#222222", lw=0.30)
    ax_c.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax_c.set_xticks(np.arange(len(groups_c)), [g[0] for g in groups_c], fontsize=5.2)
    ax_c.set_ylabel("AUROC", fontsize=6.0)
    ax_c.set_ylim(0.35, 1.03)
    ax_c.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_c.grid(axis="y", color="#EAEAEA", lw=0.5)
    leg_handles = [mpatches.Patch(facecolor=col, edgecolor="#222222", lw=0.35, label=lbl) for lbl, col in bar_styles]
    ax_c.legend(handles=leg_handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.48, 1.02), fontsize=4.6, handlelength=0.75, columnspacing=0.38, handletextpad=0.25)
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.18, y=1.30)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    _save(fig, "fig3_vlm_fair_benchmark")


def generate_fig4_pipeline_audits(stats: dict) -> None:
    fig = plt.figure(figsize=(180 / 25.4, 96 / 25.4))
    gs = fig.add_gridspec(1, 3, wspace=0.40, width_ratios=[1.05, 1.15, 1.25])

    sub_a = gs[0, 0].subgridspec(2, 1, hspace=0.58)
    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[1, 0])
    med = stats["pipeline_module_audits"]["medsam_qc_gate"]
    med_v = stats["pipeline_module_audits"]["medsam_qc_gate_extended"]["val_calibrated_gate"]
    q_cats = [("OVERALL", "All"), ("FST_I_III", "I–III"), ("FST_IV_VI", "IV–VI"), ("BALD", "BALD")]
    xq = np.arange(len(q_cats))
    val_rates = [100.0 * med_v[k]["pass_rate"] for k, _ in q_cats]
    ax_a1.bar(xq - 0.18, [100.0 * med[k]["pass_rate"] for k, _ in q_cats], color=OI["light_gray"], width=0.35, edgecolor="#222222", lw=0.38, label="Default")
    ax_a1.bar(xq + 0.18, val_rates, color=OI["blue"], width=0.35, edgecolor="#222222", lw=0.38, label="val-cal.")
    # Explicit comparison bracket between val-cal. FST I-III (x=1.18) and FST IV-VI (x=2.18)
    yb = max(val_rates[1], val_rates[2]) + 7.0
    ax_a1.plot([1.18, 1.18, 2.18, 2.18], [yb - 3.5, yb, yb, yb - 3.5], color="#222222", lw=0.65)
    ax_a1.text(1.68, yb + 2.5, f"Fisher P={med_v['fst_parity_fisher_exact_p']:.2f}", ha="center", va="bottom", fontsize=4.9)
    ax_a1.set_xticks(xq, [lbl for _, lbl in q_cats], fontsize=5.2)
    ax_a1.set_ylabel("QC pass (%)", fontsize=5.8)
    ax_a1.set_ylim(0, 124)
    ax_a1.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.0, handlelength=0.8, columnspacing=0.6)
    ax_a1.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.24, y=1.08)
    ax_a1.spines["top"].set_visible(False); ax_a1.spines["right"].set_visible(False)

    mon = stats["pipeline_module_audits"]["monet_artifact_mlp_retrained"]["milk10k_attributes"]
    m_keys = ["ulceration_crust", "hair", "vasculature_vessels", "erythema", "pigmentation", "gel_water_drop", "pen_ink"]
    m_short = {"ulceration_crust": "Ulcer.", "hair": "Hair", "vasculature_vessels": "Vess.", "erythema": "Eryth.", "pigmentation": "Pigm.", "gel_water_drop": "Gel", "pen_ink": "Ink"}
    xm = np.arange(len(m_keys))
    ax_a2.bar(xm, [mon[k]["auroc_bin05"] for k in m_keys], color=[OI["orange"]] * 5 + [OI["vermilion"], OI["vermilion"]], width=0.62, edgecolor="#222222", lw=0.4)
    ax_a2.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax_a2.set_xticks(xm, [m_short[k] for k in m_keys], fontsize=5.0, rotation=24, ha="right")
    ax_a2.set_ylabel("MONET AUROC", fontsize=5.8)
    ax_a2.set_ylim(0.35, 1.05)
    ax_a2.legend(
        handles=[
            mpatches.Patch(facecolor=OI["orange"], edgecolor="#222222", lw=0.4, label="Clinical sign"),
            mpatches.Patch(facecolor=OI["vermilion"], edgecolor="#222222", lw=0.4, label="Artifact"),
        ],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=4.9,
        handlelength=0.8,
        columnspacing=0.5,
    )
    ax_a2.spines["top"].set_visible(False); ax_a2.spines["right"].set_visible(False)

    # Panel b: Concepts (Macro AUROC) | Retrieval Concordance & FST IV-VI Equity Caveat
    ax_b = fig.add_subplot(gs[0, 1])
    ch = stats["pipeline_module_audits"]["concept_heads"]
    fa = stats["pipeline_module_audits"]["faiss_phenotype_retrieval"]
    labels_b = ["Derm7pt\n(n=94)", "BRAAFF\n(n=99)", "Retr.\nPrec@3", "Retr.\nMaj. acc", "IV–VI\nMaj. sens"]
    vals_b = [
        ch["derm7pt"]["macro_auroc"],
        ch["braaff"]["macro_auroc_bin05"],
        fa["OVERALL"]["precision_at_3_concordance"],
        fa["OVERALL"]["majority_vote_accuracy"],
        fa["FST_IV_VI"]["majority_vote_sensitivity"],
    ]
    xb = np.arange(len(labels_b))
    bars_b = ax_b.bar(xb, vals_b, color=[OI["purple"], OI["green"], OI["sky"], OI["blue"], OI["vermilion"]], width=0.60, edgecolor="#222222", lw=0.45)
    for rect, v in zip(bars_b, vals_b):
        ax_b.text(rect.get_x() + rect.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=5.0)
    ax_b.axvline(1.5, color="#CCCCCC", lw=0.75, ls="--")
    ax_b.text(0.5, 1.11, "Macro AUROC", ha="center", va="top", fontsize=5.0, color=OI["gray"])
    ax_b.text(3.0, 1.11, "Retrieval (n=1,992)", ha="center", va="top", fontsize=5.0, color=OI["gray"])
    ax_b.text(4.0, vals_b[4] + 0.085, "Quarantined\n" + r"($n_{\mathrm{mal}}<20$)", ha="center", va="bottom", fontsize=4.5, color=OI["vermilion"], style="italic")
    ax_b.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax_b.set_xticks(xb, labels_b, fontsize=5.0)
    ax_b.set_ylabel("Score (AUROC / rate)", fontsize=6.0)
    ax_b.set_ylim(0, 1.15)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.18, y=1.04)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel c: Missing-metadata ablation (top) + Explicit-value RAG audit (bottom)
    sub_c = gs[0, 2].subgridspec(2, 1, hspace=0.58)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[1, 0])
    abl_df = pd.read_parquet(PROCESSED_DIR / "ablation_missing_metadata.parquet")
    groups_c = [
        abl_df.loc[abl_df["source_dataset"] == "ddi", "p_mal_unmasked"].to_numpy(),
        abl_df.loc[abl_df["source_dataset"] == "ddi", "p_mal_masked"].to_numpy(),
        abl_df.loc[abl_df["source_dataset"] == "ddi2", "p_mal_unmasked"].to_numpy(),
        abl_df.loc[abl_df["source_dataset"] == "ddi2", "p_mal_masked"].to_numpy(),
    ]
    bp = ax_c1.boxplot(groups_c, positions=[1, 1.75, 2.85, 3.6], widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="#000000", lw=0.9))
    for patch, col in zip(bp["boxes"], [OI["vermilion"], OI["blue"], OI["vermilion"], OI["blue"]]):
        patch.set_facecolor(col); patch.set_alpha(0.6); patch.set_edgecolor("#222222"); patch.set_linewidth(0.5)
    ax_c1.set_xticks([1.375, 3.225], ["DDI (missing meta)", "DDI-2 (present meta)"], fontsize=5.1)
    ax_c1.set_ylabel("Risk score", fontsize=5.8)
    ax_c1.set_ylim(-0.04, 1.12)
    ax_c1.legend(
        handles=[
            mpatches.Patch(facecolor=OI["vermilion"], alpha=0.6, edgecolor="#222222", lw=0.5, label="Unmasked"),
            mpatches.Patch(facecolor=OI["blue"], alpha=0.6, edgecolor="#222222", lw=0.5, label="Masked"),
        ],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=5.0,
        handlelength=0.9,
        columnspacing=0.6,
    )
    ax_c1.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.22, y=1.08)
    ax_c1.spines["top"].set_visible(False); ax_c1.spines["right"].set_visible(False)

    r2 = stats["rag_retrieval_relevance_audit_v2"]
    u_q = r2["unfiltered"]["query_to_guideline"]["OVERALL"]
    rt_q = r2["category_routed"]["query_to_guideline"]["OVERALL"]
    u_e = r2["unfiltered"]["ground_truth_biopsy_to_guideline"]["OVERALL"]
    rt_e = r2["category_routed"]["ground_truth_biopsy_to_guideline"]["OVERALL"]
    u_b = r2["unfiltered"]["non_3class_72_cases"]["low_risk_monitor_benign"]
    rt_b = r2["category_routed"]["non_3class_72_cases"]["low_risk_monitor_benign"]
    rag = stats["rag_faithfulness_audit_120"]

    rl = ["Q→G\nPrec@4", "Query\nbleed", "E2E\nbleed", "Benign\nsurg.", "Llama\nverb."]
    v_unf = [
        100.0 * u_q["precision_at_4"],
        100.0 * u_q["wrong_cancer_bleed_rate"],
        100.0 * u_e["wrong_cancer_bleed_rate"],
        100.0 * u_b["invasive_term_rate"],
        100.0 * rag["first_pass_verbatim_substring_pass_rate"],
    ]
    v_rt = [
        100.0 * rt_q["precision_at_4"],
        100.0 * rt_q["wrong_cancer_bleed_rate"],
        100.0 * rt_e["wrong_cancer_bleed_rate"],
        100.0 * rt_b["invasive_term_rate"],
        100.0,
    ]
    xr = np.arange(len(rl))
    b1 = ax_c2.bar(xr - 0.18, v_unf, width=0.35, color=OI["orange"], edgecolor="#222222", lw=0.38, label="Baseline / 1st pass")
    b2 = ax_c2.bar(xr + 0.18, v_rt, width=0.35, color=OI["green"], edgecolor="#222222", lw=0.38, label="Routed / extractive")
    for rect, v in zip(b1, v_unf):
        ax_c2.text(rect.get_x() + rect.get_width() / 2, v + 2.2, f"{v:.0f}", ha="center", va="bottom", fontsize=4.6)
    for rect, v in zip(b2, v_rt):
        ax_c2.text(rect.get_x() + rect.get_width() / 2, v + 2.2, f"{v:.0f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold" if v == 0.0 else "normal")
    ax_c2.axvline(3.5, color="#CCCCCC", lw=0.7, ls="--")
    ax_c2.set_xticks(xr, rl, fontsize=4.8)
    ax_c2.set_ylabel("Audit rate (%)", fontsize=5.8)
    ax_c2.set_ylim(0, 120)
    ax_c2.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=4.8, handlelength=0.8, columnspacing=0.45)
    ax_c2.spines["top"].set_visible(False); ax_c2.spines["right"].set_visible(False)

    _save(fig, "fig4_pipeline_audits")


def main() -> int:
    stats = json.loads((PROCESSED_DIR / "paper_stats_verified.json").read_text(encoding="utf-8"))
    generate_fig1_architecture()
    generate_fig2_external_conformal_and_adaptation(stats)
    generate_fig3_vlm_fair_benchmark(stats)
    generate_fig4_pipeline_audits(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
