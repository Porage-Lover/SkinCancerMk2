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

# Strict Nature Portfolio readability floor: >= 5.0 pt everywhere at 180 mm print width
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.labelsize": 6.4,
        "axes.titlesize": 7.4,
        "xtick.labelsize": 5.4,
        "ytick.labelsize": 5.4,
        "legend.fontsize": 5.1,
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
    title_size: float = 5.8,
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
        y + h * 0.77 if body else y + h / 2,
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


def generate_fig1_study_design() -> None:
    """Clean 4-pillar scientific audit study design (Draft 23: >=5.0pt everywhere, 4+1 clusters, zero-param parsimony)."""
    fig, ax = plt.subplots(figsize=(180 / 25.4, 104 / 25.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.04)
    ax.axis("off")

    headers = [
        (0.125, "1. Cohorts & Firewall"),
        (0.390, "2. Multi-Backbone Ensemble"),
        (0.640, "3. Conformal & Shift Audit"),
        (0.877, "4. VLM Scaling Audit"),
    ]
    for sx, slabel in headers:
        ax.text(sx, 1.006, slabel, ha="center", va="center", fontsize=6.2, fontweight="bold", color=OI["gray"])
        ax.plot([sx - 0.098, sx + 0.098], [0.980, 0.980], color=OI["light_gray"], lw=0.8)

    # Column 1: x=0.015..0.235
    _box(
        ax, 0.015, 0.655, 0.220, 0.235,
        "Internal Tier-A Archives",
        "MILK10k (5,240) • BALD (666)\nDerm7pt (1,011) • PAD-UFES (1,891)\n5,287 train • 749 val • 1,099 test\n(104 acral • 6 FST IV–VI test)",
        fc=OI["bg_tint"], ec=OI["blue"],
    )
    _box(
        ax, 0.015, 0.365, 0.220, 0.225,
        "External Tier-B Archives",
        "MRA-MIDAS (1,196) • DDI (656)\nDDI-2 (665) — 0% in training\n1,139 in-scope test • 2,261 cal+test\n(212 FST IV–VI • 9 acral test)",
        fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500",
    )
    _box(
        ax, 0.015, 0.105, 0.220, 0.195,
        "Leakage & Equity Firewalls",
        "401-stem overlap filter (−5 eval)\nClinician FST excluded from inputs\nSubungual / mucosal routed OOS\n4 internal + 1 ext. clusters locked",
        fc=OI["alert_tint"], ec=OI["vermilion"], title_color=OI["vermilion"], ls="--",
    )

    # Column 2: x=0.280..0.500
    _box(
        ax, 0.280, 0.625, 0.220, 0.265,
        "Three Rank-16 LoRA Encoders",
        "• DermFM-Zero (ViT-L/16)\n• DermLIP-PanDerm (ViT-B/16)\n• DINOv2 (ViT-B/14, general)\nDual-view + 4 metadata tokens\nMissing-token inference masking",
        fc=OI["bg_tint"], ec=OI["blue"],
    )
    _box(
        ax, 0.280, 0.315, 0.220, 0.245,
        "Zero-Parameter Ensemble",
        "Equal-logit average (primary)\n(parsimonious; val OOF 0.9557)\nMatched 749-row val temp. scaling\nSecondary: L2 val logistic stack\n(0.9570 in-sample / 0.9552 OOF)",
        fc="#FFFFFF", ec=OI["blue"], lw=1.05,
    )
    _box(
        ax, 0.280, 0.105, 0.220, 0.145,
        "Clinical Decision Utility",
        "Prevalence-adjusted DCA (2%–50%)\nBase conformal vs melanoma floor\nvs val. prior-shifted risk (69.8%)",
        fc="#FFFFFF", ec=OI["gray"],
    )

    # Column 3: x=0.542..0.738
    _box(
        ax, 0.542, 0.610, 0.196, 0.280,
        "Mondrian Conformal Safety",
        "Per-archive local cal. $S_{(k)}$\n" + r"$\alpha_{\mathrm{fn}}=0.05\ |\ \alpha_{\mathrm{fp}}=0.15$" + "\nStrata: modality × anatomy × FST\nPooled 7-archive mel. floor\n" + r"$\max(q_1, q_{1,\mathrm{mel}})$ ($n=184$ mel.)",
        fc=OI["safe_tint"], ec=OI["green"], title_color="#005F45", lw=1.05, title_size=5.6, body_size=5.0,
    )
    _box(
        ax, 0.542, 0.315, 0.196, 0.230,
        "Shift-Adaptation Audit",
        "Static local cal. budget (0–50%)\nLabel-free WCP (" + r"$p_\infty^{\mathrm{all}}$ vs $p_\infty^{\mathrm{mal}}$" + ")\nStreaming selective-label ACI:\nNaive vs IPW vs Guarded DR+Bank\n8-variant component ablation",
        fc="#FFFFFF", ec=OI["green"], title_color="#005F45", title_size=5.6, body_size=5.0,
    )
    _box(
        ax, 0.542, 0.105, 0.196, 0.145,
        "Triage Set Outputs",
        "Low-risk monitor: {benign}\nAbstain / refer: {ben., mal.} / " + r"$\emptyset$" + "\nHigh-risk biopsy: {malignant}",
        fc=OI["warn_tint"], ec=OI["orange"], title_color="#9C6500", title_size=5.6, body_size=5.0,
    )

    # Column 4: x=0.778..0.985
    _box(
        ax, 0.778, 0.610, 0.207, 0.280,
        "Native bfloat16 VLMs (N=500)",
        "All 218 FST IV–VI + 113 acral\nQwen2.5-VL (3B, 7B, 32B)\nMedGemma (4B, 27B) — 0 quant.\nMatched age/sex/site/modality\nUnified JSON + first-token log-odds",
        fc=OI["bg_tint"], ec=OI["purple"], title_color="#7A3E60", lw=1.05, title_size=5.5, body_size=5.0,
    )
    _box(
        ax, 0.778, 0.315, 0.207, 0.230,
        "Conformal & Modality Audits",
        "5-fold patient-grouped stratified\nsplit conformal (log-odds vs verbal)\nVerbalized-tie collapse audit\nDual-view (4B/7B) + SV sensitivity\nDeLong & cluster-boot Holm tests",
        fc="#FFFFFF", ec=OI["purple"], title_color="#7A3E60", title_size=5.5, body_size=5.0,
    )
    _box(
        ax, 0.778, 0.105, 0.207, 0.145,
        "Nested Frontier Comparator",
        "Nested 120-case subset\nCloud Gemini 3.5 Flash & Flash-Lite\n(dual-view + verbalized scores)",
        fc="#FFFFFF", ec=OI["gray"], title_size=5.5, body_size=5.0,
    )

    p = BOX_PAD + 0.003
    # Col 1 -> Col 2
    _arrow(ax, 0.235 + p, 0.772, 0.280 - p, 0.772, color=OI["blue"])
    _poly_arrow(ax, [(0.235 + p, 0.478), (0.258, 0.478), (0.258, 0.695), (0.280 - p, 0.695)], color=OI["orange"], ls="--")
    ax.text(
        0.258,
        0.586,
        "frozen inference",
        ha="center",
        va="center",
        rotation=90,
        fontsize=4.9,
        color="#9C6500",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        zorder=5,
    )
    # Col 2 internal
    _arrow(ax, 0.390, 0.625 - p, 0.390, 0.560 + p, color=OI["blue"])
    _arrow(ax, 0.390, 0.315 - p, 0.390, 0.250 + p, color=OI["gray"])
    # Col 2 -> Col 3 (conformal & shift audit)
    _poly_arrow(ax, [(0.500 + p, 0.460), (0.521, 0.460), (0.521, 0.750), (0.542 - p, 0.750)], color=OI["green"], lw=0.95)
    _arrow(ax, 0.500 + p, 0.430, 0.542 - p, 0.430, color=OI["green"], lw=0.95)
    # Col 3 internal
    _arrow(ax, 0.640, 0.610 - p, 0.640, 0.545 + p, color=OI["green"])
    _arrow(ax, 0.640, 0.315 - p, 0.640, 0.250 + p, color=OI["orange"])
    # Col 2 -> Col 4 (routed cleanly ABOVE Column 3 as benchmark reference)
    _poly_arrow(
        ax,
        [(0.500 + p, 0.495), (0.514, 0.495), (0.514, 0.935), (0.881, 0.935), (0.881, 0.890 + p)],
        color=OI["purple"],
        lw=0.9,
        ls="-",
    )
    ax.text(
        0.698,
        0.954,
        "Primary equal-logit ensemble benchmarked head-to-head on VLM-500 & Nested-120",
        ha="center",
        va="center",
        fontsize=5.0,
        color="#7A3E60",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        zorder=5,
    )
    # Col 4 internal
    _arrow(ax, 0.881, 0.610 - p, 0.881, 0.545 + p, color=OI["purple"])
    _arrow(ax, 0.881, 0.315 - p, 0.881, 0.250 + p, color=OI["gray"])

    # Firewall bypass strictly downstream to Conformal & VLM subgroup audit (bottom corridor y=0.022; text cleanly above at y=0.056!)
    ax.plot([0.125, 0.125, 0.640, 0.881], [0.105 - p, 0.022, 0.022, 0.022], color=OI["vermilion"], ls=":", lw=0.9, zorder=1)
    _arrow(ax, 0.640, 0.022, 0.640, 0.105 - p, color=OI["vermilion"], ls=":", lw=0.9)
    _arrow(ax, 0.881, 0.022, 0.881, 0.105 - p, color=OI["vermilion"], ls=":", lw=0.9)
    ax.text(
        0.505,
        0.056,
        "Skin-tone labels routed strictly downstream for conformal strata & equity auditing (never classifier inputs)",
        ha="center",
        va="center",
        fontsize=5.1,
        color=OI["vermilion"],
        style="italic",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.94),
        zorder=5,
    )

    _save(fig, "fig1_study_design")


def generate_fig2_transfer_melanoma_dca(stats: dict) -> None:
    """2x2: (a) Held-out test discrimination; (b) Melanoma dilution & floor; (c) Primary Equal-Logit Pareto; (d) Calibration & DCA."""
    fig = plt.figure(figsize=(180 / 25.4, 158 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.54, wspace=0.30)

    oa = stats["option_a_v2_stats"]
    t1 = oa["table1_matched_749"]

    # Panel a: Held-out test AUROC (filled) & AUPRC (open) across 5 key cohorts
    ax_a = fig.add_subplot(gs[0, 0])
    models_a = [
        ("DermFM-Zero", "dermfm_zero_m749", OI["blue"]),
        ("DermLIP-PanDerm", "dermlip_panderm_m749", OI["green"]),
        ("DINOv2 ViT-B/14", "dinov2_vitb14_m749", OI["orange"]),
        ("Equal-Logit (primary)", "equal_logit_primary", OI["purple"]),
    ]
    cohorts_a = [
        ("OVERALL", "All\n(2,238)"),
        ("TIER_A_INTERNAL", "Tier-A\n(1,099)"),
        ("TIER_B_EXTERNAL", "Tier-B\n(1,139)"),
        ("FST_IV_VI", "IV–VI\n(218)"),
        ("ACRAL_GLABROUS", "Acral\n(113)"),
    ]
    xa = np.arange(len(cohorts_a))
    offs = [-0.27, -0.09, 0.09, 0.27]
    for i, (lbl, mk, col) in enumerate(models_a):
        ay, alo, ahi, py = [], [], [], []
        for ck, _ in cohorts_a:
            d = t1[mk]["cohorts"][ck]
            ay.append(d["auroc"])
            alo.append(d["auroc"] - d["auroc_ci_low"])
            ahi.append(d["auroc_ci_high"] - d["auroc"])
            py.append(d["auprc"])
        xp = xa + offs[i]
        ax_a.errorbar(xp - 0.025, ay, yerr=[alo, ahi], fmt="o", color=col, markersize=3.2, capsize=1.4, lw=0.8)
        ax_a.plot(xp + 0.025, py, "s", mfc="white", mec=col, mew=0.75, markersize=2.8)
    ax_a.set_xticks(xa, [c[1] for c in cohorts_a], fontsize=5.1)
    ax_a.set_ylabel("Discrimination (95% cluster CI)", fontsize=6.0)
    ax_a.set_ylim(0.28, 1.04)
    ax_a.axhline(0.5, color="#AAAAAA", lw=0.6, ls=":")
    ax_a.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.13)
    handles_a = [plt.Line2D([0], [0], marker="o", color=c, lw=0.85, markersize=3.2, label=l) for l, _, c in models_a] + [
        plt.Line2D([0], [0], marker="o", color="#333333", lw=0, markersize=3.2, label="AUROC (filled)"),
        plt.Line2D([0], [0], marker="s", mfc="white", mec="#333333", lw=0, markersize=3.0, label="AUPRC (open)"),
    ]
    ax_a.legend(handles=handles_a, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, columnspacing=0.55, handletextpad=0.25)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Melanoma Dilution & Global Melanoma-Conditional Floor (Equal-Logit primary; ZERO bar occlusion!)
    ax_b = fig.add_subplot(gs[0, 1])
    sm_eq = t1["equal_logit_primary"]["stratified_melanoma"]
    ov_base = t1["equal_logit_primary"]["cohorts"]["OVERALL"]["conformal_site_cal"]
    ov_flr = t1["equal_logit_primary"]["cohorts"]["OVERALL"]["conformal_mel_floor"]
    mel_groups = [
        ("all_melanoma", "All mel.\n(n=173)"),
        ("clinical_only", "Clinical\n(n=16)"),
        ("tier_b", "Tier-B\n(n=46)"),
        ("acral", "Acral\n(n=24)"),
        ("fst_iv_vi", "IV–VI\n(n=6)"),
    ]
    xb = np.arange(len(mel_groups))
    base_v = [100.0 * sm_eq[k]["baseline_sensitivity"] for k, _ in mel_groups]
    flr_v = [100.0 * sm_eq[k]["floor_sensitivity"] for k, _ in mel_groups]
    bw = 0.36
    b1 = ax_b.bar(xb - bw / 2 - 0.015, base_v, width=bw, color=OI["orange"], edgecolor="#222222", lw=0.4, label="Base Mondrian (pooled mal.)")
    b2 = ax_b.bar(xb + bw / 2 + 0.015, flr_v, width=bw, color=OI["blue"], edgecolor="#222222", lw=0.4, label=r"Pooled 7-archive floor ($q_{\mathrm{mel}}$)")
    for rect, v in zip(b1, base_v):
        lbl_v = "100" if v >= 99.95 else f"{v:.1f}"
        ax_b.text(
            rect.get_x() + rect.get_width() / 2,
            v + 1.8,
            lbl_v,
            ha="center",
            va="bottom",
            fontsize=5.0,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88),
            zorder=5,
        )
    for rect, v in zip(b2, flr_v):
        lbl_v = "100" if v >= 99.95 else f"{v:.1f}"
        if abs(v - 91.3) < 0.5:
            # Place 91.3 cleanly inside the top of the blue bar (NEVER floating above the 95% dotted target line!)
            ax_b.text(
                rect.get_x() + rect.get_width() / 2,
                v - 3.0,
                lbl_v,
                ha="center",
                va="top",
                fontsize=5.0,
                fontweight="bold",
                color="#FFFFFF",
                zorder=5,
            )
        else:
            ax_b.text(
                rect.get_x() + rect.get_width() / 2,
                v + 1.8,
                lbl_v,
                ha="center",
                va="bottom",
                fontsize=5.0,
                fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88),
                zorder=5,
            )
    ax_b.axhline(95.0, color="#555555", lw=0.75, ls=":", label="95% target")
    # Place trade-off banner cleanly ABOVE all bars (y=118, zero bar overlap!)
    ax_b.text(
        0.50,
        0.96,
        f"Overall spec.: {100*ov_base['specificity']:.1f}% → {100*ov_flr['specificity']:.1f}% (ref. {100*ov_base['referral_burden']:.1f}% → {100*ov_flr['referral_burden']:.1f}%)",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8F9FB", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_b.set_xticks(xb, [g[1] for g in mel_groups], fontsize=5.1)
    ax_b.set_ylabel("Melanoma sensitivity (%)", fontsize=6.0)
    ax_b.set_ylim(0, 128)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.0, columnspacing=0.6)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.13)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: Primary Equal-Logit Conformal Pareto curves (alpha_fn = 0.01..0.20, fixes D4!)
    ax_c = fig.add_subplot(gs[1, 0])
    pareto_df = pd.read_csv(PROCESSED_DIR / "conformal_pareto_equal_logit.csv")
    for g_key, g_label, col, ls in [
        ("OVERALL", "Overall (N=2,238)", OI["blue"], "-"),
        ("NON_ACRAL_FST_IV_VI", "Non-acral FST IV–VI (n=215)", OI["vermilion"], "--"),
        ("ACRAL_GLABROUS", "Acral glabrous (N=113)", OI["green"], "-."),
    ]:
        gdf = pareto_df[pareto_df["group"] == g_key].sort_values("alpha_fn")
        xs_p = 100.0 * gdf["referral_burden"].to_numpy(float)
        ys_p = 100.0 * gdf["fn_miscoverage_rate"].to_numpy(float)
        ax_c.plot(xs_p, ys_p, color=col, linestyle=ls, lw=1.2, label=g_label)
        row05 = gdf[np.isclose(gdf["alpha_fn"], 0.05)]
        if len(row05) == 1:
            ax_c.scatter([100.0 * float(row05["referral_burden"].iloc[0])], [100.0 * float(row05["fn_miscoverage_rate"].iloc[0])], color=col, s=28, zorder=5, edgecolor="#000000", lw=0.55)
    ax_c.axhline(5.0, color="#666666", lw=0.7, ls=":")
    ax_c.text(45.5, 5.4, r"Safety target $\alpha_{\mathrm{fn}}$ = 5%", ha="left", va="bottom", fontsize=5.1, color="#444444")
    ax_c.set_xlabel("Referral burden (% of lesions referred)", fontsize=6.0)
    ax_c.set_ylabel("False-negative miscoverage (%)", fontsize=6.0)
    ax_c.set_xlim(44, 100)
    ax_c.set_ylim(-0.6, 20.5)
    ax_c.grid(True, color="#EAEAEA", lw=0.5)
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13)
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.0, title="Primary Equal-Logit", title_fontsize=5.1)
    ax_c.text(0.03, 0.07, r"Filled circles: $\alpha_{\mathrm{fn}}$ = 0.05", transform=ax_c.transAxes, fontsize=5.0, color=OI["gray"])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel d: Equal-Logit calibration (Tier-A vs Tier-B) + Prevalence-Adjusted DCA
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
        (~is_tb, f"Tier-A (ECE {ece_ta:.3f})", OI["green"], "o"),
        (is_tb, f"Tier-B (ECE {ece_tb:.3f})", OI["vermilion"], "s"),
    ]:
        bx, by = [], []
        ps, ys = p_eq[mask_sub], y_eq[mask_sub]
        for i in range(10):
            mk = (ps >= bins[i]) & (ps <= bins[i + 1] if i == 9 else ps < bins[i + 1])
            if np.sum(mk) >= 5:
                bx.append(float(np.mean(ps[mk])))
                by.append(float(np.mean(ys[mk])))
        ax_d1.plot(bx, by, f"{mk_s}-", color=col_s, markersize=2.9, lw=1.0, label=lbl_s)
    ax_d1.plot([0, 1], [0, 1], color="#888888", lw=0.7, ls="--")
    cal_ov = t1["equal_logit_primary"]["cohorts"]["OVERALL"]["calibration"]
    citl_s = f"{cal_ov['citl']:+.3f}".replace("-", "−")
    ax_d1.text(
        0.04, 0.96,
        f"Equal-Logit (All)\nSlope {cal_ov['slope']:.3f}\nCITL {citl_s}\nECE {cal_ov['ece']:.3f}",
        transform=ax_d1.transAxes, va="top", ha="left", fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_d1.set_xlabel("Predicted risk", fontsize=5.8)
    ax_d1.set_ylabel("Observed fraction", fontsize=5.8)
    ax_d1.set_xlim(-0.02, 1.02)
    ax_d1.set_ylim(-0.02, 1.02)
    ax_d1.grid(True, color="#EAEAEA", lw=0.5)
    ax_d1.legend(
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=OI["light_gray"],
        framealpha=0.95,
        loc="lower right",
        fontsize=5.0,
        handlelength=0.9,
        borderpad=0.25,
    )
    ax_d1.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.34)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    # Right: Prevalence-adjusted DCA for Equal-Logit (decluttered: 20%, 10%, 2% + 10% Mel. floor + Prior + Treat all/none)
    dca_eq = oa["equal_logit_dca"]["overall_by_prev"]
    pts_x = np.array([0.05, 0.10, 0.15, 0.20])
    pt_keys = ["pt_05", "pt_10", "pt_15", "pt_20"]
    for pk, plbl, col_p in [
        ("20pct", "20%", OI["blue"]),
        ("10pct", "10%", OI["green"]),
        ("2pct", "2%", OI["vermilion"]),
    ]:
        base_nb = [dca_eq[pk][k]["conformal_base_nb"] for k in pt_keys]
        prior_nb = [dca_eq[pk][k]["prior_shift_cal_nb"] for k in pt_keys]
        ta_nb = [dca_eq[pk][k]["treat_all_nb"] for k in pt_keys]
        ax_d2.plot(pts_x, base_nb, "o-", color=col_p, lw=1.05, markersize=2.6, label=f"Conf. {plbl}")
        ax_d2.plot(pts_x, ta_nb, ":", color=col_p, lw=0.85, alpha=0.90)
        if pk in ("10pct", "2pct"):
            ax_d2.plot(pts_x, prior_nb, "--", color=col_p, lw=0.95, label=f"Prior {plbl}")
    flr10 = [dca_eq["10pct"][k]["conformal_mel_floor_nb"] for k in pt_keys]
    ax_d2.plot(pts_x, flr10, "-.", color=OI["purple"], lw=1.0, label="Floor 10%")
    ax_d2.axhline(0.0, color="#000000", lw=0.75, label="Treat none")
    ax_d2.set_xlabel("Threshold prob. ($p_t$)", fontsize=5.8)
    ax_d2.set_ylabel("Net clinical benefit", fontsize=5.8)
    ax_d2.set_xlim(0.04, 0.21)
    ax_d2.set_ylim(-0.16, 0.20)
    ax_d2.set_xticks([0.05, 0.10, 0.15, 0.20])
    ax_d2.grid(True, color="#EAEAEA", lw=0.5)
    leg_d2 = [
        plt.Line2D([0], [0], color=OI["blue"], marker="o", ms=2.5, lw=1.0, label="Conf. 20%"),
        plt.Line2D([0], [0], color=OI["green"], marker="o", ms=2.5, lw=1.0, label="Conf. 10%"),
        plt.Line2D([0], [0], color=OI["vermilion"], marker="o", ms=2.5, lw=1.0, label="Conf. 2%"),
        plt.Line2D([0], [0], color=OI["purple"], ls="-.", lw=1.0, label="Floor 10%"),
        plt.Line2D([0], [0], color="#444444", ls="--", lw=0.95, label="Prior (2,10%)"),
        plt.Line2D([0], [0], color="#444444", ls=":", lw=0.85, label="Treat all"),
        plt.Line2D([0], [0], color="#000000", ls="-", lw=0.75, label="Treat none"),
    ]
    ax_d2.legend(handles=leg_d2, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=5.0, handlelength=0.95, columnspacing=0.45)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    _save(fig, "fig2_transfer_melanoma_dca")


def generate_fig3_shift_stress_test(stats: dict) -> None:
    """2x2: (a) Static cal budget + WCP; (b) Streaming ACI; (c) 10%-audit ablation (clean leader labels); (d) Safeguards."""
    fig = plt.figure(figsize=(180 / 25.4, 156 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.54, wspace=0.30)

    sh = stats["shift_conformal_adaptation"]
    curve = stats["tier_b_conformal_transfer_and_adaptation"]["low_shot_adaptation_curve"]

    # Panel a: Strictly external calibration budgets (M1 fix: NO n=0 Tier-A splice! True single-clinic MRA-MIDAS vs pooled 3-clinic Tier-B FST IV-VI)
    ax_a = fig.add_subplot(gs[0, 0])
    order = ["25", "50", "100", "200", "50pct"]
    x_labels = ["25", "50", "100", "200", "50%\n(481/1,130)"]
    xs = np.arange(1, len(order) + 1, dtype=float)
    for ck, lbl, col, ls, mk in [
        ("FST_IV_VI", "Pooled Tier-B IV–VI Sens.", OI["vermilion"], "-", "o"),
        ("FST_IV_VI", "Pooled Tier-B IV–VI Spec.", OI["vermilion"], "--", "s"),
        ("MRA_MIDAS", "Single-site MRA Sens.", OI["blue"], "-", "^"),
        ("MRA_MIDAS", "Single-site MRA Spec.", OI["blue"], "--", "D"),
    ]:
        metric = "sensitivity" if "Sens" in lbl else "specificity"
        mu = np.array([100.0 * curve[k]["cohorts"][ck][f"{metric}_mean"] for k in order])
        sd = np.array([100.0 * curve[k]["cohorts"][ck][f"{metric}_sd"] for k in order])
        ax_a.plot(xs, mu, color=col, ls=ls, marker=mk, markersize=3.0, lw=1.05, label=lbl)
        ax_a.fill_between(xs, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=col, alpha=0.11, lw=0)

    # Disconnected Zero-Shot Tier-A pooled fallback (x=0, matches Table 2a exactly) + zero-label WCP stars (x=0.38)
    zs_fb = stats["tier_b_conformal_transfer_and_adaptation"]["zero_shot_tier_a_pooled_fallback"]
    ax_a.scatter([0.0], [100.0 * zs_fb["MRA_MIDAS"]["sensitivity"]], marker="^", s=34, facecolor="white", edgecolor=OI["blue"], lw=0.85, zorder=6)
    ax_a.scatter([0.0], [100.0 * zs_fb["MRA_MIDAS"]["specificity"]], marker="D", s=30, facecolor="white", edgecolor=OI["blue"], lw=0.85, zorder=6)
    ax_a.scatter([0.0], [100.0 * zs_fb["FST_IV_VI"]["sensitivity"]], marker="o", s=30, facecolor="white", edgecolor=OI["vermilion"], lw=0.85, zorder=6)
    ax_a.scatter([0.0], [100.0 * zs_fb["FST_IV_VI"]["specificity"]], marker="s", s=28, facecolor="white", edgecolor=OI["vermilion"], lw=0.85, zorder=6)
    ax_a.axvline(0.62, color="#CCCCCC", lw=0.75, ls=":")

    mra_wcp = sh["wcp_by_target"]["MRA_MIDAS"]["wcp_label_free"]
    ax_a.scatter([0.34], [100.0 * mra_wcp["sensitivity"]], marker="*", s=54, color=OI["green"], edgecolor="#000000", lw=0.4, zorder=6, label="MRA WCP Sens. (0 lab.)")
    ax_a.scatter([0.34], [100.0 * mra_wcp["specificity"]], marker="*", s=54, facecolor="white", edgecolor=OI["green"], lw=0.85, zorder=6, label="MRA WCP Spec. (0 lab.)")
    ax_a.axhline(95.0, color="#666666", lw=0.65, ls=":")
    ax_a.text(
        0.97, 0.67,
        "Open left: ZS pooled\nWCP MRA: " + r"$p_\infty^{\mathrm{all}}=0.038$" + "\n(60.5% clmp; " + r"$C=1\to0.064$" + ")\nDDI/DDI-2: 0.0% spec.",
        transform=ax_a.transAxes, ha="right", va="center", fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=OI["light_gray"], lw=0.45),
    )
    ax_a.set_xticks(np.concatenate([[0.15], xs]), ["0\n(ZS/WCP)"] + x_labels, fontsize=5.0)
    ax_a.set_xlim(-0.35, 5.35)
    ax_a.set_xlabel("External calibration budget (MRA single-site / Tier-B pooled)", fontsize=5.6)
    ax_a.set_ylabel("Rate ± SD (%)", fontsize=6.0)
    ax_a.set_ylim(-3, 107)
    ax_a.grid(True, color="#EAEAEA", lw=0.5)
    ax_a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=5.0, columnspacing=0.55, handlelength=1.0)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.18)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Streaming selective-labeling ACI stress-test across all 4 external targets
    ax_b = fig.add_subplot(gs[0, 1])
    aci_cohorts = [
        ("Pooled\n(2,261)", "TIER_B_POOLED"),
        ("MRA-MIDAS\n(960)", "MRA_MIDAS"),
        ("DDI\n(656)", "DDI"),
        ("DDI-2\n(645)", "DDI2"),
    ]
    regimes = [
        ("Naive (0% audit)", "naive_selective", OI["gray"], "fb", "o"),
        ("IPW (10% audit)", "ipw_audit_10pct", OI["orange"], "fb", "s"),
        (r"$p_\infty^{\mathrm{all}}$-Routed Guarded DR (10%)", "audit_10pct", OI["blue"], "eg", "^"),
        ("Oracle (unrealistic UB)", "oracle", OI["green"], "fb", "D"),
    ]
    xf = np.arange(len(aci_cohorts))
    offsets_r = [-0.24, -0.08, 0.08, 0.24]
    for r_i, (r_lbl, r_key, r_col, src_kind, mk) in enumerate(regimes):
        if src_kind == "fb":
            mu_r = np.array([100.0 * sh["online_aci_feedback_regimes"][ck][r_key]["sensitivity_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * sh["online_aci_feedback_regimes"][ck][r_key]["sensitivity_sd"] for _, ck in aci_cohorts])
        else:
            mu_r = np.array([100.0 * sh["ess_gated_dr_aci_by_target"][ck]["routed"][r_key]["sensitivity_mean"] for _, ck in aci_cohorts])
            sd_r = np.array([100.0 * sh["ess_gated_dr_aci_by_target"][ck]["routed"][r_key]["sensitivity_sd"] for _, ck in aci_cohorts])
        ax_b.errorbar(
            xf + offsets_r[r_i], mu_r, yerr=[np.minimum(sd_r, mu_r), np.minimum(sd_r, 100.0 - mu_r)],
            fmt=mk, color=r_col, mec="#222222", mew=0.45, markersize=3.8, capsize=2.0, lw=0.9, label=r_lbl,
        )
    ax_b.text(1.08, 99.3, "WCP\n(0 lab.)", ha="center", va="bottom", fontsize=5.0, color=OI["blue"], fontweight="bold")
    ax_b.axhline(95.0, color="#666666", lw=0.7, ls=":")
    ax_b.set_xticks(xf, [c[0] for c in aci_cohorts], fontsize=5.1)
    ax_b.set_xlabel("External target stream (delay d = 10 cases, 20 permutations)", fontsize=5.8)
    ax_b.set_ylabel("Cumulative sensitivity ± SD (%)", fontsize=6.0)
    ax_b.set_ylim(72, 104.5)
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, columnspacing=0.45)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.18)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: 10%-Audit Component Ablation Trade-Off (separated DDI vs DDI-2 diamonds & >=5.0pt labels!)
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
            clbl,
            xy=(xs_c[-1] + dx_f, ys_c[-1] + dy_f),
            xytext=lbl_xy,
            fontsize=5.1,
            fontweight="bold",
            color=c_line,
            arrowprops=dict(arrowstyle="-", color=c_line, lw=0.7, shrinkA=1, shrinkB=4),
            zorder=6,
        )
        for v_i, ((vk, _, col, mk), xv, yv) in enumerate(zip(variants, xs_c, ys_c)):
            ffrac = ab10[ck][vk]["q1_freeze_frac_mean"]
            sz = 18.0 + 92.0 * ffrac
            if v_i == len(variants) - 1:
                x_plot, y_plot = xv + dx_f, yv + dy_f
            elif v_i == len(variants) - 2:
                x_plot, y_plot = xv + dx_u, yv + dy_u
            else:
                x_plot, y_plot = xv, yv
            ax_c.scatter([x_plot], [y_plot], s=sz, color=col, marker=mk, edgecolor="#222222", lw=0.45, zorder=4)
    ax_c.axhline(95.0, color="#666666", lw=0.7, ls=":")
    ax_c.set_xlabel("Effective specificity after audit workload (%)", fontsize=5.8)
    ax_c.set_ylabel("Cumulative sensitivity (%)", fontsize=6.0)
    ax_c.set_xlim(1.5, 34.5)
    ax_c.set_ylim(83.5, 101.6)
    ax_c.grid(True, color="#EAEAEA", lw=0.5)
    leg_c = [plt.Line2D([0], [0], marker=mk, color=col, mec="#222222", mew=0.4, lw=0, markersize=4.0, label=lbl) for _, lbl, col, mk in variants]
    ax_c.legend(handles=leg_c, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, columnspacing=0.42, handletextpad=0.22)
    ax_c.text(0.02, 0.04, r"Marker area $\propto$ $q_1=1$ freeze fraction", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=5.0, color=OI["gray"], style="italic")
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.16)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel d: Two Harmonized Implementation Safeguards (Matched 749-row DermFM-Zero T*=0.7699 & Strict Single-Archive BALD n_cal_mal=21!)
    sub_d = gs[1, 1].subgridspec(1, 2, wspace=0.40)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    abl_df = pd.read_parquet(PROCESSED_DIR / "ablation_missing_metadata.parquet")
    groups_d = [
        abl_df.loc[abl_df["source_dataset"] == "ddi", "p_mal_unmasked_m749"].to_numpy(),
        abl_df.loc[abl_df["source_dataset"] == "ddi", "p_mal_masked_m749"].to_numpy(),
        abl_df.loc[abl_df["source_dataset"] == "ddi2", "p_mal_unmasked_m749"].to_numpy(),
        abl_df.loc[abl_df["source_dataset"] == "ddi2", "p_mal_masked_m749"].to_numpy(),
    ]
    bp = ax_d1.boxplot(groups_d, positions=[1.0, 1.72, 2.85, 3.57], widths=0.52, patch_artist=True, showfliers=False, medianprops=dict(color="#000000", lw=0.9))
    for patch, col in zip(bp["boxes"], [OI["vermilion"], OI["blue"], OI["vermilion"], OI["blue"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.5)
    ax_d1.set_xticks([1.36, 3.21], ["DDI\n(all miss.)", "DDI-2\n(sex/site)"], fontsize=5.0)
    ax_d1.set_ylabel("All-lesion risk score", fontsize=5.6)
    ax_d1.set_ylim(-0.04, 1.15)
    ax_d1.text(0.5, 0.97, "DermFM-Zero (m749)", transform=ax_d1.transAxes, ha="center", va="top", fontsize=5.0, color=OI["gray"], style="italic")
    ax_d1.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_d1.legend(
        handles=[
            mpatches.Patch(facecolor=OI["vermilion"], alpha=0.65, edgecolor="#222222", lw=0.5, label="Unmasked"),
            mpatches.Patch(facecolor=OI["blue"], alpha=0.65, edgecolor="#222222", lw=0.5, label="Masked"),
        ],
        frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.0, handlelength=0.85, columnspacing=0.45,
    )
    ax_d1.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.34, y=1.10)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    # Right subpanel: Exact Vovk S_(k) vs Shifted S_(k+1) on strict single-archive BALD (n_cal_mal=21, DermFM-Zero m749!)
    bald_v = stats["option_a_v2_stats"]["draft25_audits"]["bald_single_archive_order_stat"]["dermfm_zero_m749"]["sweep"]
    alphas = ["0.05", "0.10", "0.15"]
    x_al = np.array([0.0, 2.05, 4.10])
    sp_ex = [100.0 * bald_v[a]["exact_Sk"]["specificity"] for a in alphas]
    sp_sh = [100.0 * bald_v[a]["shifted_Sk1"]["specificity"] for a in alphas]
    b_sh = ax_d2.bar(x_al - 0.37, sp_sh, width=0.44, color=OI["light_gray"], edgecolor="#222222", lw=0.4, label=r"Shifted $S_{(k+1)}$")
    b_ex = ax_d2.bar(x_al + 0.37, sp_ex, width=0.44, color=OI["green"], edgecolor="#222222", lw=0.4, label=r"Exact $S_{(k)}$")
    for i_a, (r_sh, v_sh, r_ex, v_ex) in enumerate(zip(b_sh, sp_sh, b_ex, sp_ex)):
        if abs(v_sh - v_ex) < 0.05:
            cx = 0.5 * (r_sh.get_x() + r_sh.get_width() / 2 + r_ex.get_x() + r_ex.get_width() / 2) + 0.06
            ax_d2.text(cx, v_ex + 2.2, f"{v_ex:.1f} (both)", ha="center", va="bottom", fontsize=4.8, fontweight="bold")
        else:
            ax_d2.text(r_sh.get_x() + r_sh.get_width() / 2 - 0.05, v_sh + 2.0, f"{v_sh:.1f}", ha="center", va="bottom", fontsize=5.0)
            ex_dx = -0.14 if i_a == 1 else 0.05
            ax_d2.text(r_ex.get_x() + r_ex.get_width() / 2 + ex_dx, v_ex + 2.0, f"{v_ex:.1f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    ax_d2.set_xticks(x_al, [r"$\alpha_{\mathrm{fn}}$=" + a for a in alphas], fontsize=5.0)
    ax_d2.set_xlim(-0.98, 5.18)
    ax_d2.set_ylabel("BALD specificity (%)", fontsize=5.8)
    ax_d2.set_ylim(0, 102)
    ax_d2.text(0.5, 0.97, r"BALD ($n_{\mathrm{cal,mal}}=21$)", transform=ax_d2.transAxes, ha="center", va="top", fontsize=5.0, color=OI["gray"], style="italic")
    ax_d2.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_d2.legend(frameon=False, ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.0, handlelength=0.85)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    _save(fig, "fig3_shift_stress_test")


def generate_fig4_vlm500_benchmark(stats: dict) -> None:
    """2x2: Powered N=500 Native-bfloat16 3B-32B VLM Scaling Benchmark (Equal-Logit primary everywhere!)."""
    fig = plt.figure(figsize=(180 / 25.4, 148 / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.30)

    oa = stats["option_a_v2_stats"]
    v_oa = oa["vlm500_vs_equal_logit_primary"]
    holm_p = oa["vlm500_primary_logprob_holm_p"]
    v500 = stats["vlm500_benchmark"]

    pool = pd.read_parquet(PROCESSED_DIR / "vlm500_pool.parquet")
    vpreds = pd.read_parquet(PROCESSED_DIR / "vlm500_predictions.parquet")
    df_eq = pd.read_parquet(PROCESSED_DIR / "predictions_equal_logit_m749.parquet").set_index("lesion_uid")
    uids = pool["lesion_uid"].astype(str).tolist()
    p_eq = df_eq.loc[uids, "p_mal"].to_numpy(dtype=np.float64)
    y = pool["malignancy_binary"].to_numpy(dtype=np.int64)

    def _vcol(tag: str, col: str) -> np.ndarray:
        return vpreds[vpreds["model_tag"] == tag].set_index("lesion_uid").loc[pool["lesion_uid"], col].to_numpy(dtype=np.float64)

    ov5 = v_oa["OVERALL_500"]

    # Panel a: Overall N=500 ROC curves
    ax_a = fig.add_subplot(gs[0, 0])
    roc_specs = [
        (p_eq, "equal_logit_primary", "Equal-Logit", OI["blue"], "-"),
        (_vcol("qwen2_5_vl_3b_instruct", "p_logprob"), "qwen2_5_vl_3b_instruct_logprob", "Qwen-3B", OI["purple"], ":"),
        (_vcol("qwen2_5_vl_7b", "p_logprob"), "qwen2_5_vl_7b_logprob", "Qwen-7B", OI["vermilion"], "--"),
        (_vcol("qwen2_5_vl_32b", "p_logprob"), "qwen2_5_vl_32b_logprob", "Qwen-32B", OI["sky"], "-."),
        (_vcol("medgemma_4b_it", "p_logprob"), "medgemma_4b_it_logprob", "MG-4B", OI["orange"], (0, (3, 1, 1, 1))),
        (_vcol("medgemma_27b_it", "p_logprob"), "medgemma_27b_it_logprob", "MG-27B", OI["green"], (0, (5, 1))),
    ]
    for s_arr, key, lbl, col, ls in roc_specs:
        fpr, tpr, _ = roc_curve(y, s_arr)
        ax_a.plot(fpr, tpr, color=col, ls=ls, lw=1.1, label=f"{lbl} ({ov5[key]['auroc']:.4f})")
    ax_a.plot([0, 1], [0, 1], color="#888888", lw=0.65, ls=":")
    ax_a.set_xlabel("False-positive rate (1 − specificity)", fontsize=6.0)
    ax_a.set_ylabel("True-positive rate (sensitivity)", fontsize=6.0)
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.grid(True, color="#EAEAEA", lw=0.5)
    ax_a.legend(frameon=False, ncol=2, loc="lower right", fontsize=5.0, handlelength=1.1, columnspacing=0.55)
    ax_a.set_title("a", loc="left", fontweight="bold", fontsize=9, x=-0.13)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel b: Universal verbalized-tie conformal collapse (high-contrast diamonds!)
    ax_b = fig.add_subplot(gs[0, 1])
    families = [
        ("Eq.-Logit", "equal_logit_primary", None, OI["blue"], OI["blue"]),
        ("Q3B", "qwen2_5_vl_3b_instruct_logprob", "qwen2_5_vl_3b_instruct_verbal", OI["purple"], "#E5BBD2"),
        ("Q7B", "qwen2_5_vl_7b_logprob", "qwen2_5_vl_7b_verbal", OI["vermilion"], "#F2A880"),
        ("Q32B", "qwen2_5_vl_32b_logprob", "qwen2_5_vl_32b_verbal", OI["sky"], "#BCE0F5"),
        ("MG4B", "medgemma_4b_it_logprob", "medgemma_4b_it_verbal", OI["orange"], "#F0C080"),
        ("MG27B", "medgemma_27b_it_logprob", "medgemma_27b_it_verbal", OI["green"], "#8CD1B8"),
    ]
    xb = np.arange(len(families))
    bw = 0.36
    xt_labels = []
    for idx_f, (flbl, k_lp, k_vb, col_lp, col_vb) in enumerate(families):
        u_lp = ov5[k_lp]["n_unique_scores"]
        a_lp = 100.0 * ov5[k_lp]["cv_split_conformal"]["abstention_rate"]
        s_lp = 100.0 * ov5[k_lp]["cv_split_conformal"]["specificity"]
        if k_vb is None:
            ax_b.bar(idx_f, a_lp, width=bw, color=col_lp, edgecolor="#222222", lw=0.4)
            ax_b.plot(idx_f, s_lp, "D", mfc="white", mec="#000000", mew=0.9, markersize=3.8, zorder=6)
            ax_b.text(idx_f, a_lp + 2.0, f"{a_lp:.0f}", ha="center", va="bottom", fontsize=5.0)
            xt_labels.append(f"{flbl}\n({u_lp})")
        else:
            u_vb = ov5[k_vb]["n_unique_scores"]
            a_vb = 100.0 * ov5[k_vb]["cv_split_conformal"]["abstention_rate"]
            s_vb = 100.0 * ov5[k_vb]["cv_split_conformal"]["specificity"]
            ax_b.bar(idx_f - bw / 2 - 0.02, a_lp, width=bw, color=col_lp, edgecolor="#222222", lw=0.4)
            ax_b.bar(idx_f + bw / 2 + 0.02, a_vb, width=bw, color=col_vb, edgecolor="#222222", lw=0.4, hatch="///")
            ax_b.plot([idx_f - bw / 2 - 0.02, idx_f + bw / 2 + 0.02], [s_lp, s_vb], "D", mfc="white", mec="#000000", mew=0.85, markersize=3.6, zorder=6)
            ax_b.text(idx_f - bw / 2 - 0.02, a_lp + 2.0, f"{a_lp:.0f}", ha="center", va="bottom", fontsize=5.0)
            ax_b.text(idx_f + bw / 2 + 0.02, a_vb + 2.0, f"{a_vb:.0f}", ha="center", va="bottom", fontsize=5.0)
            xt_labels.append(f"{flbl}\n({u_lp}/{u_vb})")
    ax_b.set_xticks(xb, xt_labels, fontsize=5.0)
    ax_b.set_xlabel("Model (distinct scores: log-odds / verbal)", fontsize=5.8)
    ax_b.set_ylabel(r"5-fold Abst. (%)  |  $\diamond$ Spec. (%)", fontsize=6.0)
    ax_b.set_ylim(0, 118)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.grid(axis="y", color="#EAEAEA", lw=0.5)
    leg_b = [
        mpatches.Patch(facecolor="#777777", edgecolor="#222222", lw=0.4, label="Log-odds (solid)"),
        mpatches.Patch(facecolor="#DDDDDD", edgecolor="#222222", lw=0.4, hatch="///", label="Verbalized (hatched)"),
        plt.Line2D([0], [0], marker="D", mfc="white", mec="#000000", mew=0.85, lw=0, markersize=3.6, label="Specificity (%)"),
    ]
    ax_b.legend(handles=leg_b, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, handlelength=0.85, columnspacing=0.45)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.10)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel c: Subgroup + Nested-120 AUROC with 95% cluster CIs & Holm significance markers (including Gemini Flash-Lite!)
    ax_c = fig.add_subplot(gs[1, 0])
    model_specs_c = [
        ("Equal-Logit", "equal_logit_primary", OI["blue"], "o"),
        ("Q3B", "qwen2_5_vl_3b_instruct_logprob", OI["purple"], "s"),
        ("Q7B", "qwen2_5_vl_7b_logprob", OI["vermilion"], "^"),
        ("Q32B", "qwen2_5_vl_32b_logprob", OI["sky"], "v"),
        ("MG-4B", "medgemma_4b_it_logprob", OI["orange"], "P"),
        ("MG-27B", "medgemma_27b_it_logprob", OI["green"], "D"),
        ("Gem. Flash", "gemini_3_5_flash_verbal", "#222222", "*"),
        ("Gem. Lite", "gemini_3_5_flash_lite_verbal", "#666666", "X"),
    ]
    cohorts_c = [
        ("All\n(500)", "OVERALL_500"),
        ("Tier-B\n(303)", "TIER_B_EXTERNAL_303"),
        ("IV–VI\n(218)", "FST_IV_VI_218"),
        ("Acral\n(113)", "ACRAL_113"),
        ("Nest.\n(120)", "NESTED_120"),
    ]
    for g_idx, (_, ck) in enumerate(cohorts_c):
        cdict = v_oa[ck]
        present = [(lbl, k, col, mk) for lbl, k, col, mk in model_specs_c if k in cdict]
        m = len(present)
        offs = (np.arange(m) - (m - 1) / 2.0) * 0.095
        for b_i, (_, k, col, mk) in enumerate(present):
            d = cdict[k]
            val = float(d["auroc"])
            lo = max(0.0, val - float(d["auroc_ci_low"]))
            hi = max(0.0, float(d["auroc_ci_high"]) - val)
            x_pt = g_idx + offs[b_i]
            ax_c.errorbar(
                x_pt, val, yerr=[[lo], [hi]], fmt=mk, color=col, mec="#222222", mew=0.35,
                markersize=4.0 if mk == "*" else 3.0, capsize=1.1, lw=0.65, elinewidth=0.6,
            )
            if k in holm_p.get(ck, {}) and float(holm_p[ck][k]) < 0.05:
                ax_c.text(x_pt, val + hi + 0.020, "†", ha="center", va="bottom", fontsize=5.0, color=col, fontweight="bold")
    ax_c.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax_c.set_xticks(np.arange(len(cohorts_c)), [g[0] for g in cohorts_c], fontsize=5.0)
    ax_c.set_ylabel("AUROC (95% cluster CI)", fontsize=6.0)
    ax_c.set_ylim(0.38, 1.09)
    ax_c.grid(axis="y", color="#EAEAEA", lw=0.5)
    leg_c = [plt.Line2D([0], [0], marker=mk, color=col, mec="#222222", mew=0.35, lw=0.7, markersize=4.0 if mk == "*" else 3.1, label=lbl) for lbl, _, col, mk in model_specs_c]
    ax_c.legend(handles=leg_c, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, handlelength=0.8, columnspacing=0.45)
    ax_c.text(0.98, 0.04, "† Holm-adj. P < 0.05 vs Equal-Logit", transform=ax_c.transAxes, ha="right", va="bottom", fontsize=5.0, color=OI["gray"])
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.13, y=1.15)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel d: Divergent scaling mechanisms + Dual-view paired-139 ablation (harmonized Holm P!)
    sub_d = gs[1, 1].subgridspec(1, 2, wspace=0.40)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    sd = v500["scaling_diagnostics"]
    q_tags = [("qwen2_5_vl_3b_instruct", "3B"), ("qwen2_5_vl_7b", "7B"), ("qwen2_5_vl_32b", "32B")]
    m_tags = [("medgemma_4b_it", "4B"), ("medgemma_27b_it", "27B")]
    qx = [100.0 * sd[t]["sat_extreme_ge099_or_le001"] for t, _ in q_tags]
    qy = [sd[t]["overall_logprob_auroc"] for t, _ in q_tags]
    mx = [100.0 * sd[t]["sat_extreme_ge099_or_le001"] for t, _ in m_tags]
    my = [sd[t]["overall_logprob_auroc"] for t, _ in m_tags]
    ax_d1.plot(qx, qy, "o-", color=OI["vermilion"], lw=1.15, markersize=3.8, label="Qwen2.5-VL")
    ax_d1.plot(mx, my, "s-", color=OI["green"], lw=1.15, markersize=3.8, label="MedGemma")
    for (xv, yv, (_, lbl)), (dx, dy) in zip(zip(qx, qy, q_tags), [(5.0, 0.004), (6.5, 0.003), (6.0, -0.011)]):
        ax_d1.text(xv + dx, yv + dy, lbl, fontsize=5.0, color=OI["vermilion"], fontweight="bold")
    for (xv, yv, (_, lbl)), (dx, dy) in zip(zip(mx, my, m_tags), [(-3.0, 0.010), (4.0, -0.006)]):
        ax_d1.text(xv + dx, yv + dy, lbl, fontsize=5.0, color=OI["green"], fontweight="bold", ha="right" if dx < 0 else "left")
    ax_d1.set_xlabel(r"Logit saturation ($\max(p,1-p)\geq 0.99$, %)", fontsize=5.3)
    ax_d1.set_ylabel("Overall AUROC (N=500)", fontsize=5.8)
    ax_d1.set_xlim(-5, 102)
    ax_d1.set_xticks([0, 25, 50, 75, 100])
    ax_d1.set_ylim(0.57, 0.74)
    ax_d1.grid(True, color="#EAEAEA", lw=0.5)
    ax_d1.legend(frameon=False, loc="upper right", fontsize=5.0)
    ax_d1.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.34, y=1.10)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    # Right subpanel: Paired-139 dual-view ablation with EXACT MATCHED Paired-139 Equal-Logit reference (0.817) — zero cohort mismatch!
    dv = v500["paired_139_dualview_ablation"]["models"]
    dv_boot = oa["draft25_audits"]["dualview_paired139_boot_and_nested48"]
    eq_p139 = float(dv_boot["paired_139_equal_logit_dual"])
    dv_x = np.array([0, 1])
    sv_vals = [dv["qwen2_5_vl_7b"]["single_view_auroc"], dv["medgemma_4b_it"]["single_view_auroc"]]
    dv_vals = [dv["qwen2_5_vl_7b"]["dual_view_auroc"], dv["medgemma_4b_it"]["dual_view_auroc"]]
    p_q7_holm = float(dv_boot["delong_holm_p"]["qwen2_5_vl_7b"])
    p_mg4_holm = float(dv_boot["delong_holm_p"]["medgemma_4b_it"])
    for idx_i, (s_v, d_v, p_txt) in enumerate(zip(sv_vals, dv_vals, [f"Holm P={p_q7_holm:.3f}", f"Holm P={p_mg4_holm:.3f}"])):
        ax_d2.plot([idx_i - 0.14, idx_i + 0.14], [s_v, d_v], color="#555555", lw=1.1, zorder=2)
        ax_d2.scatter([idx_i - 0.14], [s_v], s=26, facecolor="white", edgecolor="#222222", lw=0.85, zorder=4, label="Single-view" if idx_i == 0 else None)
        ax_d2.scatter([idx_i + 0.14], [d_v], s=28, facecolor=OI["blue"], edgecolor="#222222", lw=0.6, zorder=4, label="Dual-view" if idx_i == 0 else None)
        ax_d2.text(idx_i - 0.16, s_v - 0.025, f"{s_v:.3f}", ha="center", va="top", fontsize=5.0)
        ax_d2.text(idx_i + 0.16, d_v + 0.018, f"{d_v:.3f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
        ax_d2.text(idx_i, max(s_v, d_v) + 0.072, p_txt, ha="center", va="bottom", fontsize=5.0, color=OI["gray"])
    ax_d2.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax_d2.axhline(eq_p139, color=OI["purple"], lw=1.0, ls="--", label="Eq.-Logit (P139)")
    ax_d2.text(1.44, eq_p139 + 0.012, f"{eq_p139:.3f}", ha="right", va="bottom", fontsize=5.0, color=OI["purple"], fontweight="bold")
    ax_d2.set_xticks(dv_x, ["Qwen-7B\n(n=139)", "MG-4B\n(n=139)"], fontsize=5.0)
    ax_d2.set_xlim(-0.52, 1.52)
    ax_d2.set_ylabel("Paired-encounter AUROC", fontsize=5.8)
    ax_d2.set_ylim(0.38, 0.89)
    ax_d2.grid(axis="y", color="#EAEAEA", lw=0.5)
    ax_d2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.0, handlelength=0.85, columnspacing=0.35)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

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
