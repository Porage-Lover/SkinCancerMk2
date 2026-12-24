from __future__ import annotations

import argparse
import json
import math
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from backend.core.schemas import (
    AnalyzeResponse,
    Arm2FrontierVLMPayload,
    ClinicianAssessment,
    ClinicianTier,
    ConformalResult,
    StudyArm,
    StudyStartRequest,
    SubmitFinalRequest,
    SubmitInitialRequest,
    TriageAction,
)
from backend.services.study_store import StudyStore

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

OKABE_ITO = {
    "ARM1_UNAIDED": "#000000",
    "ARM2_FRONTIER_VLM": "#D55E00",
    "ARM3_CONFORMAL_ONLY": "#56B4E9",
    "ARM4_FULL_SYSTEM": "#0072B2",
}

ARM_SHORT = {
    "ARM1_UNAIDED": "Arm 1\nUnaided",
    "ARM2_FRONTIER_VLM": "Arm 2\nGemini 3.5\nFlash",
    "ARM3_CONFORMAL_ONLY": "Arm 3\nConformal\nOnly",
    "ARM4_FULL_SYSTEM": "Arm 4\nFull\nSystem",
}


def _load_ai_biopsy_map(cache_dir: Path, pool: list[dict[str, Any]]) -> dict[tuple[str, str], bool]:
    ai_map: dict[tuple[str, str], bool] = {}
    for entry in pool:
        cid = str(entry["case_id"])
        cdir = cache_dir / cid
        p2 = cdir / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json"
        if p2.exists():
            a2 = Arm2FrontierVLMPayload.model_validate_json(p2.read_text(encoding="utf-8"))
            ai_map[(cid, StudyArm.ARM2_FRONTIER_VLM.value)] = bool(a2.biopsy_recommended)
        p3 = cdir / f"{StudyArm.ARM3_CONFORMAL_ONLY.value}.json"
        if p3.exists():
            a3 = ConformalResult.model_validate_json(p3.read_text(encoding="utf-8"))
            ai_map[(cid, StudyArm.ARM3_CONFORMAL_ONLY.value)] = (
                a3.triage_action != TriageAction.LOW_RISK_MONITOR
            )
        p4 = cdir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json"
        if p4.exists():
            a4 = AnalyzeResponse.model_validate_json(p4.read_text(encoding="utf-8"))
            ai_map[(cid, StudyArm.ARM4_FULL_SYSTEM.value)] = (
                a4.triage_action != TriageAction.LOW_RISK_MONITOR
            )
    return ai_map


def load_trial_dataframe(db_path: Path, cache_dir: Path) -> pd.DataFrame:
    pool = json.loads((cache_dir / "master_pool.json").read_text(encoding="utf-8"))
    pool_by_id = {str(c["case_id"]): c for c in pool}
    ai_map = _load_ai_biopsy_map(cache_dir, pool)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT p.session_id, p.participant_code, p.clinician_tier, p.years_experience,
                   p.uses_dermoscopy, p.assigned_arm, p.block_id,
                   t.case_id, t.case_opened_at, t.initial_submitted_at, t.initial_json,
                   t.ai_revealed_at, t.final_submitted_at, t.final_json
            FROM trial_responses t
            JOIN participants p ON p.session_id = t.session_id
            WHERE t.initial_json IS NOT NULL AND t.final_json IS NOT NULL
            ORDER BY p.session_id, t.case_id
            """
        ).fetchall()

    records: list[dict[str, Any]] = []
    for r in rows:
        cid = str(r["case_id"])
        meta = pool_by_id[cid]
        init_a = json.loads(r["initial_json"])
        final_a = json.loads(r["final_json"])
        y = int(meta["malignancy_binary"])
        init_biopsy = int(bool(init_a["biopsy_recommended"]))
        final_biopsy = int(bool(final_a["biopsy_recommended"]))
        init_correct = int(init_biopsy == y)
        final_correct = int(final_biopsy == y)

        arm = str(r["assigned_arm"])
        ai_rec = ai_map.get((cid, arm))
        ai_correct: Optional[int] = int(int(ai_rec) == y) if ai_rec is not None else None
        switched = int(init_biopsy != final_biopsy)

        # Appropriate reliance: correct final when AI is right OR kept/switched away when AI is wrong
        appropriate_reliance: Optional[int] = final_correct if ai_rec is not None else None
        harmful_deference: Optional[int] = (
            int(init_correct == 1 and final_correct == 0 and ai_correct == 0)
            if ai_rec is not None
            else None
        )
        beneficial_deference: Optional[int] = (
            int(init_correct == 0 and final_correct == 1 and ai_correct == 1)
            if ai_rec is not None
            else None
        )

        read_sec: Optional[float] = None
        if r["case_opened_at"] and r["final_submitted_at"]:
            t0 = datetime.fromisoformat(str(r["case_opened_at"]))
            t1 = datetime.fromisoformat(str(r["final_submitted_at"]))
            read_sec = max(0.0, float((t1 - t0).total_seconds()))

        records.append(
            {
                "reader_id": str(r["session_id"]),
                "participant_code": str(r["participant_code"]),
                "clinician_tier": str(r["clinician_tier"]),
                "assigned_arm": arm,
                "block_id": int(r["block_id"]),
                "case_id": cid,
                "modality": str(meta["modality"]),
                "anatomical_domain": str(meta["anatomical_domain"]),
                "fst_stratum": str(meta["fst_stratum"]),
                "y": y,
                "init_biopsy": init_biopsy,
                "final_biopsy": final_biopsy,
                "init_correct": init_correct,
                "final_correct": final_correct,
                "ai_biopsy": int(ai_rec) if ai_rec is not None else np.nan,
                "ai_correct": ai_correct if ai_correct is not None else np.nan,
                "switched": switched,
                "appropriate_reliance": appropriate_reliance if appropriate_reliance is not None else np.nan,
                "harmful_deference": harmful_deference if harmful_deference is not None else np.nan,
                "beneficial_deference": beneficial_deference if beneficial_deference is not None else np.nan,
                "read_time_sec": read_sec if read_sec is not None else np.nan,
            }
        )
    return pd.DataFrame(records)


def _dca_nb(y: np.ndarray, pred: np.ndarray, pt: float = 0.10) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    tp = float(np.sum((y == 1) & (pred == 1)))
    fp = float(np.sum((y == 0) & (pred == 1)))
    return float((tp / n) - (fp / n) * (pt / (1.0 - pt)))


def summarize_endpoints(df: pd.DataFrame, pt: float = 0.10) -> dict[str, Any]:
    out: dict[str, Any] = {"by_arm": {}, "by_arm_and_tier": {}}
    for arm, g in df.groupby("assigned_arm"):
        y = g["y"].to_numpy(dtype=np.int64)
        fb = g["final_biopsy"].to_numpy(dtype=np.int64)
        ai_inc = g[g["ai_correct"] == 0]
        ai_cor = g[g["ai_correct"] == 1]
        out["by_arm"][str(arm)] = {
            "n_reads": int(len(g)),
            "n_readers": int(g["reader_id"].nunique()),
            "sensitivity": float(np.sum((y == 1) & (fb == 1)) / max(np.sum(y == 1), 1)),
            "specificity": float(np.sum((y == 0) & (fb == 0)) / max(np.sum(y == 0), 1)),
            "accuracy": float(g["final_correct"].mean()),
            "appropriate_reliance": (
                float(g["appropriate_reliance"].dropna().mean())
                if g["appropriate_reliance"].notna().any()
                else None
            ),
            "harmful_deference_on_ai_incorrect": (
                float(ai_inc["harmful_deference"].mean()) if len(ai_inc) > 0 else None
            ),
            "beneficial_deference_on_ai_correct": (
                float(ai_cor["beneficial_deference"].mean()) if len(ai_cor) > 0 else None
            ),
            "dca_net_benefit_at_10pct": _dca_nb(y, fb, pt=pt),
            "median_read_time_sec": (
                float(g["read_time_sec"].dropna().median())
                if g["read_time_sec"].notna().any()
                else None
            ),
        }
    for (arm, tier), g in df.groupby(["assigned_arm", "clinician_tier"]):
        y = g["y"].to_numpy(dtype=np.int64)
        fb = g["final_biopsy"].to_numpy(dtype=np.int64)
        out["by_arm_and_tier"][f"{arm}|{tier}"] = {
            "n_reads": int(len(g)),
            "n_readers": int(g["reader_id"].nunique()),
            "accuracy": float(g["final_correct"].mean()),
            "dca_net_benefit_at_10pct": _dca_nb(y, fb, pt=pt),
        }
    return out


def fit_crossed_glmm(df: pd.DataFrame, outcome_col: str = "final_correct") -> dict[str, Any]:
    """Fit crossed random-effects logistic GLMM (reader + case random intercepts) via VB."""
    sub = df.dropna(subset=[outcome_col]).copy()
    sub["y_out"] = sub[outcome_col].astype(int)
    sub["assigned_arm"] = pd.Categorical(
        sub["assigned_arm"],
        categories=[a.value for a in StudyArm if a.value in sub["assigned_arm"].unique()],
    )
    sub["clinician_tier"] = pd.Categorical(
        sub["clinician_tier"],
        categories=[t.value for t in ClinicianTier if t.value in sub["clinician_tier"].unique()],
    )
    vc = {"reader": "0 + C(reader_id)", "case": "0 + C(case_id)"}
    formula = "y_out ~ C(assigned_arm) * C(clinician_tier)"
    model = BinomialBayesMixedGLM.from_formula(formula, vc, sub)
    res = model.fit_vb()
    names = list(model.exog_names)
    coefs = {
        name: {
            "log_odds": float(res.fe_mean[i]),
            "sd": float(res.fe_sd[i]),
            "odds_ratio": float(math.exp(np.clip(res.fe_mean[i], -20, 20))),
            "or_ci_low": float(math.exp(np.clip(res.fe_mean[i] - 1.96 * res.fe_sd[i], -20, 20))),
            "or_ci_high": float(math.exp(np.clip(res.fe_mean[i] + 1.96 * res.fe_sd[i], -20, 20))),
        }
        for i, name in enumerate(names)
    }
    return {
        "formula": formula,
        "random_effects": vc,
        "n_obs": int(len(sub)),
        "fixed_effects": coefs,
        "random_effect_log_sd": [float(v) for v in res.vcp_mean],
    }


def write_r_lme4_companion_script(out_path: Path, csv_path: Path) -> None:
    out_path.write_text(
        f"""# Exact Laplace / AGHQ Crossed Random-Effects GLMM Verification (R lme4)
library(lme4)
df <- read.csv("{csv_path.name}")
df$assigned_arm <- relevel(factor(df$assigned_arm), ref = "ARM1_UNAIDED")
df$clinician_tier <- factor(df$clinician_tier)
df$reader_id <- factor(df$reader_id)
df$case_id <- factor(df$case_id)

m_acc <- glmer(
  final_correct ~ assigned_arm * clinician_tier + (1 | reader_id) + (1 | case_id),
  data = df, family = binomial(link = "logit"), control = glmerControl(optimizer = "bobyqa")
)
summary(m_acc)

df_ai <- subset(df, assigned_arm != "ARM1_UNAIDED" & !is.na(harmful_deference))
df_ai$assigned_arm <- relevel(droplevels(df_ai$assigned_arm), ref = "ARM2_FRONTIER_VLM")
m_hd <- glmer(
  harmful_deference ~ assigned_arm * clinician_tier + (1 | reader_id) + (1 | case_id),
  data = df_ai, family = binomial(link = "logit"), control = glmerControl(optimizer = "bobyqa")
)
summary(m_hd)
""",
        encoding="utf-8",
    )


def render_table3_and_fig4(
    summary: dict[str, Any], out_md: Path, out_fig_prefix: Path
) -> None:
    lines = [
        "# Table 3 — Prospective 4-Arm Human-First MRMC Reader Study Outcomes",
        "",
        "| Study Arm | Clinicians (n) | Reads (n) | Sensitivity | Specificity | Appropriate Reliance | Harmful Deference (AI-incorrect) | DCA Net Benefit (pt=0.10) | Median Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    arms = [a.value for a in StudyArm if a.value in summary["by_arm"]]
    for arm in arms:
        s = summary["by_arm"][arm]
        ar = f"{100*s['appropriate_reliance']:.1f}%" if s["appropriate_reliance"] is not None else "—"
        hd = (
            f"{100*s['harmful_deference_on_ai_incorrect']:.1f}%"
            if s["harmful_deference_on_ai_incorrect"] is not None
            else "—"
        )
        mt = f"{s['median_read_time_sec']:.1f}" if s["median_read_time_sec"] is not None else "—"
        lines.append(
            f"| {arm} | {s['n_readers']} | {s['n_reads']} | {100*s['sensitivity']:.1f}% | "
            f"{100*s['specificity']:.1f}% | {ar} | {hd} | {s['dca_net_benefit_at_10pct']:.3f} | {mt} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 4 (180 mm double-column, 1x3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 62 / 25.4), constrained_layout=True)
    colors = [OKABE_ITO[a] for a in arms]
    labels = [ARM_SHORT[a] for a in arms]
    x = np.arange(len(arms))

    # Panel a: Final Diagnostic Accuracy
    accs = [100.0 * summary["by_arm"][a]["accuracy"] for a in arms]
    axes[0].bar(x, accs, color=colors, width=0.62, edgecolor="#222222", linewidth=0.5)
    axes[0].set_ylabel("Diagnostic accuracy (%)", fontsize=7)
    axes[0].set_xticks(x, labels, fontsize=6)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("a", loc="left", fontweight="bold", fontsize=9)

    # Panel b: Harmful Deference on AI-incorrect cases (Arms 2-4)
    ai_arms = [a for a in arms if a != StudyArm.ARM1_UNAIDED.value]
    hx = np.arange(len(ai_arms))
    hvals = [
        100.0 * (summary["by_arm"][a]["harmful_deference_on_ai_incorrect"] or 0.0)
        for a in ai_arms
    ]
    axes[1].bar(
        hx, hvals, color=[OKABE_ITO[a] for a in ai_arms], width=0.58, edgecolor="#222222", linewidth=0.5
    )
    axes[1].set_ylabel("Harmful deference (%)", fontsize=7)
    axes[1].set_xticks(hx, [ARM_SHORT[a] for a in ai_arms], fontsize=6)
    axes[1].set_ylim(0, max(50, max(hvals, default=20) * 1.25))
    axes[1].set_title("b", loc="left", fontweight="bold", fontsize=9)

    # Panel c: Decision Curve Net Benefit (pt=0.10)
    nb = [summary["by_arm"][a]["dca_net_benefit_at_10pct"] for a in arms]
    axes[2].bar(x, nb, color=colors, width=0.62, edgecolor="#222222", linewidth=0.5)
    axes[2].set_ylabel("Net benefit ($p_t$ = 0.10)", fontsize=7)
    axes[2].set_xticks(x, labels, fontsize=6)
    axes[2].axhline(0.0, color="#666666", linewidth=0.6, linestyle="--")
    axes[2].set_title("c", loc="left", fontweight="bold", fontsize=9)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=6, width=0.6)

    out_fig_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_fig_prefix.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def _populate_synthetic_db(db_path: Path, cache_dir: Path, seed: int = 7) -> None:
    """Build a temporary synthetic study.db ONLY for pipeline smoke testing (never written to paper/)."""
    rng = np.random.default_rng(seed)
    pool = json.loads((cache_dir / "master_pool.json").read_text(encoding="utf-8"))
    pool_by_id = {str(c["case_id"]): c for c in pool}
    ai_map = _load_ai_biopsy_map(cache_dir, pool)
    store = StudyStore(db_path=db_path, cache_dir=cache_dir)

    tiers = [ClinicianTier.PCP, ClinicianTier.RESIDENT, ClinicianTier.DERMATOLOGIST]
    for idx in range(12):
        tier = tiers[idx // 4]
        start = store.start_session(
            StudyStartRequest(
                participant_code=f"SYN_{idx:02d}",
                clinician_tier=tier,
                years_experience=3 + idx,
                uses_dermoscopy=(tier == ClinicianTier.DERMATOLOGIST),
            )
        )
        while True:
            nxt = store.get_next_case(start.session_id)
            if nxt["study_completed"]:
                break
            cid = nxt["case_id"]
            y = int(pool_by_id[cid]["malignancy_binary"])
            init_b = bool(y if rng.random() < 0.72 else 1 - y)
            store.submit_initial(
                SubmitInitialRequest(
                    session_id=start.session_id,
                    case_id=cid,
                    assessment=ClinicianAssessment(
                        malignancy_suspicion_pct=75.0 if init_b else 20.0,
                        biopsy_recommended=init_b,
                        top_differential="mel" if init_b else "nv",
                        confidence_rating=3,
                    ),
                )
            )
            if start.assigned_arm != StudyArm.ARM1_UNAIDED:
                store.reveal_ai(start.session_id, cid)
                ai_b = ai_map[(cid, start.assigned_arm.value)]
                final_b = bool(ai_b if rng.random() < 0.35 else init_b)
                store.submit_final(
                    SubmitFinalRequest(
                        session_id=start.session_id,
                        case_id=cid,
                        assessment=ClinicianAssessment(
                            malignancy_suspicion_pct=80.0 if final_b else 15.0,
                            biopsy_recommended=final_b,
                            top_differential="mel" if final_b else "nv",
                            confidence_rating=4,
                        ),
                    )
                )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze locked 4-arm Human-First MRMC reader study SQLite DB."
    )
    parser.add_argument("--db-path", type=Path, default=Path("data/study.db"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/study_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper"))
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run_synthetic:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            db_path = tdir / "synthetic_study.db"
            _populate_synthetic_db(db_path, args.cache_dir)
            df = load_trial_dataframe(db_path, args.cache_dir)
            summary = summarize_endpoints(df)
            glmm = fit_crossed_glmm(df, outcome_col="final_correct")
            csv_path = tdir / "trial_reads.csv"
            df.to_csv(csv_path, index=False)
            r_path = tdir / "verify_lme4.R"
            write_r_lme4_companion_script(r_path, csv_path)
            render_table3_and_fig4(summary, tdir / "table3_mrmc.md", tdir / "fig4_mrmc_reader_study")
            assert (tdir / "fig4_mrmc_reader_study.pdf").exists()
            assert (tdir / "table3_mrmc.md").exists()
            print(
                f"[DRY-RUN OK] synthetic_reads={len(df)} readers={df['reader_id'].nunique()} "
                f"glmm_fixed_effects={len(glmm['fixed_effects'])}. No files written to paper/."
            )
            return 0

    if not args.db_path.exists():
        raise FileNotFoundError(
            f"Locked clinician study DB not found at {args.db_path}. "
            "Use --dry-run-synthetic to smoke-test the analysis pipeline."
        )

    df = load_trial_dataframe(args.db_path, args.cache_dir)
    if df.empty:
        raise ValueError("No completed trial_responses rows found in study.db.")

    summary = summarize_endpoints(df)
    glmm_acc = fit_crossed_glmm(df, outcome_col="final_correct")
    ai_df = df[df["assigned_arm"] != StudyArm.ARM1_UNAIDED.value]
    glmm_hd = fit_crossed_glmm(ai_df, outcome_col="harmful_deference") if not ai_df.empty else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "mrmc_trial_reads.csv"
    df.to_csv(csv_path, index=False)
    write_r_lme4_companion_script(args.output_dir / "verify_mrmc_lme4.R", csv_path)

    results = {"summary": summary, "glmm_accuracy": glmm_acc, "glmm_harmful_deference": glmm_hd}
    (args.output_dir / "mrmc_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_table3_and_fig4(
        summary,
        args.output_dir / "table3_mrmc.md",
        args.output_dir / "figures" / "fig4_mrmc_reader_study",
    )
    print(f"MRMC analysis complete -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
