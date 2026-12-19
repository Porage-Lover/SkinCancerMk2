from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from sklearn.metrics import roc_auc_score

from backend.core.schemas import (
    AnalyzeResponse,
    Arm2FrontierVLMPayload,
    StudyArm,
    TriageAction,
)


def _compute_binary_metrics(
    records: list[dict[str, Any]],
    pred_key: str,
    *,
    include_arm4_extras: bool = False,
) -> dict[str, Any]:
    n = len(records)
    n_mal = sum(1 for r in records if r["y"] == 1)
    n_ben = sum(1 for r in records if r["y"] == 0)
    tp = sum(1 for r in records if r["y"] == 1 and bool(r[pred_key]))
    fn = sum(1 for r in records if r["y"] == 1 and not bool(r[pred_key]))
    tn = sum(1 for r in records if r["y"] == 0 and not bool(r[pred_key]))
    fp = sum(1 for r in records if r["y"] == 0 and bool(r[pred_key]))

    metrics: dict[str, Any] = {
        "n": n,
        "n_mal": n_mal,
        "n_ben": n_ben,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": float(tp / n_mal) if n_mal else None,
        "specificity": float(tn / n_ben) if n_ben else None,
        "referral_rate": float((tp + fp) / n) if n else None,
    }
    if include_arm4_extras:
        abst = sum(1 for r in records if bool(r["arm4_abstain"]))
        metrics["abstention_count"] = abst
        metrics["abstention_rate"] = float(abst / n) if n else None
        ys = [r["y"] for r in records if r["p_mal"] is not None]
        ps = [r["p_mal"] for r in records if r["p_mal"] is not None]
        metrics["p_mal_auroc"] = float(roc_auc_score(ys, ps)) if len(set(ys)) == 2 else None
    return metrics


def _summarize_cohorts(
    records: list[dict[str, Any]],
    arms: list[tuple[str, str, bool]],
) -> dict[str, dict[str, Any]]:
    cohorts = [
        ("OVERALL", records),
        ("FST_IV_VI", [r for r in records if r["fst_stratum"] == "FST_IV_VI"]),
        ("ACRAL_GLABROUS", [r for r in records if r["anatomical_domain"] == "ACRAL_GLABROUS"]),
    ]
    out: dict[str, dict[str, Any]] = {}
    for cohort_name, subset in cohorts:
        cohort_stats: dict[str, Any] = {
            "n": len(subset),
            "n_mal": sum(1 for r in subset if r["y"] == 1),
            "n_ben": sum(1 for r in subset if r["y"] == 0),
        }
        for arm_label, pred_key, is_arm4 in arms:
            cohort_stats[arm_label] = _compute_binary_metrics(
                subset, pred_key, include_arm4_extras=is_arm4
            )
        out[cohort_name] = cohort_stats
    return out


def evaluate_arm2_vs_arm4(
    study_cache_dir: Path,
    flagship_dir: Optional[Path] = None,
    flagship_model: str = "gemini-3.5-flash",
) -> dict[str, Any]:
    """Compare full-pool flash-lite and paired flagship Arm-2 payloads against Arm-4 conformal triage."""
    pool_path = study_cache_dir / "master_pool.json"
    if not pool_path.exists():
        raise FileNotFoundError(f"Missing master_pool.json at {pool_path}.")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))

    flagship_map: dict[str, Arm2FrontierVLMPayload] = {}
    if flagship_dir is not None and flagship_dir.exists():
        for entry in pool:
            cid = str(entry["case_id"])
            fp = flagship_dir / cid / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json"
            if not fp.exists():
                continue
            parsed = Arm2FrontierVLMPayload.model_validate_json(fp.read_text(encoding="utf-8"))
            if parsed.provider != "mock" and parsed.model_name == flagship_model:
                flagship_map[cid] = parsed

    records: list[dict[str, Any]] = []
    lite_models: set[str] = set()
    for entry in pool:
        cid = str(entry["case_id"])
        cdir = study_cache_dir / cid
        supp_path = cdir / "ARM2_FLASH_LITE_SUPPLEMENTARY.json"
        arm2_path = supp_path if supp_path.exists() else (cdir / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json")
        arm2_lite = Arm2FrontierVLMPayload.model_validate_json(arm2_path.read_text(encoding="utf-8"))
        lite_models.add(arm2_lite.model_name)

        arm4 = AnalyzeResponse.model_validate_json(
            (cdir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").read_text(encoding="utf-8")
        )
        flagship_payload = flagship_map.get(cid)
        records.append(
            {
                "case_id": cid,
                "lesion_uid": str(entry["lesion_uid"]),
                "y": int(entry["malignancy_binary"]),
                "fst_stratum": str(entry["fst_stratum"]),
                "anatomical_domain": str(entry["anatomical_domain"]),
                "arm2_lite_pos": bool(arm2_lite.biopsy_recommended),
                "arm2_flagship_pos": bool(flagship_payload.biopsy_recommended)
                if flagship_payload is not None
                else None,
                "arm4_pos": arm4.triage_action != TriageAction.LOW_RISK_MONITOR,
                "arm4_abstain": arm4.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL,
                "p_mal": float(arm4.p_mal) if arm4.p_mal is not None else None,
            }
        )

    full_pool_summary = _summarize_cohorts(
        records,
        arms=[
            ("arm2_flash_lite", "arm2_lite_pos", False),
            ("arm4_dermfm_zero", "arm4_pos", True),
        ],
    )

    paired_records = [r for r in records if r["arm2_flagship_pos"] is not None]
    paired_summary: Optional[dict[str, Any]] = None
    if paired_records:
        paired_summary = _summarize_cohorts(
            paired_records,
            arms=[
                ("arm2_flagship", "arm2_flagship_pos", False),
                ("arm2_flash_lite", "arm2_lite_pos", False),
                ("arm4_dermfm_zero", "arm4_pos", True),
            ],
        )

    return {
        "n_pool": len(records),
        "flash_lite_models": sorted(lite_models),
        "flagship_model": flagship_model,
        "flagship_completed": len(paired_records),
        "flagship_remaining": len(records) - len(paired_records),
        "full_pool_120": full_pool_summary,
        "paired_flagship": paired_summary,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def _print_table(title: str, summary: dict[str, Any], arm_labels: list[tuple[str, str]]) -> None:
    print(f"\n### {title}")
    print("| Cohort | Arm | Sens | Spec | FN | Ref Rate | Abst / AUROC |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
    for cohort_name in ("OVERALL", "FST_IV_VI", "ACRAL_GLABROUS"):
        c = summary[cohort_name]
        header = f"**{cohort_name}** (N={c['n']}, {c['n_mal']} mal / {c['n_ben']} ben)"
        for i, (key, label) in enumerate(arm_labels):
            m = c[key]
            extra = "-"
            if "abstention_rate" in m:
                auroc_s = f"{m['p_mal_auroc']:.4f}" if m.get("p_mal_auroc") is not None else "N/A"
                extra = f"abst={_fmt_pct(m['abstention_rate'])} ({m['abstention_count']}/{m['n']}), AUROC={auroc_s}"
            print(
                f"| {header if i == 0 else ''} | {label} | {_fmt_pct(m['sensitivity'])} "
                f"({m['tp']}/{m['n_mal']}) | {_fmt_pct(m['specificity'])} ({m['tn']}/{m['n_ben']}) "
                f"| {m['fn']} | {_fmt_pct(m['referral_rate'])} | {extra} |"
            )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare full-pool flash-lite and paired flagship Arm-2 VLMs against Arm-4 conformal triage."
    )
    parser.add_argument("--study-cache-dir", type=Path, default=Path("data/study_cache"))
    parser.add_argument(
        "--flagship-dir",
        type=Path,
        default=Path("data/study_cache_gemini_3_5_flash_partial"),
    )
    parser.add_argument("--flagship-model", type=str, default="gemini-3.5-flash")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("data/processed/arm2_vs_arm4_benchmark.json"),
    )
    args = parser.parse_args(argv)

    report = evaluate_arm2_vs_arm4(
        study_cache_dir=args.study_cache_dir,
        flagship_dir=args.flagship_dir,
        flagship_model=args.flagship_model,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _print_table(
        f"Full Pool (N={report['n_pool']})",
        report["full_pool_120"],
        [
            ("arm2_flash_lite", f"Arm-2 ({', '.join(report['flash_lite_models'])})"),
            ("arm4_dermfm_zero", "Arm-4 (dermfm_zero LoRA conf)"),
        ],
    )
    if report["paired_flagship"] is not None:
        _print_table(
            f"Paired Flagship Cohort (N={report['flagship_completed']}/{report['n_pool']}, {report['flagship_remaining']} remaining)",
            report["paired_flagship"],
            [
                ("arm2_flagship", f"Arm-2 ({report['flagship_model']})"),
                ("arm2_flash_lite", f"Arm-2 ({', '.join(report['flash_lite_models'])})"),
                ("arm4_dermfm_zero", "Arm-4 (dermfm_zero LoRA conf)"),
            ],
        )
    print(f"\nSaved benchmark report -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
