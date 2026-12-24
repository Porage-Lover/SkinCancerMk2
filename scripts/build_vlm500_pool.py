from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.schemas import AnatomicalDomain, derive_fst_stratum

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"
OUT_PATH = PROCESSED_DIR / "vlm500_pool.parquet"


def main() -> int:
    pred_fm = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    ens_path = PROCESSED_DIR / "predictions_ensemble.parquet"
    ens_map = {}
    if ens_path.exists():
        pred_ens = pd.read_parquet(ens_path)
        ens_map = dict(zip(pred_ens["lesion_uid"].astype(str), pred_ens["p_mal"].to_numpy(dtype=np.float64)))

    td = pred_fm[
        (pred_fm["split"] == "test")
        & (pred_fm["biopsy_proven"] == True)  # noqa: E712
        & (pred_fm["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy().reset_index(drop=True)
    td["fst_stratum"] = [
        derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in td["fst_clinician"]
    ]

    pool120 = json.loads((STUDY_CACHE_DIR / "master_pool.json").read_text(encoding="utf-8"))
    case_map = {str(e["lesion_uid"]): str(e["case_id"]) for e in pool120}

    is_fst = td["fst_stratum"] == "FST_IV_VI"
    is_acr = td["anatomical_domain"] == "ACRAL_GLABROUS"
    is_120 = td["lesion_uid"].astype(str).isin(case_map)

    must_keep = td[is_fst | is_acr | is_120].copy()
    need_extra = 500 - len(must_keep)
    assert need_extra == 106, f"Expected 106 extra lesions, got {need_extra} (must_keep={len(must_keep)})"

    rem = td[~(is_fst | is_acr | is_120)].copy()
    # Prefer patients not already in must_keep
    used_pats = set(must_keep["patient_uid"].astype(str))
    rem_fresh = rem[~rem["patient_uid"].astype(str).isin(used_pats)].copy()
    pool_rem = rem_fresh if len(rem_fresh) >= need_extra else rem

    rng = np.random.default_rng(42)
    pool_rem["strat_key"] = pool_rem["source_dataset"].astype(str) + "|" + pool_rem["malignancy_binary"].astype(str)
    counts = pool_rem["strat_key"].value_counts()
    raw_alloc = (counts / counts.sum()) * need_extra
    alloc = np.floor(raw_alloc).astype(int)
    rem_slots = need_extra - int(alloc.sum())
    if rem_slots > 0:
        fracs = (raw_alloc - alloc).sort_values(ascending=False)
        for k in fracs.index[:rem_slots]:
            alloc[k] += 1

    picked_indices: list[int] = []
    for k, k_n in alloc.items():
        if k_n <= 0:
            continue
        sub = pool_rem[pool_rem["strat_key"] == k]
        # Patient-grouped sampling (1 lesion per patient first)
        pats = sub["patient_uid"].astype(str).unique().tolist()
        rng.shuffle(pats)
        chosen: list[int] = []
        for pid in pats:
            if len(chosen) >= k_n:
                break
            rows_p = sub.index[sub["patient_uid"].astype(str) == pid].tolist()
            chosen.append(int(rng.choice(rows_p)))
        if len(chosen) < k_n:
            left = [int(i) for i in sub.index if int(i) not in chosen]
            rng.shuffle(left)
            chosen.extend(left[: k_n - len(chosen)])
        picked_indices.extend(chosen)

    extra_df = pool_rem.loc[picked_indices].drop(columns=["strat_key"])
    vlm500 = pd.concat([must_keep, extra_df], ignore_index=True)

    vlm500["in_gemini120"] = vlm500["lesion_uid"].astype(str).isin(case_map)
    vlm500["case_id_120"] = [case_map.get(str(u), None) for u in vlm500["lesion_uid"]]
    vlm500["p_mal_dermfm_zero"] = vlm500["p_mal"].to_numpy(dtype=np.float64)
    vlm500["p_mal_ensemble"] = [ens_map.get(str(u), float("nan")) for u in vlm500["lesion_uid"]]

    keep_cols = [
        "lesion_uid", "patient_uid", "source_dataset", "modality",
        "anatomical_site", "anatomical_domain", "fst_clinician", "fst_stratum",
        "age", "sex", "malignancy_binary", "dx_11class",
        "derm_image_path", "clin_image_path",
        "in_gemini120", "case_id_120", "p_mal_dermfm_zero", "p_mal_ensemble",
    ]
    vlm500 = vlm500[keep_cols].sort_values(["in_gemini120", "source_dataset", "lesion_uid"], ascending=[False, True, True]).reset_index(drop=True)

    # Hard assertions
    assert len(vlm500) == 500
    assert int((vlm500["fst_stratum"] == "FST_IV_VI").sum()) == 218
    assert int((vlm500["anatomical_domain"] == "ACRAL_GLABROUS").sum()) == 113
    assert int(vlm500["in_gemini120"].sum()) == 120
    assert vlm500["lesion_uid"].nunique() == 500

    vlm500.to_parquet(OUT_PATH, index=False)
    summary = {
        "n_total": int(len(vlm500)),
        "n_patients": int(vlm500["patient_uid"].nunique()),
        "n_malignant": int(vlm500["malignancy_binary"].sum()),
        "n_benign": int((vlm500["malignancy_binary"] == 0).sum()),
        "n_fst_iv_vi": int((vlm500["fst_stratum"] == "FST_IV_VI").sum()),
        "n_fst_iv_vi_mal": int(((vlm500["fst_stratum"] == "FST_IV_VI") & (vlm500["malignancy_binary"] == 1)).sum()),
        "n_acral": int((vlm500["anatomical_domain"] == "ACRAL_GLABROUS").sum()),
        "n_acral_mal": int(((vlm500["anatomical_domain"] == "ACRAL_GLABROUS") & (vlm500["malignancy_binary"] == 1)).sum()),
        "n_in_gemini120": int(vlm500["in_gemini120"].sum()),
        "by_dataset": {str(k): int(v) for k, v in vlm500["source_dataset"].value_counts().items()},
        "by_modality": {str(k): int(v) for k, v in vlm500["modality"].value_counts().items()},
    }
    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    stats["vlm500_pool_summary"] = summary
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH.name}: {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
