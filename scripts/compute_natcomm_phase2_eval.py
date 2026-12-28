from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROC = PROJECT_ROOT / "data" / "processed"
P2_DIR = PROC / "natcomm_phase2_outputs"

TIER_A_DS = {"milk10k", "bald", "derm7pt", "pad_ufes_20"}
TIER_B_DS = {"mra_midas", "ddi", "ddi2"}


# ==============================================================================
# Exact Fast DeLong paired AUROC test + Patient-Cluster Bootstrap CIs & P-values
# ==============================================================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    return rankdata(x, method="average")


def _fast_delong(preds_sorted: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, np.atleast_2d(delongcov)


def paired_delong_p(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(-y)
    m = int((y == 1).sum())
    preds = np.vstack([s1[order], s2[order]])
    aucs, cov = _fast_delong(preds, m)
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return 1.0 if abs(aucs[0] - aucs[1]) < 1e-12 else 0.0
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    return float(2.0 * norm.sf(abs(z)))


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC (matches sklearn.metrics.roc_auc_score to <1e-14)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = _compute_midrank(s)
    return float((ranks[y == 1].sum() - 0.5 * n1 * (n1 + 1)) / (n1 * n0))


def cluster_boot_ci(
    y: np.ndarray,
    s: np.ndarray,
    pids: np.ndarray,
    metric: str = "auroc",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pids = np.asarray(pids, dtype=str)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    fn = _fast_auc if metric == "auroc" else average_precision_score
    point = float(roc_auc_score(y, s) if metric == "auroc" else average_precision_score(y, s))
    uniq_p, inv = np.unique(pids, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uniq_p))]
    rng = np.random.default_rng(seed)
    vals = []
    n_g = len(groups)
    for _ in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([groups[i] for i in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        vals.append(float(fn(yb, s[idx])))
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_cluster_boot_p(
    y: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    pids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Return (delta = auc1 - auc2, ci_lo, ci_hi, two_sided_p)."""
    y = np.asarray(y, dtype=int)
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    pids = np.asarray(pids, dtype=str)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    delta = float(_fast_auc(y, s1) - _fast_auc(y, s2))
    uniq_p, inv = np.unique(pids, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uniq_p))]
    rng = np.random.default_rng(seed)
    diffs = []
    n_g = len(groups)
    for _ in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([groups[i] for i in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(float(_fast_auc(yb, s1[idx]) - _fast_auc(yb, s2[idx])))
    if not diffs:
        return delta, float("nan"), float("nan"), float("nan")
    arr = np.asarray(diffs)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    b_eff = len(arr)
    p_pos = float((np.sum(arr <= 0.0) + 1.0) / (b_eff + 1.0))
    p_neg = float((np.sum(arr >= 0.0) + 1.0) / (b_eff + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return delta, float(lo), float(hi), p_two


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    idx = np.argsort([1.0 if (p is None or np.isnan(p)) else p for p in pvals])
    adj = [float("nan")] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        p = pvals[i]
        if p is None or np.isnan(p):
            adj[i] = float("nan")
            continue
        val = min(1.0, max(prev, (m - rank) * p))
        adj[i] = float(val)
        prev = val
    return adj


# ==============================================================================
# Symmetric 5-Fold Patient-Grouped Label-Conditional Split-Conformal on VLM-500
# ==============================================================================
def split_conformal_5fold(
    scores: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    subgroups: dict[str, np.ndarray],
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
) -> dict[str, Any]:
    """Fixed-model 5-fold patient-grouped label-conditional split-conformal (shuffled, seed=42)."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    pids = np.asarray(pids, dtype=str)
    n = len(y)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    # Prediction set flags per lesion: in_1 (malignant retained), in_0 (benign retained)
    in_1 = np.zeros(n, dtype=bool)
    in_0 = np.zeros(n, dtype=bool)

    for cal_idx, test_idx in sgkf.split(np.zeros(n), y, groups=pids):
        s_cal, y_cal = scores[cal_idx], y[cal_idx]
        s_mal = 1.0 - s_cal[y_cal == 1]
        s_ben = s_cal[y_cal == 0]

        n1 = len(s_mal)
        k1 = math.ceil((n1 + 1) * (1.0 - alpha_fn))
        q1 = 1.0 if k1 > n1 else float(np.sort(s_mal)[k1 - 1])

        n0 = len(s_ben)
        k0 = math.ceil((n0 + 1) * (1.0 - alpha_fp))
        q0 = 1.0 if k0 > n0 else float(np.sort(s_ben)[k0 - 1])

        st = scores[test_idx]
        in_1[test_idx] = (1.0 - st) <= q1
        in_0[test_idx] = st <= q0

    # Triage rule: LOW_RISK_MONITOR iff in_0 and not in_1; HIGH_RISK iff in_1 and not in_0; ABSTAIN iff both (or neither)
    low_risk = in_0 & (~in_1)
    high_risk = in_1 & (~in_0)
    empty_sets = (~in_0) & (~in_1)
    abstain = ~(low_risk | high_risk)
    referred = ~low_risk  # high_risk OR abstain

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        ym = y[mask]
        rm = referred[mask]
        am = abstain[mask]
        n_sub = int(mask.sum())
        n_pos = int((ym == 1).sum())
        n_neg = int((ym == 0).sum())
        tp = int((rm & (ym == 1)).sum())
        fn = int(((~rm) & (ym == 1)).sum())
        tn = int(((~rm) & (ym == 0)).sum())
        return {
            "n": n_sub,
            "n_mal": n_pos,
            "n_ben": n_neg,
            "sens": float(tp / n_pos) if n_pos else float("nan"),
            "fn": fn,
            "spec": float(tn / n_neg) if n_neg else float("nan"),
            "tn": tn,
            "abst": float(am.mean()) if n_sub else float("nan"),
            "n_empty": int(empty_sets[mask].sum()),
            "ref_burden": float(rm.mean()) if n_sub else float("nan"),
        }

    out = {
        "n_unique_scores": int(len(np.unique(np.round(scores, 8)))),
        "n_empty_total": int(empty_sets.sum()),
        "overall": _summarize(np.ones(n, dtype=bool)),
    }
    for k, m in subgroups.items():
        out[k] = _summarize(m)
    return out


def split_conformal_5fold_smoothed(
    scores: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    n_seeds: int = 20,
) -> dict[str, float]:
    """Vovk (2005) smoothed (randomized tie-breaking) 5-fold split-conformal comparator on tied scores."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    pids = np.asarray(pids, dtype=str)
    n = len(y)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(np.zeros(n), y, groups=pids))
    sens_l, spec_l, abst_l = [], [], []
    for sd in range(n_seeds):
        rng = np.random.default_rng(700 + sd)
        in_1 = np.zeros(n, dtype=bool)
        in_0 = np.zeros(n, dtype=bool)
        for cal_idx, test_idx in splits:
            sc_c, yc = scores[cal_idx], y[cal_idx]
            sm = 1.0 - sc_c[yc == 1]
            sb = sc_c[yc == 0]
            st = scores[test_idx]
            u1 = rng.random(len(test_idx))
            gt1 = (sm[None, :] > (1.0 - st)[:, None]).sum(axis=1)
            eq1 = (sm[None, :] == (1.0 - st)[:, None]).sum(axis=1)
            p1 = (gt1 + u1 * (eq1 + 1.0)) / (len(sm) + 1.0)
            in_1[test_idx] = p1 > alpha_fn

            u0 = rng.random(len(test_idx))
            gt0 = (sb[None, :] > st[:, None]).sum(axis=1)
            eq0 = (sb[None, :] == st[:, None]).sum(axis=1)
            p0 = (gt0 + u0 * (eq0 + 1.0)) / (len(sb) + 1.0)
            in_0[test_idx] = p0 > alpha_fp
        low = in_0 & (~in_1)
        high = in_1 & (~in_0)
        abst = ~(low | high)
        ref = ~low
        sens_l.append(float((ref & (y == 1)).sum() / max(1, (y == 1).sum())))
        spec_l.append(float(((~ref) & (y == 0)).sum() / max(1, (y == 0).sum())))
        abst_l.append(float(abst.mean()))
    return {
        "sens_mean": float(np.mean(sens_l)),
        "sens_sd": float(np.std(sens_l, ddof=1)),
        "spec_mean": float(np.mean(spec_l)),
        "spec_sd": float(np.std(spec_l, ddof=1)),
        "abst_mean": float(np.mean(abst_l)),
        "abst_sd": float(np.std(abst_l, ddof=1)),
    }


def split_conformal_tierA_to_tierB(
    scores: np.ndarray,
    y: np.ndarray,
    is_tier_a: np.ndarray,
    is_tier_b: np.ndarray,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
) -> dict[str, Any]:
    """Strict external split-conformal transfer: calibrate ONLY on Tier-A (n=197), evaluate ONLY on Tier-B (n=303)."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    s_cal, y_cal = scores[is_tier_a], y[is_tier_a]
    s_mal = 1.0 - s_cal[y_cal == 1]
    s_ben = s_cal[y_cal == 0]
    k1 = math.ceil((len(s_mal) + 1) * (1.0 - alpha_fn))
    q1 = 1.0 if k1 > len(s_mal) else float(np.sort(s_mal)[k1 - 1])
    k0 = math.ceil((len(s_ben) + 1) * (1.0 - alpha_fp))
    q0 = 1.0 if k0 > len(s_ben) else float(np.sort(s_ben)[k0 - 1])

    st = scores[is_tier_b]
    yt = y[is_tier_b]
    in_1 = (1.0 - st) <= q1
    in_0 = st <= q0
    low = in_0 & (~in_1)
    high = in_1 & (~in_0)
    abst = ~(low | high)
    ref = ~low
    tp = int((ref & (yt == 1)).sum())
    fn = int(((~ref) & (yt == 1)).sum())
    tn = int(((~ref) & (yt == 0)).sum())
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    return {
        "n_cal_tier_a": int(is_tier_a.sum()),
        "n_test_tier_b": int(is_tier_b.sum()),
        "sens": float(tp / max(1, n_pos)),
        "fn": fn,
        "spec": float(tn / max(1, n_neg)),
        "tn": tn,
        "abst": float(abst.mean()),
        "ref_burden": float(ref.mean()),
    }


def _eval_model_subgroups(
    scores: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    subgroups: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    all_masks = {"overall": np.ones(len(y), dtype=bool), **subgroups}
    for k, m in all_masks.items():
        auc, lo, hi = cluster_boot_ci(y[m], scores[m], pids[m], metric="auroc", n_boot=2000, seed=seed)
        ap = float(average_precision_score(y[m], scores[m])) if len(np.unique(y[m])) == 2 else float("nan")
        res[k] = {
            "n": int(m.sum()),
            "n_mal": int((y[m] == 1).sum()),
            "auroc": auc,
            "auroc_ci": [lo, hi],
            "auprc": ap,
        }
    return res


def main() -> int:
    print("Loading canonical VLM-500 pool, master_index_clean_eval, head_11 predictions, and Phase 2 parquets...", flush=True)
    pool = pd.read_parquet(PROC / "vlm500_pool.parquet").copy()
    mi = pd.read_parquet(PROC / "master_index_clean_eval.parquet")[
        ["lesion_uid", "dx_11class", "malignancy_binary"]
    ].rename(columns={"dx_11class": "dx_11_mi", "malignancy_binary": "y_mi"})
    pool = pool.merge(mi, on="lesion_uid", how="left")
    assert (pool["malignancy_binary"].to_numpy(int) == pool["y_mi"].to_numpy(int)).all(), "Label mismatch vs clean_eval!"

    h11 = pd.read_parquet(PROC / "predictions_head11_all.parquet")
    pool = pool.merge(
        h11[[
            "lesion_uid", "p_mal", "p_mal_bin_dermfm_zero", "p_mal_bin_dermlip_panderm",
            "p_mal_bin_dinov2_vitb14", "p_mal11_ak1", "p_mal11_ak0",
            "r_rho1_ak1", "r_rho3_ak1", "r_rho10_ak1", "l_mel_eq", "y_ak1", "y_ak0",
        ]],
        on="lesion_uid",
        how="left",
        suffixes=("", "_h11"),
    )

    # Endpoints on VLM-500: native, harmonized AK=1, harmonized AK=0 (invasive only)
    y_native = pool["malignancy_binary"].to_numpy(int)
    y_ak1 = pool["y_ak1"].to_numpy(int)
    y_ak0 = pool["y_ak0"].to_numpy(int)
    is_ak = (y_ak1 != y_ak0)
    pids = pool["patient_uid"].astype(str).to_numpy()
    uids = pool["lesion_uid"].astype(str).to_numpy()

    subgroups = {
        "tier_a": pool["source_dataset"].isin(TIER_A_DS).to_numpy(),
        "tier_b": pool["source_dataset"].isin(TIER_B_DS).to_numpy(),
        "fst_i_iii": (pool["fst_stratum"] == "FST_I_III").to_numpy(),
        "fst_iv_vi": (pool["fst_stratum"] == "FST_IV_VI").to_numpy(),
        "acral": (pool["anatomical_domain"] == "ACRAL_GLABROUS").to_numpy(),
        "paired": (pool["modality"] == "paired").to_numpy(),
        "clinical_only": (pool["modality"] == "clinical").to_numpy(),
        "dermoscopic_only": (pool["modality"] == "dermoscopic").to_numpy(),
    }

    # Load all 5 Phase 2 parquets
    df_zs = pd.read_parquet(P2_DIR / "vlm500_natcomm_zeroshot_encoders.parquet")
    df_2a = pd.read_parquet(P2_DIR / "vlm500_natcomm_construct_bf16.parquet")
    df_2b = pd.read_parquet(P2_DIR / "vlm500_natcomm_dualview139_bf16.parquet")
    df_2c = pd.read_parquet(P2_DIR / "vlm500_natcomm_cot500_bf16.parquet")
    df_lora = pd.read_parquet(P2_DIR / "vlm500_natcomm_lora_medgemma4b.parquet")
    lora_meta = json.loads((P2_DIR / "vlm500_natcomm_lora_medgemma4b_summary.json").read_text())

    def _align(df: pd.DataFrame, tag: str, col: str, target_uids: np.ndarray = uids) -> np.ndarray:
        sub = df[df["model_tag"] == tag].set_index("lesion_uid")
        return sub.loc[target_uids, col].to_numpy(float)

    results: dict[str, Any] = {
        "pool_meta": {
            "n_total": int(len(pool)),
            "n_mal_native": int(y_native.sum()),
            "n_mal_ak1": int(y_ak1.sum()),
            "n_mal_ak0": int(y_ak0.sum()),
            "n_ak_rows": int(is_ak.sum()),
            "subgroups_n": {k: {"n": int(m.sum()), "n_mal": int(y_native[m].sum())} for k, m in subgroups.items()},
        },
        "zeroshot_encoders_2d": {},
        "construct_alignment_2a": {},
        "dual_view_139_2b": {},
        "cot_500_2c": {},
        "lora_medgemma4b_run2": {},
        "encoder_baselines_vlm500": {},
        "paired_hypothesis_tests": {},
        "abstention_complementarity_phase2": {},
    }

    # ==========================================================================
    # 1. Encoder Baselines on VLM-500 (Tier-A LoRA & Head-11) + Zero-Shot (2D)
    # ==========================================================================
    print("1/6 Evaluating Tier-A LoRA encoders & Zero-Shot encoders (2D) on VLM-500...", flush=True)
    eq_df = pd.read_parquet(PROC / "predictions_equal_logit_m749.parquet")[["lesion_uid", "p_mal"]].rename(columns={"p_mal": "p_eq_canonical"})
    ens_df = pd.read_parquet(PROC / "predictions_ensemble.parquet")[["lesion_uid", "p_mal"]].rename(columns={"p_mal": "p_stack_true"})
    pool = pool.merge(eq_df, on="lesion_uid", how="left").merge(ens_df, on="lesion_uid", how="left")
    p_eq = pool["p_eq_canonical"].to_numpy(float)
    p_dfm = np.clip(pool["p_mal_bin_dermfm_zero"].to_numpy(float), 1e-6, 1.0 - 1e-6)
    p_dlp = np.clip(pool["p_mal_bin_dermlip_panderm"].to_numpy(float), 1e-6, 1.0 - 1e-6)
    p_dn2 = np.clip(pool["p_mal_bin_dinov2_vitb14"].to_numpy(float), 1e-6, 1.0 - 1e-6)
    enc_map = {
        "equal_logit_primary": p_eq,
        "val_logistic_stack": pool["p_stack_true"].to_numpy(float),
        "head11_rho1": pool["r_rho1_ak1"].to_numpy(float),
        "head11_rho10": pool["r_rho10_ak1"].to_numpy(float),
        "dermfm_zero_lora": p_dfm,
        "dermlip_panderm_lora": p_dlp,
        "dinov2_vitb14_lora": p_dn2,
    }
    for ename, sc in enc_map.items():
        results["encoder_baselines_vlm500"][ename] = {
            "native": _eval_model_subgroups(sc, y_native, pids, subgroups),
            "ak1_overall_auroc": float(roc_auc_score(y_ak1, sc)),
            "ak0_overall_auroc": float(roc_auc_score(y_ak0, sc)),
            "ak0_tier_b_auroc": float(roc_auc_score(y_ak0[subgroups["tier_b"]], sc[subgroups["tier_b"]])),
            "split_conformal_5fold": split_conformal_5fold(sc, y_native, pids, subgroups),
        }

    zs_scores: dict[str, np.ndarray] = {}
    for tag in sorted(df_zs["model_tag"].unique()):
        sc = _align(df_zs, tag, "p_zeroshot_mal")
        zs_scores[tag] = sc
        results["zeroshot_encoders_2d"][tag] = {
            "native": _eval_model_subgroups(sc, y_native, pids, subgroups),
            "ak1_overall_auroc": float(roc_auc_score(y_ak1, sc)),
            "ak0_overall_auroc": float(roc_auc_score(y_ak0, sc)),
            "ak0_tier_b_auroc": float(roc_auc_score(y_ak0[subgroups["tier_b"]], sc[subgroups["tier_b"]])),
            "split_conformal_5fold": split_conformal_5fold(sc, y_native, pids, subgroups),
        }

    # ==========================================================================
    # 2. Construct-Alignment Audit (2A: 6 models x 4 prompts + verbal JSON)
    # ==========================================================================
    print("2/6 Evaluating 6-Model 3-Family 4-Prompt Construct Audit (2A)...", flush=True)
    vlm_tags = [
        "qwen2_5_vl_3b_instruct",
        "qwen2_5_vl_7b",
        "qwen2_5_vl_32b",
        "medgemma_4b_it",
        "medgemma_27b_it",
        "llama_3_2_11b_vision",
    ]
    p1_vs_p3_delong_ps = []
    p1_vs_p3_boot_ps = []
    p1_scores: dict[str, np.ndarray] = {}
    p3_scores: dict[str, np.ndarray] = {}

    for tag in vlm_tags:
        sub = df_2a[df_2a["model_tag"] == tag].set_index("lesion_uid").loc[uids]
        entry: dict[str, Any] = {
            "model_id": str(sub["model_id"].iloc[0]),
            "model_dtype": str(sub["model_dtype"].iloc[0]),
            "prompts": {},
        }
        for pkey in ("P1_mal_aligned", "P2_mal_concise", "P3_biopsy_orig", "P4_mal_abcde"):
            sc = sub[f"p_{pkey}"].to_numpy(float)
            lpy = sub[f"logp_yes_{pkey}"].to_numpy(float)
            lpn = sub[f"logp_no_{pkey}"].to_numpy(float)
            mass = sub[f"mass_{pkey}"].to_numpy(float)
            lo_diff = lpy - lpn
            p_entry: dict[str, Any] = {
                "native": _eval_model_subgroups(sc, y_native, pids, subgroups),
                "ak1_overall_auroc": float(roc_auc_score(y_ak1, sc)),
                "ak0_overall_auroc": float(roc_auc_score(y_ak0, sc)),
                "ak0_tier_b_auroc": float(roc_auc_score(y_ak0[subgroups["tier_b"]], sc[subgroups["tier_b"]])),
                "median_yes_no_mass": float(np.median(mass)),
                "iqr_yes_no_mass": [float(np.percentile(mass, 25)), float(np.percentile(mass, 75))],
                "mean_abs_logit": float(np.mean(np.abs(lo_diff))),
                "frac_logit_gt_6": float(np.mean(np.abs(lo_diff) > 6.0)),
                "frac_p_gt_095": float(np.mean(sc > 0.95)),
            }
            p_entry["split_conformal_5fold"] = split_conformal_5fold(sc, y_native, pids, subgroups)
            entry["prompts"][pkey] = p_entry

        # Construct-aligned verbalized JSON
        sc_v = sub["p_verbal_mal"].to_numpy(float)
        entry["verbalized_mal_json"] = {
            "native_json_ok_rate": float(sub["native_json_ok"].mean()),
            "parse_ok_rate": float(sub["parse_ok"].mean()),
            "n_unique_scores": int(len(np.unique(np.round(sc_v, 6)))),
            "native": _eval_model_subgroups(sc_v, y_native, pids, subgroups),
            "split_conformal_5fold": split_conformal_5fold(sc_v, y_native, pids, subgroups),
            "split_conformal_5fold_smoothed": split_conformal_5fold_smoothed(sc_v, y_native, pids),
        }

        # Paired P1 vs P3 test
        s_p1 = sub["p_P1_mal_aligned"].to_numpy(float)
        s_p3 = sub["p_P3_biopsy_orig"].to_numpy(float)
        p1_scores[tag] = s_p1
        p3_scores[tag] = s_p3
        dp = paired_delong_p(y_native, s_p1, s_p3)
        dlt, blo, bhi, bp = paired_cluster_boot_p(y_native, s_p1, s_p3, pids)
        dlt_tb, blo_tb, bhi_tb, bp_tb = paired_cluster_boot_p(
            y_native[subgroups["tier_b"]], s_p1[subgroups["tier_b"]], s_p3[subgroups["tier_b"]], pids[subgroups["tier_b"]]
        )
        dp_tb = paired_delong_p(y_native[subgroups["tier_b"]], s_p1[subgroups["tier_b"]], s_p3[subgroups["tier_b"]])
        entry["p1_vs_p3_overall"] = {
            "delta_auroc": dlt, "boot_ci": [blo, bhi], "delong_p": dp, "boot_p": bp,
        }
        entry["p1_vs_p3_tier_b"] = {
            "delta_auroc": dlt_tb, "boot_ci": [blo_tb, bhi_tb], "delong_p": dp_tb, "boot_p": bp_tb,
        }
        p1_vs_p3_delong_ps.append(dp)
        p1_vs_p3_boot_ps.append(bp)
        results["construct_alignment_2a"][tag] = entry

    adj_dp = holm_adjust(p1_vs_p3_delong_ps)
    adj_bp = holm_adjust(p1_vs_p3_boot_ps)
    for i, tag in enumerate(vlm_tags):
        results["construct_alignment_2a"][tag]["p1_vs_p3_overall"]["delong_holm_p"] = adj_dp[i]
        results["construct_alignment_2a"][tag]["p1_vs_p3_overall"]["boot_holm_p"] = adj_bp[i]

    # ==========================================================================
    # 3. Flagship Dual-View Paired-139 Audit (2B)
    # ==========================================================================
    print("3/6 Evaluating Flagship Dual-View Paired-139 (2B)...", flush=True)
    p139 = pool[pool["modality"] == "paired"].reset_index(drop=True)
    u139 = p139["lesion_uid"].astype(str).to_numpy()
    y139 = p139["malignancy_binary"].to_numpy(int)
    pid139 = p139["patient_uid"].astype(str).to_numpy()
    tb139 = p139["source_dataset"].isin(TIER_B_DS).to_numpy()
    ta139 = p139["source_dataset"].isin(TIER_A_DS).to_numpy()

    dv_base_tags = ["medgemma_4b_it", "medgemma_27b_it", "qwen2_5_vl_7b", "qwen2_5_vl_32b"]
    dv_p1_ps, dv_p3_ps = [], []
    for base_tag in dv_base_tags:
        dv_tag = f"{base_tag}_dualview"
        sub_dv = df_2b[df_2b["model_tag"] == dv_tag].set_index("lesion_uid").loc[u139]
        sub_sv = df_2a[df_2a["model_tag"] == base_tag].set_index("lesion_uid").loc[u139]
        rec: dict[str, Any] = {"n": int(len(u139)), "n_tier_a": int(ta139.sum()), "n_tier_b": int(tb139.sum())}
        for pkey in ("P1_mal_aligned", "P3_biopsy_orig"):
            s_dv = sub_dv[f"p_{pkey}"].to_numpy(float)
            s_sv = sub_sv[f"p_{pkey}"].to_numpy(float)
            auc_sv, slo, shi = cluster_boot_ci(y139, s_sv, pid139)
            auc_dv, dlo, dhi = cluster_boot_ci(y139, s_dv, pid139)
            dlt, blo, bhi, bp = paired_cluster_boot_p(y139, s_dv, s_sv, pid139)
            dp = paired_delong_p(y139, s_dv, s_sv)
            rec[pkey] = {
                "single_auroc": auc_sv, "single_ci": [slo, shi],
                "dual_auroc": auc_dv, "dual_ci": [dlo, dhi],
                "delta_dual_minus_single": dlt, "boot_ci": [blo, bhi],
                "delong_p": dp, "boot_p": bp,
                "tier_a_single": float(roc_auc_score(y139[ta139], s_sv[ta139])),
                "tier_a_dual": float(roc_auc_score(y139[ta139], s_dv[ta139])),
                "tier_b_single": float(roc_auc_score(y139[tb139], s_sv[tb139])),
                "tier_b_dual": float(roc_auc_score(y139[tb139], s_dv[tb139])),
                "tier_b_delong_p": paired_delong_p(y139[tb139], s_dv[tb139], s_sv[tb139]),
            }
            if pkey == "P1_mal_aligned":
                dv_p1_ps.append(dp)
            else:
                dv_p3_ps.append(dp)
        results["dual_view_139_2b"][base_tag] = rec

    adj_dv1 = holm_adjust(dv_p1_ps)
    adj_dv3 = holm_adjust(dv_p3_ps)
    for i, base_tag in enumerate(dv_base_tags):
        results["dual_view_139_2b"][base_tag]["P1_mal_aligned"]["delong_holm_p"] = adj_dv1[i]
        results["dual_view_139_2b"][base_tag]["P3_biopsy_orig"]["delong_holm_p"] = adj_dv3[i]

    # ==========================================================================
    # 4. Controlled Test-Time CoT Audit (2C, N=500)
    # ==========================================================================
    print("4/6 Evaluating Controlled Test-Time CoT (2C, N=500)...", flush=True)
    cot_ps, cot_tb_ps = [], []
    cot_scores: dict[str, np.ndarray] = {}
    for base_tag in dv_base_tags:
        ctag = f"{base_tag}_cot"
        sub_c = df_2c[df_2c["model_tag"] == ctag].set_index("lesion_uid").loc[uids]
        s_cot = sub_c["p_cot_P1"].to_numpy(float)
        cot_scores[ctag] = s_cot
        s_dir = p1_scores[base_tag]
        lo_cot = sub_c["logp_yes_cot_P1"].to_numpy(float) - sub_c["logp_no_cot_P1"].to_numpy(float)
        dlt, blo, bhi, bp = paired_cluster_boot_p(y_native, s_cot, s_dir, pids)
        dp = paired_delong_p(y_native, s_cot, s_dir)
        dlt_tb, blo_tb, bhi_tb, bp_tb = paired_cluster_boot_p(
            y_native[subgroups["tier_b"]], s_cot[subgroups["tier_b"]], s_dir[subgroups["tier_b"]], pids[subgroups["tier_b"]]
        )
        dp_tb = paired_delong_p(y_native[subgroups["tier_b"]], s_cot[subgroups["tier_b"]], s_dir[subgroups["tier_b"]])
        cot_ps.append(dp)
        cot_tb_ps.append(dp_tb)
        results["cot_500_2c"][base_tag] = {
            "native": _eval_model_subgroups(s_cot, y_native, pids, subgroups),
            "split_conformal_5fold": split_conformal_5fold(s_cot, y_native, pids, subgroups),
            "mean_cot_tokens": float(sub_c["cot_tokens"].mean()),
            "median_yes_no_mass": float(sub_c["mass_cot_P1"].median()),
            "mean_abs_logit": float(np.mean(np.abs(lo_cot))),
            "frac_logit_gt_6": float(np.mean(np.abs(lo_cot) > 6.0)),
            "delta_cot_vs_direct_overall": {"delta": dlt, "boot_ci": [blo, bhi], "delong_p": dp, "boot_p": bp},
            "delta_cot_vs_direct_tier_b": {"delta": dlt_tb, "boot_ci": [blo_tb, bhi_tb], "delong_p": dp_tb, "boot_p": bp_tb},
        }
    adj_c = holm_adjust(cot_ps)
    adj_ctb = holm_adjust(cot_tb_ps)
    for i, base_tag in enumerate(dv_base_tags):
        results["cot_500_2c"][base_tag]["delta_cot_vs_direct_overall"]["delong_holm_p"] = adj_c[i]
        results["cot_500_2c"][base_tag]["delta_cot_vs_direct_tier_b"]["delong_holm_p"] = adj_ctb[i]

    # ==========================================================================
    # 5. Matched-Budget Tier-A LoRA MedGemma-4B-IT (Run 2, 0% Tier-B Leakage)
    # ==========================================================================
    print("5/6 Evaluating Tier-A LoRA MedGemma-4B-IT (Run 2)...", flush=True)
    sub_l = df_lora.set_index("lesion_uid").loc[uids]
    s_lora = sub_l["p_P1_cal"].to_numpy(float)
    s_lora_raw = sub_l["p_P1_raw"].to_numpy(float)
    s_mg4_zs = p1_scores["medgemma_4b_it"]
    s_eq_prim = enc_map["equal_logit_primary"]
    s_stack = enc_map["val_logistic_stack"]
    s_h11 = enc_map["head11_rho1"]

    lora_vs_zs = {}
    lora_vs_eq = {}
    for k, m in {"overall": np.ones(len(y_native), dtype=bool), **subgroups}.items():
        d_z, zlo, zhi, zp = paired_cluster_boot_p(y_native[m], s_lora[m], s_mg4_zs[m], pids[m])
        lora_vs_zs[k] = {"delta": d_z, "boot_ci": [zlo, zhi], "delong_p": paired_delong_p(y_native[m], s_lora[m], s_mg4_zs[m]), "boot_p": zp}
        d_s, slo, shi, sp = paired_cluster_boot_p(y_native[m], s_lora[m], s_eq_prim[m], pids[m])
        lora_vs_eq[k] = {"delta": d_s, "boot_ci": [slo, shi], "delong_p": paired_delong_p(y_native[m], s_lora[m], s_eq_prim[m]), "boot_p": sp}

    results["lora_medgemma4b_run2"] = {
        "train_meta": lora_meta,
        "native": _eval_model_subgroups(s_lora, y_native, pids, subgroups),
        "raw_overall_auroc": float(roc_auc_score(y_native, s_lora_raw)),
        "ak1_overall_auroc": float(roc_auc_score(y_ak1, s_lora)),
        "ak0_overall_auroc": float(roc_auc_score(y_ak0, s_lora)),
        "ak0_tier_b_auroc": float(roc_auc_score(y_ak0[subgroups["tier_b"]], s_lora[subgroups["tier_b"]])),
        "split_conformal_5fold": split_conformal_5fold(s_lora, y_native, pids, subgroups),
        "vs_zeroshot_medgemma4b_P1": lora_vs_zs,
        "vs_equal_logit_primary": lora_vs_eq,
    }

    # Key cross-family paired hypothesis tests (P1 + Best-Prompt P2/P4 parity!)
    s_zs_dl = zs_scores["dermlip_panderm_zeroshot"]
    s_mg27 = p1_scores["medgemma_27b_it"]
    s_q32 = p1_scores["qwen2_5_vl_32b"]
    s_ll11 = p1_scores["llama_3_2_11b_vision"]
    s_q3_p2 = df_2a[df_2a["model_tag"] == "qwen2_5_vl_3b_instruct"].set_index("lesion_uid").loc[uids, "p_P2_mal_concise"].to_numpy(float)
    s_mg27_p2 = df_2a[df_2a["model_tag"] == "medgemma_27b_it"].set_index("lesion_uid").loc[uids, "p_P2_mal_concise"].to_numpy(float)
    s_q3_p4 = df_2a[df_2a["model_tag"] == "qwen2_5_vl_3b_instruct"].set_index("lesion_uid").loc[uids, "p_P4_mal_abcde"].to_numpy(float)
    pair_specs = [
        ("zs_dermlip_vs_zs_medgemma27b_P1_overall", np.ones(len(y_native), dtype=bool), s_zs_dl, s_mg27),
        ("zs_dermlip_vs_zs_medgemma27b_P1_tier_b", subgroups["tier_b"], s_zs_dl, s_mg27),
        ("zs_dermlip_vs_zs_medgemma27b_P1_fst_iv_vi", subgroups["fst_iv_vi"], s_zs_dl, s_mg27),
        ("zs_dermlip_vs_zs_qwen32b_P1_overall", np.ones(len(y_native), dtype=bool), s_zs_dl, s_q32),
        ("zs_dermlip_vs_lora_medgemma4b_fst_iv_vi", subgroups["fst_iv_vi"], s_zs_dl, s_lora),
        ("eq_primary_vs_zs_medgemma27b_P1_overall", np.ones(len(y_native), dtype=bool), s_eq_prim, s_mg27),
        ("eq_primary_vs_zs_medgemma27b_P1_tier_b", subgroups["tier_b"], s_eq_prim, s_mg27),
        ("head11_rho1_vs_zs_medgemma27b_P1_overall", np.ones(len(y_native), dtype=bool), s_h11, s_mg27),
        ("head11_rho1_vs_zs_medgemma27b_P1_tier_b", subgroups["tier_b"], s_h11, s_mg27),
        ("head11_rho1_vs_lora_medgemma4b_overall", np.ones(len(y_native), dtype=bool), s_h11, s_lora),
        ("head11_rho1_vs_lora_medgemma4b_tier_b", subgroups["tier_b"], s_h11, s_lora),
        ("medgemma27b_vs_medgemma4b_P1_overall", np.ones(len(y_native), dtype=bool), s_mg27, s_mg4_zs),
        ("qwen32b_vs_qwen3b_P1_overall", np.ones(len(y_native), dtype=bool), s_q32, p1_scores["qwen2_5_vl_3b_instruct"]),
        ("qwen32b_vs_qwen7b_P1_overall", np.ones(len(y_native), dtype=bool), s_q32, p1_scores["qwen2_5_vl_7b"]),
        ("medgemma27b_vs_llama11b_P1_overall", np.ones(len(y_native), dtype=bool), s_mg27, s_ll11),
    ]
    raw_dps, raw_bps = [], []
    for name, m, sa, sb in pair_specs:
        dlt, blo, bhi, bp = paired_cluster_boot_p(y_native[m], sa[m], sb[m], pids[m])
        dp = paired_delong_p(y_native[m], sa[m], sb[m])
        raw_dps.append(dp)
        raw_bps.append(bp)
        results["paired_hypothesis_tests"][name] = {
            "delta": dlt, "boot_ci": [blo, bhi], "delong_p": dp, "boot_p": bp,
        }
    for (name, *_), hp, bhp in zip(pair_specs, holm_adjust(raw_dps), holm_adjust(raw_bps)):
        results["paired_hypothesis_tests"][name]["delong_holm_p"] = hp
        results["paired_hypothesis_tests"][name]["boot_holm_p"] = bhp

    best_specs = [
        ("zs_dermlip_vs_qwen3b_P2_overall", np.ones(len(y_native), dtype=bool), s_zs_dl, s_q3_p2),
        ("zs_dermlip_vs_mg27b_P2_overall", np.ones(len(y_native), dtype=bool), s_zs_dl, s_mg27_p2),
        ("zs_dermlip_vs_qwen3b_P4_fst_iv_vi", subgroups["fst_iv_vi"], s_zs_dl, s_q3_p4),
        ("head11_rho1_vs_qwen3b_P2_overall", np.ones(len(y_native), dtype=bool), s_h11, s_q3_p2),
        ("head11_rho1_vs_mg27b_P2_overall", np.ones(len(y_native), dtype=bool), s_h11, s_mg27_p2),
    ]
    b_dps, b_bps = [], []
    best_out = {}
    for name, m, sa, sb in best_specs:
        dlt, blo, bhi, bp = paired_cluster_boot_p(y_native[m], sa[m], sb[m], pids[m])
        dp = paired_delong_p(y_native[m], sa[m], sb[m])
        b_dps.append(dp)
        b_bps.append(bp)
        best_out[name] = {"delta": dlt, "boot_ci": [blo, bhi], "delong_p": dp, "boot_p": bp}
    for (name, *_), hp, bhp in zip(best_specs, holm_adjust(b_dps), holm_adjust(b_bps)):
        best_out[name]["delong_holm_p"] = hp
        best_out[name]["boot_holm_p"] = bhp
    results["paired_hypothesis_tests_best_prompt"] = best_out

    # ==========================================================================
    # 6. Updated Conformal-Abstention Complementarity (Phase 2 Models Inside Encoder Abstention Zone)
    # ==========================================================================
    print("6/6 Running Phase 2 Conformal-Abstention Complementarity & Audits...", flush=True)
    # Strict Tier-A -> Tier-B external conformal transfer (zero Tier-A/Tier-B mixing!)
    strict_ta_tb: dict[str, Any] = {}
    all_t3_scores = {
        "dermlip_panderm_zeroshot": s_zs_dl,
        "dermfm_zero_zeroshot": zs_scores["dermfm_zero_zeroshot"],
        **{f"{t}_P1": p1_scores[t] for t in vlm_tags},
        "medgemma_4b_tierA_lora": s_lora,
        "dermfm_zero_lora": enc_map["dermfm_zero_lora"],
        "dermlip_panderm_lora": enc_map["dermlip_panderm_lora"],
        "dinov2_vitb14_lora": enc_map["dinov2_vitb14_lora"],
        "equal_logit_primary": s_eq_prim,
        "head11_rho1": s_h11,
    }
    for mname, msc in all_t3_scores.items():
        strict_ta_tb[mname] = split_conformal_tierA_to_tierB(msc, y_native, subgroups["tier_a"], subgroups["tier_b"])
    results["strict_tierA_to_tierB_conformal"] = strict_ta_tb

    # Post-Cutoff 2025 Pretraining Contamination Audit (DDI 2022 vs Post-Cutoff DDI-2 2025 + MRA-MIDAS 2025)
    ds_arr = pool["source_dataset"].astype(str).to_numpy()
    m_ddi_f4 = (ds_arr == "ddi") & subgroups["fst_iv_vi"]
    m_post_f4 = np.isin(ds_arr, ["ddi2", "mra_midas"]) & subgroups["fst_iv_vi"]
    m_ddi_tb = (ds_arr == "ddi") & subgroups["tier_b"]
    m_post_tb = np.isin(ds_arr, ["ddi2", "mra_midas"]) & subgroups["tier_b"]
    contam_models = {
        "dermlip_panderm_zeroshot": s_zs_dl,
        "dermfm_zero_zeroshot": zs_scores["dermfm_zero_zeroshot"],
        "medgemma_27b_P1": s_mg27,
        "medgemma_27b_P2": s_mg27_p2,
        "qwen3b_P2": s_q3_p2,
        "qwen3b_P4": s_q3_p4,
        "medgemma_4b_tierA_lora": s_lora,
        "equal_logit_primary": s_eq_prim,
        "head11_rho1": s_h11,
    }
    contam_out: dict[str, Any] = {
        "counts": {
            "ddi_fst_iv_vi": {"n": int(m_ddi_f4.sum()), "n_mal": int(y_native[m_ddi_f4].sum())},
            "post_2025_fst_iv_vi": {"n": int(m_post_f4.sum()), "n_mal": int(y_native[m_post_f4].sum())},
            "ddi_tier_b": {"n": int(m_ddi_tb.sum()), "n_mal": int(y_native[m_ddi_tb].sum())},
            "post_2025_tier_b": {"n": int(m_post_tb.sum()), "n_mal": int(y_native[m_post_tb].sum())},
        },
        "models": {},
    }
    for mname, msc in contam_models.items():
        contam_out["models"][mname] = {}
        for sk_c, m_c in [
            ("ddi_fst_iv_vi", m_ddi_f4),
            ("post_2025_fst_iv_vi", m_post_f4),
            ("ddi_tier_b", m_ddi_tb),
            ("post_2025_tier_b", m_post_tb),
        ]:
            auc_c, lo_c, hi_c = cluster_boot_ci(y_native[m_c], msc[m_c], pids[m_c], n_boot=2000)
            contam_out["models"][mname][sk_c] = {"auroc": auc_c, "ci": [lo_c, hi_c]}
    results["post_cutoff_2025_contamination_audit"] = contam_out

    # Clean Nested-120 Gemini 2-Test Holm Family (detached from legacy P3 open VLMs)
    study_cache_dir = PROC.parent / "study_cache"
    if (study_cache_dir / "master_pool.json").exists():
        mp120 = json.loads((study_cache_dir / "master_pool.json").read_text())
        n120_uids, n120_y, n120_pids, n120_flash, n120_lite = [], [], [], [], []
        uid_to_eq = dict(zip(uids, s_eq_prim))
        uid_to_y = dict(zip(uids, y_native))
        uid_to_pid = dict(zip(uids, pids))
        for item in mp120:
            cid = item["case_id"]
            luid = str(item["lesion_uid"])
            if luid not in uid_to_eq:
                continue
            f_j = json.loads((study_cache_dir / cid / "ARM2_FRONTIER_VLM.json").read_text())
            l_j = json.loads((study_cache_dir / cid / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").read_text())

            def _vscore(j: dict[str, Any]) -> float:
                conf = float(j.get("confidence_pct", 50.0)) / 100.0
                return conf if bool(j.get("biopsy_recommended", True)) else (1.0 - conf)

            n120_uids.append(luid)
            n120_y.append(int(uid_to_y[luid]))
            n120_pids.append(str(uid_to_pid[luid]))
            n120_flash.append(_vscore(f_j))
            n120_lite.append(_vscore(l_j))
        y120 = np.asarray(n120_y, dtype=int)
        p120 = np.asarray(n120_pids, dtype=str)
        eq120 = np.asarray([uid_to_eq[u] for u in n120_uids], dtype=float)
        fl120 = np.asarray(n120_flash, dtype=float)
        lt120 = np.asarray(n120_lite, dtype=float)
        d_fl, blo_fl, bhi_fl, bp_fl = paired_cluster_boot_p(y120, eq120, fl120, p120)
        dp_fl = paired_delong_p(y120, eq120, fl120)
        d_lt, blo_lt, bhi_lt, bp_lt = paired_cluster_boot_p(y120, eq120, lt120, p120)
        dp_lt = paired_delong_p(y120, eq120, lt120)
        h_dp = holm_adjust([dp_fl, dp_lt])
        h_bp = holm_adjust([bp_fl, bp_lt])
        results["nested120_gemini_clean_audit"] = {
            "n": int(len(y120)),
            "construct": "P3_biopsy_recommended_verbalized",
            "equal_logit_auroc": float(roc_auc_score(y120, eq120)),
            "gemini_35_flash_auroc": float(roc_auc_score(y120, fl120)),
            "gemini_35_flash_lite_auroc": float(roc_auc_score(y120, lt120)),
            "eq_vs_flash": {"delta": d_fl, "delong_p": dp_fl, "delong_holm2_p": h_dp[0], "boot_p": bp_fl, "boot_holm2_p": h_bp[0]},
            "eq_vs_flash_lite": {"delta": d_lt, "delong_p": dp_lt, "delong_holm2_p": h_dp[1], "boot_p": bp_lt, "boot_holm2_p": h_bp[1]},
        }

    # Optional Track 2B MedGemma-4B Resolution (256/448/768) & Modality-Fix Parity auto-ingestion
    res_pq = P2_DIR / "vlm500_medgemma4b_res_mod_parity.parquet"
    if res_pq.exists():
        rdf = pd.read_parquet(res_pq)
        res_out: dict[str, Any] = {"available": True, "conditions": {}, "paired_tests": {}}
        cond_scores: dict[str, np.ndarray] = {}
        all_m = np.ones(len(y_native), dtype=bool)
        for cname, g in rdf.groupby("condition"):
            sc = g.set_index("lesion_uid").loc[uids, "p_mal"].to_numpy(float)
            cond_scores[str(cname)] = sc
            res_out["conditions"][str(cname)] = {
                "native": _eval_model_subgroups(sc, y_native, pids, subgroups),
                "paired139_auroc": float(roc_auc_score(y_native[subgroups["paired"]], sc[subgroups["paired"]])),
                "split_conformal_5fold": split_conformal_5fold(sc, y_native, pids, subgroups),
                "strict_tierA_to_tierB": split_conformal_tierA_to_tierB(sc, y_native, subgroups["tier_a"], subgroups["tier_b"]),
            }
        # Paired tests for resolution & modality-string controls
        p_specs = []
        if "lora_mg4_448_fixedmod" in cond_scores:
            p_specs.extend([
                ("lora_448_fixedmod_vs_orig448_overall", cond_scores["lora_mg4_448_fixedmod"], s_lora, all_m),
                ("lora_448_fixedmod_vs_orig448_tier_b", cond_scores["lora_mg4_448_fixedmod"], s_lora, subgroups["tier_b"]),
                ("head11_rho1_vs_lora_448_fixedmod_overall", s_h11, cond_scores["lora_mg4_448_fixedmod"], all_m),
                ("head11_rho1_vs_lora_448_fixedmod_tier_b", s_h11, cond_scores["lora_mg4_448_fixedmod"], subgroups["tier_b"]),
                ("zs_dermlip_vs_lora_448_fixedmod_fst_iv_vi", s_zs_dl, cond_scores["lora_mg4_448_fixedmod"], subgroups["fst_iv_vi"]),
            ])
        if "lora_mg4_256" in cond_scores:
            p_specs.append(("lora_256_vs_orig448_overall", cond_scores["lora_mg4_256"], s_lora, all_m))
        if "zs_mg4_768_fixedmod" in cond_scores:
            p_specs.append(("zs_768_fixedmod_vs_orig768_overall", cond_scores["zs_mg4_768_fixedmod"], s_mg4_zs, all_m))
            p_specs.append(("zs_768_fixedmod_vs_orig768_paired139", cond_scores["zs_mg4_768_fixedmod"], s_mg4_zs, subgroups["paired"]))
        for k_t, sa, sb, m_t in p_specs:
            ym, pm = y_native[m_t], pids[m_t]
            a_m, b_m = sa[m_t], sb[m_t]
            _, _, _, bp = paired_cluster_boot_p(ym, a_m, b_m, pm, n_boot=2000, seed=42)
            res_out["paired_tests"][k_t] = {
                "auc_a": float(roc_auc_score(ym, a_m)),
                "auc_b": float(roc_auc_score(ym, b_m)),
                "delta": float(roc_auc_score(ym, a_m) - roc_auc_score(ym, b_m)),
                "delong_p": float(paired_delong_p(ym, a_m, b_m)),
                "boot_p": float(bp),
            }
        results["medgemma4b_res_mod_parity_2b"] = res_out
    else:
        results["medgemma4b_res_mod_parity_2b"] = {"available": False}

    # Identify exact abstention zone on VLM-500 under 5-fold split-conformal (alpha_fn=0.05, alpha_fp=0.15)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for enc_name, enc_sc in [("head11_rho10", enc_map["head11_rho10"]), ("equal_logit_primary", s_eq_prim)]:
        in1 = np.zeros(len(y_native), dtype=bool)
        in0 = np.zeros(len(y_native), dtype=bool)
        for ci, ti in sgkf.split(np.zeros(len(y_native)), y_native, groups=pids):
            sm = 1.0 - enc_sc[ci][y_native[ci] == 1]
            sb = enc_sc[ci][y_native[ci] == 0]
            k1 = math.ceil((len(sm) + 1) * 0.95)
            q1 = 1.0 if k1 > len(sm) else float(np.sort(sm)[k1 - 1])
            k0 = math.ceil((len(sb) + 1) * 0.85)
            q0 = 1.0 if k0 > len(sb) else float(np.sort(sb)[k0 - 1])
            in1[ti] = (1.0 - enc_sc[ti]) <= q1
            in0[ti] = enc_sc[ti] <= q0
        abst_m = (in1 & in0) | ((~in1) & (~in0))
        comp: dict[str, Any] = {
            "n_abst": int(abst_m.sum()),
            "n_empty_sets": int(((~in1) & (~in0)).sum()),
            "n_mal_abst": int(y_native[abst_m].sum()),
            "encoder_auroc": float(roc_auc_score(y_native[abst_m], enc_sc[abst_m])),
            "adjudicators": {},
        }
        cand_scores = {
            "dermlip_panderm_zeroshot": s_zs_dl,
            "dermfm_zero_zeroshot": zs_scores["dermfm_zero_zeroshot"],
            "medgemma_4b_tierA_lora": s_lora,
            **{f"{t}_P1": p1_scores[t] for t in vlm_tags},
            **{f"{t}_cot": cot_scores[f"{t}_cot"] for t in dv_base_tags},
        }
        cnames = list(cand_scores.keys())
        raw_ps_adj, raw_bps_adj = [], []
        for cname in cnames:
            csc = cand_scores[cname]
            auc_a, lo_a, hi_a = cluster_boot_ci(y_native[abst_m], csc[abst_m], pids[abst_m], n_boot=2000)
            dp_a = paired_delong_p(y_native[abst_m], csc[abst_m], enc_sc[abst_m])
            _, _, _, bp_a = paired_cluster_boot_p(y_native[abst_m], csc[abst_m], enc_sc[abst_m], pids[abst_m], n_boot=2000)
            raw_ps_adj.append(dp_a)
            raw_bps_adj.append(bp_a)
            r_enc = pd.Series(enc_sc[abst_m]).rank(pct=True).to_numpy()
            r_cand = pd.Series(csc[abst_m]).rank(pct=True).to_numpy()
            blend_auc = float(roc_auc_score(y_native[abst_m], 0.5 * r_enc + 0.5 * r_cand))
            comp["adjudicators"][cname] = {
                "auroc": auc_a,
                "ci": [lo_a, hi_a],
                "delta_vs_encoder": float(auc_a - comp["encoder_auroc"]),
                "delong_p_vs_encoder": dp_a,
                "boot_p_vs_encoder": bp_a,
                "rank_blend_auroc": blend_auc,
            }
        for cname, hp_a, bhp_a in zip(cnames, holm_adjust(raw_ps_adj), holm_adjust(raw_bps_adj)):
            comp["adjudicators"][cname]["delong_holm_p_vs_encoder"] = hp_a
            comp["adjudicators"][cname]["boot_holm_p_vs_encoder"] = bhp_a
        results["abstention_complementarity_phase2"][enc_name] = comp

    # Save standalone + merge into paper_stats_verified.json
    out_p = PROC / "natcomm_phase2_stats.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")

    psv_p = PROC / "paper_stats_verified.json"
    if psv_p.exists():
        psv = json.loads(psv_p.read_text())
    else:
        psv = {}
    psv["natcomm_phase2"] = results
    psv_p.write_text(json.dumps(psv, indent=2) + "\n")

    # Print crisp executive summary
    print("\n================ PHASE 2 HEADLINE SUMMARY ================", flush=True)
    print("\n[2D] ZERO-SHOT ENCODERS vs ZERO-SHOT VLMs (P1_mal_aligned) vs TIER-A LoRA:")
    print(f"  DermLIP-PanDerm Zero-Shot : OVR={results['zeroshot_encoders_2d']['dermlip_panderm_zeroshot']['native']['overall']['auroc']:.4f} | TB={results['zeroshot_encoders_2d']['dermlip_panderm_zeroshot']['native']['tier_b']['auroc']:.4f} | F4={results['zeroshot_encoders_2d']['dermlip_panderm_zeroshot']['native']['fst_iv_vi']['auroc']:.4f} | ACR={results['zeroshot_encoders_2d']['dermlip_panderm_zeroshot']['native']['acral']['auroc']:.4f}")
    print(f"  DermFM-Zero Zero-Shot     : OVR={results['zeroshot_encoders_2d']['dermfm_zero_zeroshot']['native']['overall']['auroc']:.4f} | TB={results['zeroshot_encoders_2d']['dermfm_zero_zeroshot']['native']['tier_b']['auroc']:.4f} | F4={results['zeroshot_encoders_2d']['dermfm_zero_zeroshot']['native']['fst_iv_vi']['auroc']:.4f} | ACR={results['zeroshot_encoders_2d']['dermfm_zero_zeroshot']['native']['acral']['auroc']:.4f}")
    print(f"  MedGemma-4B Tier-A LoRA   : OVR={results['lora_medgemma4b_run2']['native']['overall']['auroc']:.4f} | TA={results['lora_medgemma4b_run2']['native']['tier_a']['auroc']:.4f} | TB={results['lora_medgemma4b_run2']['native']['tier_b']['auroc']:.4f} | F4={results['lora_medgemma4b_run2']['native']['fst_iv_vi']['auroc']:.4f} | ACR={results['lora_medgemma4b_run2']['native']['acral']['auroc']:.4f}")
    print(f"  Val. Logistic Stack (Enc) : OVR={results['encoder_baselines_vlm500']['val_logistic_stack']['native']['overall']['auroc']:.4f} | TA={results['encoder_baselines_vlm500']['val_logistic_stack']['native']['tier_a']['auroc']:.4f} | TB={results['encoder_baselines_vlm500']['val_logistic_stack']['native']['tier_b']['auroc']:.4f} | F4={results['encoder_baselines_vlm500']['val_logistic_stack']['native']['fst_iv_vi']['auroc']:.4f} | ACR={results['encoder_baselines_vlm500']['val_logistic_stack']['native']['acral']['auroc']:.4f}")
    print(f"  Head-11 P(mal) rho=1      : OVR={results['encoder_baselines_vlm500']['head11_rho1']['native']['overall']['auroc']:.4f} | TA={results['encoder_baselines_vlm500']['head11_rho1']['native']['tier_a']['auroc']:.4f} | TB={results['encoder_baselines_vlm500']['head11_rho1']['native']['tier_b']['auroc']:.4f} | F4={results['encoder_baselines_vlm500']['head11_rho1']['native']['fst_iv_vi']['auroc']:.4f} | ACR={results['encoder_baselines_vlm500']['head11_rho1']['native']['acral']['auroc']:.4f}")

    print("\n[2A] CONSTRUCT-ALIGNMENT REVERSAL (P3 Biopsy -> P1 Malignancy, 6 models / 3 families):")
    for t in vlm_tags:
        e = results["construct_alignment_2a"][t]
        p1 = e["prompts"]["P1_mal_aligned"]["native"]["overall"]["auroc"]
        p2 = e["prompts"]["P2_mal_concise"]["native"]["overall"]["auroc"]
        p3 = e["prompts"]["P3_biopsy_orig"]["native"]["overall"]["auroc"]
        p4 = e["prompts"]["P4_mal_abcde"]["native"]["overall"]["auroc"]
        vb = e["verbalized_mal_json"]["native"]["overall"]["auroc"]
        sc_p1 = e["prompts"]["P1_mal_aligned"]["split_conformal_5fold"]["overall"]
        sc_vb = e["verbalized_mal_json"]["split_conformal_5fold"]["overall"]
        hp = e["p1_vs_p3_overall"]["delong_holm_p"]
        print(f"  {t:24s}: P3={p3:.4f} -> P1={p1:.4f} (P2={p2:.4f}, P4={p4:.4f}, Holm P={hp:.4f}) | P1 CV+ spec={sc_p1['spec']:.1%} abst={sc_p1['abst']:.1%} | Verb={vb:.4f} spec={sc_vb['spec']:.1%} abst={sc_vb['abst']:.1%} (json={e['verbalized_mal_json']['native_json_ok_rate']:.1%})")

    print("\n[2B] DUAL-VIEW PAIRED-139 (Single -> Dual, P1_mal_aligned):")
    for t in dv_base_tags:
        r = results["dual_view_139_2b"][t]["P1_mal_aligned"]
        print(f"  {t:20s}: OVR {r['single_auroc']:.4f}->{r['dual_auroc']:.4f} (Δ={r['delta_dual_minus_single']:+.4f}, Holm P={r['delong_holm_p']:.4f}) | TA {r['tier_a_single']:.4f}->{r['tier_a_dual']:.4f} | TB {r['tier_b_single']:.4f}->{r['tier_b_dual']:.4f}")

    print("\n[2C] TEST-TIME COT-500 (Direct P1 -> CoT-220 P1):")
    for t in dv_base_tags:
        r = results["cot_500_2c"][t]
        d = r["delta_cot_vs_direct_overall"]
        dtb = r["delta_cot_vs_direct_tier_b"]
        sc = r["split_conformal_5fold"]["overall"]
        print(f"  {t:20s}: OVR {p1_scores[t].mean()*0 + results['construct_alignment_2a'][t]['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}->{r['native']['overall']['auroc']:.4f} (Δ={d['delta']:+.4f}, Holm P={d['delong_holm_p']:.4f}) | TB Δ={dtb['delta']:+.4f} (Holm P={dtb['delong_holm_p']:.4f}) | spec={sc['spec']:.1%} abst={sc['abst']:.1%} toks={r['mean_cot_tokens']:.1f}")

    print("\n[PAIRED TESTS]:")
    for k, v in results["paired_hypothesis_tests"].items():
        print(f"  {k:44s}: Δ={v['delta']:+.4f} CI=[{v['boot_ci'][0]:+.4f},{v['boot_ci'][1]:+.4f}] DeLong P={v['delong_p']:.4f} (Holm={v['delong_holm_p']:.4f})")

    print("\n[ABSTENTION COMPLEMENTARITY (head11_rho10)]:")
    ac = results["abstention_complementarity_phase2"]["head11_rho10"]
    print(f"  n_abst={ac['n_abst']} (mal={ac['n_mal_abst']}) | encoder={ac['encoder_auroc']:.4f}")
    for k, v in ac["adjudicators"].items():
        print(f"    {k:28s}: AUROC={v['auroc']:.4f} (Δ={v['delta_vs_encoder']:+.4f}, P={v['delong_p_vs_encoder']:.4f}) | rank_blend={v['rank_blend_auroc']:.4f}")
    print(f"\nSaved {out_p} and merged into {psv_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
