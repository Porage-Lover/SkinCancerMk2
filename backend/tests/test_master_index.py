from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from backend.core.schemas import MasterIndexRow, TIER_B_LODO_DATASETS
from scripts.build_master_index import (
    DuplicateIntegrityError,
    build_master_index,
    compute_phash_int,
    crop_vignette_rgb,
    hamming_distance_64,
)
from scripts.download_public_data import (
    Derm7ptAuthRequiredError,
    extract_nested_zips,
    fetch_derm7pt,
    resolve_isic_collection_id,
    verify_tier_b_plugin,
)


def _make_distinct_pattern(seed: int, size: int = 128, vignette: bool = False) -> np.ndarray:
    """Create a rich, non-repeating spatial pattern so phash hashes stay well separated."""
    rng = np.random.default_rng(seed + 1000)
    # Multi-scale low-frequency + medium-frequency grid so pHash DCT coefficients diverge sharply
    coarse = rng.integers(20, 235, size=(8, 8, 3), dtype=np.uint8)
    img_pil = Image.fromarray(coarse, mode="RGB").resize((size, size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(img_pil, dtype=np.uint8).copy()

    # Add deterministic geometric bands keyed by seed bits
    yy, xx = np.mgrid[0:size, 0:size]
    freq_x = 1 + (seed % 5)
    freq_y = 1 + ((seed // 5) % 5)
    phase = (seed * 0.7) % (2.0 * np.pi)
    wave = (np.sin(xx * freq_x * 0.08 + phase) * np.cos(yy * freq_y * 0.08) * 45.0).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + wave[..., None], 0, 255).astype(np.uint8)

    if vignette:
        cy, cx = size / 2.0, size / 2.0
        radius = size * 0.30
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) > (radius**2)
        arr[mask] = 0
    return arr


def _write_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def _orthogonal_embedder(paths: list[Path]) -> np.ndarray:
    """Deterministic orthogonal-unless-marked embedder using filename markers."""
    dim = 64
    out = np.zeros((len(paths), dim), dtype=np.float32)
    for i, path in enumerate(paths):
        stem = path.stem
        # Intentional cosine-duplicate pair shares a marker prefix "COSPAIR_"
        if "COSPAIR_" in stem:
            pair_id = stem.split("COSPAIR_")[1].split("_")[0]
            seed = abs(hash(f"COSPAIR_{pair_id}")) % (2**31)
        else:
            seed = abs(hash(str(path))) % (2**31)
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        out[i] = vec
    return out


def test_vignette_crop_prevents_false_circle_phash_collisions():
    size = 256
    yy, xx = np.mgrid[0:size, 0:size]
    center_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= (75**2)

    # Lesion A: high-contrast horizontal stripes inside vignette
    lesion_a = np.zeros((size, size, 3), dtype=np.uint8)
    stripes = (((yy // 16) % 2) * 210 + 25).astype(np.uint8)
    lesion_a[..., 0] = stripes
    lesion_a[..., 1] = 255 - stripes
    lesion_a[..., 2] = 120
    lesion_a[~center_mask] = 0

    # Lesion B: diagonal checkerboard inside identical black vignette
    lesion_b = np.zeros((size, size, 3), dtype=np.uint8)
    checker = ((((xx // 20) + (yy // 20)) % 2) * 220 + 20).astype(np.uint8)
    lesion_b[..., 0] = 90
    lesion_b[..., 1] = checker
    lesion_b[..., 2] = 255 - checker
    lesion_b[~center_mask] = 0

    cropped_a = crop_vignette_rgb(lesion_a)
    assert cropped_a.shape[0] < size and cropped_a.shape[1] < size
    assert cropped_a.mean() > 25

    h_a = compute_phash_int(lesion_a)
    h_b = compute_phash_int(lesion_b)
    assert hamming_distance_64(h_a, h_b) > 6

    # Slightly shifted / mild brightness copy of lesion A remains within Hamming <= 6
    lesion_a_shifted = np.roll(lesion_a, shift=1, axis=1)
    lesion_a_shifted[~center_mask] = 0
    h_a_shifted = compute_phash_int(lesion_a_shifted)
    assert hamming_distance_64(h_a, h_a_shifted) <= 6


def test_within_modality_only_deduplication(tmp_path: Path):
    raw_dir = tmp_path / "raw"

    # Build 22 BALD lesions + 2 PAD-UFES-20 lesions so 20-fold StratifiedGroupKFold has >= 20 groups
    shared_arr = _make_distinct_pattern(seed=999, size=128)

    bald_rows = []
    for i in range(22):
        isic_id = f"ISIC_{1000000 + i}"
        # Lesion 0 and Lesion 1 share identical dermoscopic image (must merge!)
        arr = shared_arr if i in (0, 1) else _make_distinct_pattern(seed=i + 10, size=128)
        _write_rgb(raw_dir / "bald" / "isic" / f"{isic_id}.jpg", arr)
        bald_rows.append(
            {
                "isic_id": isic_id,
                "age_approx": 55,
                "sex": "male",
                "anatom_site_general": "palms/soles",
                "diagnosis_confirm_type": "histopathology",
                "benign_malignant": "malignant" if i % 3 == 0 else "benign",
                "diagnosis": "melanoma" if i % 3 == 0 else "nevus",
            }
        )
    (raw_dir / "bald" / "isic").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bald_rows).to_csv(raw_dir / "bald" / "isic" / "metadata.csv", index=False)

    # PAD-UFES-20 clinical lesion uses the EXACT same pixels as BALD lesion 0/1 (cross-modality must NOT merge!)
    pad_rows = []
    for j in range(4):
        img_name = f"PAT_{j}_LES_{j}_1.png"
        arr = shared_arr if j == 0 else _make_distinct_pattern(seed=500 + j, size=128)
        _write_rgb(raw_dir / "pad_ufes_20" / "images" / img_name, arr)
        pad_rows.append(
            {
                "patient_id": f"PAT_{j}",
                "lesion_id": f"LES_{j}",
                "age": 60,
                "gender": "MALE",
                "region": "CHEST",
                "fitspatrick": 2,
                "diagnostic": "BCC" if j % 2 == 0 else "NEV",
                "img_id": img_name,
                "biopsed": True,
            }
        )
    pd.DataFrame(pad_rows).to_csv(raw_dir / "pad_ufes_20" / "metadata.csv", index=False)

    out_parquet = tmp_path / "processed" / "master_index.parquet"
    df = build_master_index(
        raw_dir=raw_dir,
        output_parquet=out_parquet,
        embedding_fn=_orthogonal_embedder,
    )

    bald_0_pid = df.loc[df["lesion_uid"] == "bald::ISIC_1000000", "patient_uid"].iloc[0]
    bald_1_pid = df.loc[df["lesion_uid"] == "bald::ISIC_1000001", "patient_uid"].iloc[0]
    pad_0_pid = df.loc[df["lesion_uid"] == "pad_ufes_20::PAT_0::LES_0", "patient_uid"].iloc[0]

    assert bald_0_pid == bald_1_pid
    assert pad_0_pid != bald_0_pid


def test_explicit_patient_id_collision_raises_loudly(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    dup_arr = _make_distinct_pattern(seed=42, size=128)
    rows = []
    for idx, pat_id in enumerate(("PAT_A", "PAT_B")):
        img_name = f"{pat_id}_1.png"
        _write_rgb(raw_dir / "pad_ufes_20" / "images" / img_name, dup_arr)
        rows.append(
            {
                "patient_id": pat_id,
                "lesion_id": f"LES_{idx}",
                "age": 48,
                "gender": "FEMALE",
                "region": "ARM",
                "fitspatrick": 3,
                "diagnostic": "MEL",
                "img_id": img_name,
                "biopsed": True,
            }
        )
    pd.DataFrame(rows).to_csv(raw_dir / "pad_ufes_20" / "metadata.csv", index=False)

    with pytest.raises(DuplicateIntegrityError):
        build_master_index(
            raw_dir=raw_dir,
            output_parquet=tmp_path / "processed" / "master_index.parquet",
            embedding_fn=_orthogonal_embedder,
        )


def test_synthetic_cluster_exceeding_20_raises_loudly(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    dup_arr = _make_distinct_pattern(seed=77, size=128)
    rows = []
    for i in range(21):
        isic_id = f"ISIC_{2000000 + i}"
        _write_rgb(raw_dir / "bald" / "isic" / f"{isic_id}.jpg", dup_arr)
        rows.append(
            {
                "isic_id": isic_id,
                "age_approx": 50,
                "sex": "female",
                "anatom_site_general": "palms/soles",
                "diagnosis_confirm_type": "histopathology",
                "benign_malignant": "benign",
                "diagnosis": "nevus",
            }
        )
    (raw_dir / "bald" / "isic").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(raw_dir / "bald" / "isic" / "metadata.csv", index=False)

    with pytest.raises(DuplicateIntegrityError):
        build_master_index(
            raw_dir=raw_dir,
            output_parquet=tmp_path / "processed" / "master_index.parquet",
            embedding_fn=_orthogonal_embedder,
        )


def test_end_to_end_master_index_splits_biopsy_lodo_and_skin_tone_isolation(tmp_path: Path):
    raw_dir = tmp_path / "raw"

    # 1. MILK10k: 20 paired lesions (skin_tone_class 0..5, MONET columns, 11-class dx)
    milk_rows = []
    dx11_cycle = ["mel", "nv", "bcc", "bkl", "sccka", "akiec", "df", "inf", "vasc", "ben_oth", "mal_oth"]
    for i in range(20):
        lesion_id = f"MILK_L_{i:03d}"
        patient_id = f"MILK_P_{i:03d}"
        dx = dx11_cycle[i % len(dx11_cycle)]
        derm_id = f"ISIC_3{i:06d}"
        clin_id = f"ISIC_4{i:06d}"
        _write_rgb(raw_dir / "milk10k" / "train_isic" / f"{derm_id}.jpg", _make_distinct_pattern(100 + i, vignette=True))
        _write_rgb(raw_dir / "milk10k" / "train_isic" / f"{clin_id}.jpg", _make_distinct_pattern(200 + i, vignette=False))
        for isic_id, img_type in ((derm_id, "dermoscopic"), (clin_id, "clinical_close_up")):
            milk_rows.append(
                {
                    "isic_id": isic_id,
                    "lesion_id": lesion_id,
                    "patient_id": patient_id,
                    "image_type": img_type,
                    "age_approx": 45 + (i % 30),
                    "sex": "male" if i % 2 == 0 else "female",
                    "anatom_site_general": "anterior torso",
                    "skin_tone_class": i % 6,
                    "diagnosis_confirm_type": "histopathology",
                    "dx_11class": dx,
                    "MONET_ulceration_crust": 0.1,
                    "MONET_hair": 0.2,
                    "MONET_vasculature_vessels": 0.15,
                    "MONET_erythema": 0.3,
                    "MONET_pigmentation": 0.6,
                    "MONET_gel_water_drop_fluid_dermoscopy_liquid": 0.4,
                    "MONET_skin_markings_pen_ink_purple_pen": 0.05,
                }
            )
    (raw_dir / "milk10k" / "train_isic").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(milk_rows).to_csv(raw_dir / "milk10k" / "train_isic" / "metadata.csv", index=False)

    # 2. BALD: 12 dermoscopic acral lesions (10 biopsy-proven, 1 unbiopsied, 1 subungual OOS) + phash dup pair (0 & 1)
    bald_meta = []
    bald_ann = []
    dup_bald_arr = _make_distinct_pattern(300, vignette=True)
    for i in range(12):
        isic_id = f"ISIC_5{i:06d}"
        arr = dup_bald_arr if i in (0, 1) else _make_distinct_pattern(300 + i, vignette=True)
        _write_rgb(raw_dir / "bald" / "isic" / f"{isic_id}.jpg", arr)
        site = "subungual" if i == 11 else ("palm" if i % 2 == 0 else "sole")
        mal = 1 if i % 4 == 0 else 0
        bald_meta.append(
            {
                "isic_id": isic_id,
                "age_approx": 58,
                "sex": "female" if i % 2 == 0 else "male",
                "anatom_site_general": site,
                "diagnosis_confirm_type": "follow-up" if i == 10 else "histopathology",
                "benign_malignant": "malignant" if mal else "benign",
            }
        )
        bald_ann.append(
            {
                "isic_id": isic_id,
                "irregular_blotch": mal,
                "parallel_ridge_pattern": mal,
                "asymmetry_structures": mal,
                "asymmetry_colors": mal,
                "parallel_furrow_pattern": 1 - mal,
                "fibrillar_pattern": 0,
            }
        )
    (raw_dir / "bald" / "isic").mkdir(parents=True, exist_ok=True)
    (raw_dir / "bald" / "github_annotations").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bald_meta).to_csv(raw_dir / "bald" / "isic" / "metadata.csv", index=False)
    pd.DataFrame(bald_ann).to_csv(
        raw_dir / "bald" / "github_annotations" / "BALD_metadata_with_annotations_isic.csv", index=False
    )

    # 3. Derm7pt: 12 paired lesions + cosine dup pair (0 & 1) via COSPAIR_D7_0 marker
    d7_rows = []
    for i in range(12):
        if i in (0, 1):
            derm_rel = f"images/COSPAIR_D7_0_derm_{i}.jpg"
        else:
            derm_rel = f"images/d7_derm_{i}.jpg"
        clin_rel = f"images/d7_clin_{i}.jpg"
        _write_rgb(raw_dir / "derm7pt" / derm_rel, _make_distinct_pattern(400 + i, vignette=True))
        _write_rgb(raw_dir / "derm7pt" / clin_rel, _make_distinct_pattern(450 + i, vignette=False))
        is_mel = i % 3 == 0
        d7_rows.append(
            {
                "case_num": f"D7_{i:03d}",
                "diagnosis": "melanoma" if is_mel else "clark nevus",
                "management": "excision",
                "sex": "female",
                "location": "back",
                "pigment_network": "atypical" if is_mel else "typical",
                "blue_whitish_veil": "present" if is_mel else "absent",
                "vascular_structures": "irregular" if is_mel else "absent",
                "streaks": "irregular" if is_mel else "absent",
                "dots_and_globules": "irregular" if is_mel else "regular",
                "pigmentation": "diffuse irregular" if is_mel else "regular",
                "regression_structures": "present" if is_mel else "absent",
                "derm": derm_rel,
                "clinic": clin_rel,
            }
        )
    (raw_dir / "derm7pt" / "meta").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(d7_rows).to_csv(raw_dir / "derm7pt" / "meta" / "meta.csv", index=False)

    # 4. PAD-UFES-20: 16 clinical patients (10 biopsied, 6 unbiopsied)
    pad_rows = []
    for i in range(16):
        img_name = f"PAD_{i:03d}.png"
        _write_rgb(raw_dir / "pad_ufes_20" / "images" / img_name, _make_distinct_pattern(500 + i))
        biopsed = i < 10
        dx = "BCC" if (biopsed and i % 2 == 0) else ("MEL" if biopsed else "NEV")
        pad_rows.append(
            {
                "patient_id": f"PAD_PAT_{i:03d}",
                "lesion_id": f"PAD_LES_{i:03d}",
                "age": 35 + i,
                "gender": "MALE" if i % 2 == 0 else "FEMALE",
                "region": "FACE",
                "fitspatrick": 2 if i % 2 == 0 else 5,
                "diagnostic": dx,
                "img_id": img_name,
                "biopsed": biopsed,
            }
        )
    pd.DataFrame(pad_rows).to_csv(raw_dir / "pad_ufes_20" / "metadata.csv", index=False)

    # 5. Tier B LODO datasets: mra_midas (4), ddi (4), ddi2 (4)
    midas_rows = []
    for i in range(4):
        d_rel = f"images/midas_d_{i}.jpg"
        c_rel = f"images/midas_c_{i}.jpg"
        _write_rgb(raw_dir / "mra_midas" / d_rel, _make_distinct_pattern(600 + i, vignette=True))
        _write_rgb(raw_dir / "mra_midas" / c_rel, _make_distinct_pattern(620 + i))
        midas_rows.append(
            {
                "lesion_id": f"MIDAS_L_{i}",
                "patient_id": f"MIDAS_P_{i}",
                "derm_path": d_rel,
                "clin_path": c_rel,
                "age": 52,
                "sex": "female",
                "anatomical_site": "torso",
                "fst_clinician": 4 if i % 2 == 0 else 2,
                "biopsy_proven": True,
                "malignancy_binary": i % 2,
            }
        )
    pd.DataFrame(midas_rows).to_csv(raw_dir / "mra_midas" / "metadata.csv", index=False)

    ddi_rows = []
    tone_cycle = ["12", "56", "34", "56"]
    for i in range(4):
        img_rel = f"images/ddi_{i}.png"
        _write_rgb(raw_dir / "ddi" / img_rel, _make_distinct_pattern(700 + i))
        ddi_rows.append(
            {
                "DDI_ID": f"DDI_{i}",
                "DDI_file": img_rel,
                "skin_tone": tone_cycle[i],
                "malignant": i % 2 == 0,
                "disease": "melanoma" if i % 2 == 0 else "nevus",
                "site": "upper_extremity",
            }
        )
    pd.DataFrame(ddi_rows).to_csv(raw_dir / "ddi" / "ddi_metadata.csv", index=False)

    ddi2_rows = []
    for i in range(4):
        img_rel = f"images/ddi2_{i}.png"
        _write_rgb(raw_dir / "ddi2" / img_rel, _make_distinct_pattern(800 + i))
        ddi2_rows.append(
            {
                "lesion_id": f"DDI2_L_{i}",
                "patient_id": f"DDI2_P_{i}",
                "image_path": img_rel,
                "fst": 4,
                "malignancy": i % 2,
                "site": "lower_extremity",
                "has_ruler": i % 2 == 0,
                "biopsy_proven": True,
            }
        )
    pd.DataFrame(ddi2_rows).to_csv(raw_dir / "ddi2" / "metadata.csv", index=False)

    # DermFM-Zero pretraining overlap file flagging one Tier B image (guaranteed in cal or test)
    overlap_dir = tmp_path / "overlap_results"
    overlap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image_id": ["ddi_0"]}).to_csv(overlap_dir / "ddi_overlap.csv", index=False)

    out_parquet = tmp_path / "processed" / "master_index.parquet"
    df = build_master_index(
        raw_dir=raw_dir,
        output_parquet=out_parquet,
        overlap_dir=overlap_dir,
        embedding_fn=_orthogonal_embedder,
    )

    assert out_parquet.exists()
    df_loaded = pd.read_parquet(out_parquet)
    assert len(df_loaded) == len(df) == 72

    # 1. Every row validates cleanly against MasterIndexRow
    for record in df_loaded.to_dict(orient="records"):
        cleaned = {k: (None if pd.isna(v) else v) for k, v in record.items()}
        MasterIndexRow.model_validate(cleaned)

    # 2. Zero cross-split patient_uid overlap across train/val/cal/test, and no train/val <-> unbiopsied_aux leak
    split_pids = {
        sp: set(df_loaded.loc[df_loaded["split"] == sp, "patient_uid"])
        for sp in ("train", "val", "cal", "test", "unbiopsied_aux")
    }
    primary_splits = ("train", "val", "cal", "test")
    for idx_a, s_a in enumerate(primary_splits):
        for s_b in primary_splits[idx_a + 1 :]:
            assert split_pids[s_a].isdisjoint(split_pids[s_b])
    assert split_pids["train"].isdisjoint(split_pids["unbiopsied_aux"])
    assert split_pids["val"].isdisjoint(split_pids["unbiopsied_aux"])

    # 3. Intentional duplicates share patient_uid and split
    bald_dup = df_loaded[df_loaded["lesion_uid"].isin(["bald::ISIC_5000000", "bald::ISIC_5000001"])]
    assert bald_dup["patient_uid"].nunique() == 1
    assert bald_dup["split"].nunique() == 1

    d7_dup = df_loaded[df_loaded["lesion_uid"].isin(["derm7pt::D7_000", "derm7pt::D7_001"])]
    assert d7_dup["patient_uid"].nunique() == 1
    assert d7_dup["split"].nunique() == 1

    # 4. Zero unbiopsied rows in cal/test; unbiopsied PAD-UFES-20 in cal/test folds marked unbiopsied_aux
    eval_df = df_loaded[df_loaded["split"].isin(["cal", "test"])]
    assert bool((eval_df["biopsy_proven"] == True).all())  # noqa: E712

    # 5. Zero Tier B rows in train or val (strict LODO)
    tier_b_df = df_loaded[df_loaded["source_dataset"].isin(TIER_B_LODO_DATASETS)]
    assert len(tier_b_df) == 12
    assert set(tier_b_df["split"]).issubset({"cal", "test", "unbiopsied_aux"})

    # 6. Strict skin-tone isolation
    milk_df = df_loaded[df_loaded["source_dataset"] == "milk10k"]
    assert milk_df["fst_clinician"].isna().all()
    assert milk_df["milk_tone_inverted"].notna().all()

    non_milk_df = df_loaded[df_loaded["source_dataset"] != "milk10k"]
    assert non_milk_df["milk_tone_inverted"].isna().all()

    ddi_df = df_loaded[df_loaded["source_dataset"] == "ddi"].set_index("lesion_uid")
    assert ddi_df.loc["ddi::DDI_0", "fst_clinician"] == 2
    assert ddi_df.loc["ddi::DDI_1", "fst_clinician"] == 5
    assert pd.isna(ddi_df.loc["ddi::DDI_2", "fst_clinician"])

    # 7. DermFM-Zero overlap audit report and clean_eval parquet
    overlap_json = out_parquet.parent / "dermfm_pretraining_overlaps.json"
    clean_eval_parquet = out_parquet.parent / "master_index_clean_eval.parquet"
    assert overlap_json.exists()
    assert clean_eval_parquet.exists()

    overlap_report = json.loads(overlap_json.read_text(encoding="utf-8"))
    assert "ddi::DDI_0" in overlap_report["flagged_eval_lesion_uids"]
    clean_df = pd.read_parquet(clean_eval_parquet)
    assert "ddi::DDI_0" not in set(clean_df["lesion_uid"])


def test_download_public_data_dry_run_auth_and_extractors(tmp_path: Path):
    # 1. Mocked ISIC API DOI -> collection ID resolution
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "results": [
            {"id": 99, "name": "Other", "doi": "10.34970/999999"},
            {"id": 542, "name": "MILK10k", "doi": "https://doi.org/10.34970/648456"},
        ],
        "next": None,
    }
    mock_resp.raise_for_status.return_value = None
    mock_session.get.return_value = mock_resp

    assert resolve_isic_collection_id("10.34970/648456", session=mock_session) == 542

    # 2. Derm7pt auth guard and local zip extraction
    raw_dir = tmp_path / "raw"
    with pytest.raises(Derm7ptAuthRequiredError):
        fetch_derm7pt(raw_dir=raw_dir, derm7pt_zip=None, dry_run=False)

    d7_zip = tmp_path / "release_v0.zip"
    with zipfile.ZipFile(d7_zip, "w") as zf:
        zf.writestr("release_v0/meta/meta.csv", "case_num,diagnosis\n1,nevus\n")

    d7_status = fetch_derm7pt(raw_dir=raw_dir, derm7pt_zip=d7_zip, dry_run=False)
    assert d7_status["status"] == "READY"
    assert (raw_dir / "derm7pt" / "meta" / "meta.csv").exists()

    # 3. Nested zip unpacking (PAD-UFES-20 Mendeley structure)
    pad_dir = raw_dir / "pad_ufes_20"
    pad_dir.mkdir(parents=True, exist_ok=True)
    nested_zip = pad_dir / "imgs_part_1.zip"
    with zipfile.ZipFile(nested_zip, "w") as zf:
        zf.writestr("PAT_1_1.png", b"fake-png-bytes")
    unpacked = extract_nested_zips(pad_dir)
    assert len(unpacked) == 1
    assert (pad_dir / "images" / "PAT_1_1.png").exists() or (pad_dir / "PAT_1_1.png").exists()

    # 4. Tier B plug-in verifier
    missing = verify_tier_b_plugin(raw_dir, "mra_midas")
    assert missing["status"] == "MISSING_AWAITING_APPROVAL"

    ddi_dir = raw_dir / "ddi"
    (ddi_dir / "images").mkdir(parents=True, exist_ok=True)
    (ddi_dir / "ddi_metadata.csv").write_text("DDI_ID\n1\n", encoding="utf-8")
    (ddi_dir / "images" / "000001.png").write_bytes(b"img")
    ready = verify_tier_b_plugin(raw_dir, "ddi")
    assert ready["status"] == "READY"
