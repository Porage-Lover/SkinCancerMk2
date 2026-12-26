from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from backend.core.schemas import (
    AnatomicalDomain,
    AnatomicalSite,
    DX11Class,
    MALIGNANT_11_CLASSES,
    MasterIndexRow,
    Modality,
    Sex,
    TIER_B_LODO_DATASETS,
    derive_anatomical_domain,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

MONET_FEATURE_KEYS = (
    "ulceration_crust",
    "hair",
    "vasculature_vessels",
    "erythema",
    "pigmentation",
    "gel_water_drop_fluid_dermoscopy_liquid",
    "skin_markings_pen_ink_purple_pen",
)

BRAAFF_FEATURE_KEYS = (
    "irregular_blotch",
    "parallel_ridge_pattern",
    "asymmetry_structures",
    "asymmetry_colors",
    "parallel_furrow_pattern",
    "fibrillar_pattern",
)

DERM7PT_FEATURE_KEYS = (
    "atypical_pigment_network",
    "blue_whitish_veil",
    "atypical_vascular_structures",
    "irregular_streaks",
    "irregular_dots_globules",
    "irregular_blotches",
    "regression_structures",
)


class DuplicateIntegrityError(RuntimeError):
    """Raised when deduplication merges conflicting explicit patients or oversized clusters."""


@dataclass
class _RawLesionRecord:
    lesion_uid: str
    raw_patient_id: str
    has_explicit_patient_id: bool
    source_dataset: str
    modality: Modality
    derm_image_path: Optional[Path]
    clin_image_path: Optional[Path]
    age: Optional[float]
    sex: Sex
    anatomical_site: AnatomicalSite
    anatomical_domain: AnatomicalDomain
    fst_clinician: Optional[int]
    milk_tone_inverted: Optional[int]
    biopsy_proven: bool
    malignancy_binary: int
    dx_11class: Optional[DX11Class]
    monet_json: Optional[str]
    derm7pt_json: Optional[str]
    braaff_json: Optional[str]
    has_ruler_label: bool


def crop_vignette_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Auto-crop dark circular dermatoscope borders down to the central inscribed region."""
    if img_rgb.ndim != 3 or img_rgb.shape[0] < 24 or img_rgb.shape[1] < 24:
        return img_rgb

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    ch = max(4, h // 12)
    cw = max(4, w // 12)
    corners = np.concatenate(
        [
            gray[:ch, :cw].ravel(),
            gray[:ch, -cw:].ravel(),
            gray[-ch:, :cw].ravel(),
            gray[-ch:, -cw:].ravel(),
        ]
    )
    if float(corners.mean()) >= 35.0:
        return img_rgb

    ys, xs = np.where(gray > 25)
    if len(xs) == 0:
        return img_rgb

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = x1 - x0
    bh = y1 - y0
    # Crop ~15% inward on each side (~1 - 1/sqrt(2))/2 to stay inside the circular aperture
    mx = int(bw * 0.15)
    my = int(bh * 0.15)
    nx0, nx1 = x0 + mx, x1 - mx
    ny0, ny1 = y0 + my, y1 - my
    if nx1 - nx0 < 16 or ny1 - ny0 < 16:
        return img_rgb
    if ((nx1 - nx0) * (ny1 - ny0)) < 0.05 * (h * w):
        return img_rgb
    return img_rgb[ny0:ny1, nx0:nx1]


def compute_phash_int(img_rgb: np.ndarray) -> int:
    cropped = crop_vignette_rgb(img_rgb)
    pil_img = Image.fromarray(cropped, mode="RGB")
    return int(str(imagehash.phash(pil_img)), 16)


def hamming_distance_64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _load_rgb_fast(path: Path, max_side: int = 512) -> np.ndarray:
    """Fast downsampled RGB loader avoiding full multi-megapixel decode during dedup."""
    with Image.open(path) as im:
        try:
            im.draft("RGB", (max_side, max_side))
        except Exception:
            pass
        rgb = im.convert("RGB")
        if max(rgb.size) > max_side:
            rgb = rgb.resize((max_side, max_side), resample=Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def default_dinov2_embedder(image_paths: list[Path], batch_size: int = 64) -> np.ndarray:
    """Compute L2-normalized frozen DINOv2 ViT-B/14 embeddings over vignette-cropped images."""
    if not image_paths:
        return np.zeros((0, 768), dtype=np.float32)

    import timm
    import torch
    from torchvision import transforms

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    model.to(device).eval()

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    def _prep_one(p: Path) -> torch.Tensor:
        arr = _load_rgb_fast(p, max_side=512)
        cropped = crop_vignette_rgb(arr)
        return transform(Image.fromarray(cropped))

    all_vecs: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=8) as pool, torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = list(pool.map(_prep_one, batch_paths))
            batch_tensor = torch.stack(tensors, dim=0).to(device)
            feats = model(batch_tensor).float()
            feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            all_vecs.append(feats.cpu().numpy().astype(np.float32))

    return np.concatenate(all_vecs, axis=0)


def _normalize_sex(raw: object) -> Sex:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return Sex.UNKNOWN
    s = str(raw).strip().lower()
    if s in {"m", "male"}:
        return Sex.MALE
    if s in {"f", "female"}:
        return Sex.FEMALE
    return Sex.UNKNOWN


def _normalize_age(raw: object) -> Optional[float]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "unknown", "na", "<na>"}:
        return None
    try:
        val = float(s)
        return val if 0.0 <= val <= 120.0 else None
    except ValueError:
        m = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", s)
        if m:
            mid = 0.5 * (float(m.group(1)) + float(m.group(2)))
            return mid if 0.0 <= mid <= 120.0 else None
        return None


def _clean_id(raw: object, fallback: str) -> str:
    if raw is None:
        return fallback
    try:
        if pd.isna(raw):
            return fallback
    except (TypeError, ValueError):
        pass
    if isinstance(raw, (int, np.integer)):
        return str(int(raw))
    if isinstance(raw, (float, np.floating)) and float(raw).is_integer():
        return str(int(raw))
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return fallback
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _normalize_site(raw: object, default_site: AnatomicalSite = AnatomicalSite.OTHER_CUTANEOUS) -> AnatomicalSite:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return default_site
    s = str(raw).strip().lower()
    if not s or s in {"nan", "none", "unknown", ""}:
        return default_site
    if "subungual" in s or "nail" in s:
        return AnatomicalSite.SUBUNGUAL
    if "mucosal" in s or "oral" in s or "lip" in s or "vulva" in s or "glans" in s:
        return AnatomicalSite.MUCOSAL
    if "palm" in s or "thenar" in s:
        return AnatomicalSite.PALM
    if "sole" in s or "plantar" in s or "heel" in s or "acral" in s:
        return AnatomicalSite.SOLE
    if any(tok in s for tok in ("torso", "trunk", "chest", "back", "abdomen", "flank", "buttock")):
        return AnatomicalSite.TORSO
    words = set(re.findall(r"[a-z]+", s))
    if (
        any(tok in s for tok in ("head", "neck", "face", "scalp", "nose", "cheek", "forehead"))
        or "ear" in words
        or "ears" in words
    ):
        return AnatomicalSite.HEAD_NECK
    if any(tok in s for tok in ("upper", "arm", "forearm", "shoulder", "hand", "elbow", "wrist", "finger", "thumb")):
        return AnatomicalSite.UPPER_EXTREMITY
    if any(tok in s for tok in ("lower", "leg", "thigh", "calf", "foot", "ankle", "knee", "toe")):
        return AnatomicalSite.LOWER_EXTREMITY
    if "anogenital" in s or "genital" in s:
        return AnatomicalSite.ANOGENITAL_CUTANEOUS
    return default_site


def _parse_bool(raw: object, default: bool = False) -> bool:
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return default
    s = str(raw).strip().lower()
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    if s in {"false", "0", "no", "n", "f"}:
        return False
    return default


def _parse_int_in_range(raw: object, lo: int, hi: int) -> Optional[int]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "unknown", "na"}:
        return None
    try:
        val = int(float(s))
        return val if lo <= val <= hi else None
    except ValueError:
        return None


def _parse_ddi_fst(raw: object) -> Optional[int]:
    """Map DDI / DDI-2 / MRA-MIDAS skin tone safely: '12'->2, '56'->5, '34' or '3, 4'->None."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    try:
        if pd.isna(raw):
            return None
    except (TypeError, ValueError):
        pass
    s = str(raw).strip().upper()
    if not s or s in {"NAN", "NONE", "UNKNOWN", "NA", "<NA>"}:
        return None
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
    if s in roman:
        return roman[s]
    if s == "12":
        return 2
    if s == "56":
        return 5
    if s == "34":
        return None
    if "," in s or "/" in s:
        parts: list[int] = []
        for chunk in re.split(r"[,/]+", s):
            tok = re.split(r"[\s:;-]+", chunk.strip())[0]
            if tok in roman:
                parts.append(roman[tok])
            else:
                val = _parse_int_in_range(tok, 1, 6)
                if val is not None:
                    parts.append(val)
        if parts:
            if all(p <= 3 for p in parts) or all(p >= 4 for p in parts):
                return int(round(sum(parts) / len(parts)))
            return None
    first_tok = re.split(r"[\s,:;-]+", s)[0]
    if first_tok in roman:
        return roman[first_tok]
    val = _parse_int_in_range(first_tok, 1, 6)
    if val is not None:
        return val
    return _parse_int_in_range(s, 1, 6)


def _map_dx_to_11class(raw_dx: object) -> Optional[DX11Class]:
    if raw_dx is None or (isinstance(raw_dx, float) and np.isnan(raw_dx)):
        return None
    s = str(raw_dx).strip().lower()
    if not s or s in {"nan", "none", "unknown", "<na>"}:
        return None
    try:
        return DX11Class(s)
    except ValueError:
        pass
    s = s.replace("-", " ").replace("_", " ")
    tokens = set(re.findall(r"[a-z0-9]+", s))
    if "melanoma" in s or "mel" in tokens:
        return DX11Class.MEL
    if "basal cell" in s or "bcc" in tokens:
        return DX11Class.BCC
    if (
        "squamous" in s
        or "bowen" in s
        or "keratoacanthoma" in s
        or bool(tokens & {"scc", "sccis", "sccka", "ka"})
    ):
        return DX11Class.SCCKA
    if "actinic" in s or bool(tokens & {"ak", "ack", "akiec"}):
        return DX11Class.AKIEC
    if (
        "onychomycosis" in s
        or "coccidioidomycosis" in s
        or "dermatomycosis" in s
        or "tinea" in s
    ):
        return DX11Class.INF
    if (
        "mycosis fungoides" in s
        or "lymphoma" in s
        or "kaposi" in s
        or "sarcoma" in s
        or "metastatic" in s
        or "merkel" in s
        or s.startswith("malignant- other")
        or s.startswith("malignant-other")
    ):
        return DX11Class.MAL_OTH
    if (
        "nevus" in s
        or "naevus" in s
        or "nevi" in tokens
        or "clark" in s
        or "reed" in s
        or "spitz" in s
        or "aimp" in tokens
        or bool(tokens & {"nv", "nev"})
    ):
        return DX11Class.NV
    if "seborrheic" in s or "keratosis" in s or "lentigo" in s or bool(tokens & {"bkl", "sek"}):
        return DX11Class.BKL
    if "dermatofibroma" in s or "df" in tokens:
        return DX11Class.DF
    if (
        "vascular" in s
        or "hemangioma" in s
        or "angioma" in s
        or "pyogenic" in s
        or "vasc" in tokens
    ):
        return DX11Class.VASC
    if (
        "inflam" in s
        or "dermatitis" in s
        or "folliculitis" in s
        or "psoriasis" in s
        or "psoriasiform" in s
        or "prurigo" in s
        or "arthropod" in s
        or "graft versus host" in s
        or "infectious" in s
        or "inf" in tokens
    ):
        return DX11Class.INF
    if (
        "melanosis" in s
        or "verruca" in s
        or "cyst" in s
        or "acrochordon" in s
        or "neurofibroma" in s
        or "poroma" in s
        or "lipoma" in s
        or "molluscum" in s
        or "scar" in s
        or "keloid" in s
        or "hyperplasia" in s
        or "fibrokeratoma" in s
        or "fibrous papule" in s
        or "acanthosis" in s
        or s.startswith("benign-other")
        or s.startswith("benign- other")
    ):
        return DX11Class.BEN_OTH
    return None


def _is_histopathology(raw: object) -> bool:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return False
    s = str(raw).strip().lower()
    return any(tok in s for tok in ("histo", "biopsy", "excision", "pathol"))


def _build_image_lookup(root: Path) -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    if not root.exists():
        return lookup
    images_root = root / "images"
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            rel_root = p.relative_to(root).as_posix()
            lookup.setdefault(rel_root, p)
            lookup.setdefault(rel_root.lower(), p)
            if images_root.exists() and p.is_relative_to(images_root):
                rel_img = p.relative_to(images_root).as_posix()
                lookup.setdefault(rel_img, p)
                lookup.setdefault(rel_img.lower(), p)
            lookup.setdefault(p.name, p)
            lookup.setdefault(p.name.lower(), p)
            lookup.setdefault(p.stem, p)
            lookup.setdefault(p.stem.lower(), p)
            if p.stem.lower().endswith("_cropped"):
                base_stem = p.stem[:-8]
                lookup.setdefault(base_stem, p)
                lookup.setdefault(base_stem.lower(), p)
    return lookup


def _resolve_image_path(root: Path, ref: object, lookup: dict[str, Path]) -> Optional[Path]:
    if ref is None or (isinstance(ref, float) and np.isnan(ref)):
        return None
    s = str(ref).strip().replace("\\", "/")
    if not s:
        return None
    for candidate in (root / s, root / "images" / s):
        if candidate.exists() and candidate.is_file():
            return candidate
    for key in (s, s.lower()):
        if key in lookup:
            return lookup[key]
    stem = Path(s).stem
    return (
        lookup.get(stem)
        or lookup.get(stem.lower())
        or lookup.get(stem.lower().removesuffix("_cropped"))
    )


def _extract_monet_json(row: pd.Series) -> Optional[str]:
    monet: dict[str, float] = {}
    for col, val in row.items():
        col_l = str(col).lower()
        if not col_l.startswith("monet"):
            continue
        if pd.isna(val):
            continue
        if "pigment" in col_l:
            monet["pigmentation"] = float(val)
            continue
        for key in MONET_FEATURE_KEYS:
            if any(part in col_l for part in key.split("_")[:2]):
                monet[key] = float(val)
                break
    return json.dumps(monet, sort_keys=True) if monet else None


def _parse_milk10k(raw_dir: Path) -> list[_RawLesionRecord]:
    ds_dir = raw_dir / "milk10k"
    if not ds_dir.exists():
        return []

    s3_meta = ds_dir / "MILK10k_Training_Metadata.csv"
    if s3_meta.exists():
        df = pd.read_csv(s3_meta)
        supp_csv = ds_dir / "MILK10k_Training_Supplement.csv"
        if supp_csv.exists():
            supp_df = pd.read_csv(supp_csv)
            supp_cols = [c for c in ("isic_id", "diagnosis_full", "diagnosis_confirm_type") if c in supp_df.columns]
            if "isic_id" in supp_cols and len(supp_cols) > 1:
                df = df.merge(supp_df[supp_cols], on="isic_id", how="left")
        gt_csv = ds_dir / "MILK10k_Training_GroundTruth.csv"
        if gt_csv.exists():
            gt_df = pd.read_csv(gt_csv)
            gt_cols = [
                c
                for c in ("AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC")
                if c in gt_df.columns
            ]
            if gt_cols and "lesion_id" in gt_df.columns:
                gt_df = gt_df.copy()
                gt_df["dx_11class"] = gt_df[gt_cols].idxmax(axis=1).astype(str).str.lower()
                df = df.merge(gt_df[["lesion_id", "dx_11class"]], on="lesion_id", how="left")
    else:
        csvs = [
            p
            for p in sorted(ds_dir.rglob("*.csv"))
            if p.name == "metadata.csv" or "milk" in p.name.lower()
        ]
        if not csvs:
            return []
        df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)

    lookup = _build_image_lookup(ds_dir)
    grouped: dict[str, list[pd.Series]] = {}
    for _, row in df.iterrows():
        lid = str(row.get("lesion_id") or row.get("isic_id"))
        grouped.setdefault(lid, []).append(row)

    records: list[_RawLesionRecord] = []
    for lid, rows in grouped.items():
        derm_path: Optional[Path] = None
        clin_path: Optional[Path] = None
        derm_row: Optional[pd.Series] = None
        base = rows[0]
        for r in rows:
            img_ref = r.get("isic_id") or r.get("image_id") or r.get("filename")
            img_path = _resolve_image_path(ds_dir, img_ref, lookup)
            img_type = str(r.get("image_type") or "").strip().lower()
            if "clin" in img_type or "macro" in img_type:
                clin_path = clin_path or img_path
            else:
                if img_path is not None and derm_row is None:
                    derm_row = r
                derm_path = derm_path or img_path

        if derm_path is not None and clin_path is not None:
            modality = Modality.PAIRED
        elif derm_path is not None:
            modality = Modality.DERMOSCOPIC
        elif clin_path is not None:
            modality = Modality.CLINICAL
        else:
            continue

        raw_pid = base.get("patient_id")
        has_pid = pd.notna(raw_pid) and str(raw_pid).strip() != ""
        site = _normalize_site(
            base.get("anatom_site_general")
            or base.get("anatomical_site")
            or base.get("site")
            or base.get("anatom_site_1")
        )
        dx11 = _map_dx_to_11class(
            base.get("dx_11class") or base.get("diagnosis_2") or base.get("diagnosis") or base.get("diagnosis_full")
        )
        mal_raw = base.get("malignancy_binary")
        if pd.notna(mal_raw):
            mal = int(float(mal_raw))
        elif dx11 is not None:
            mal = 1 if dx11 in MALIGNANT_11_CLASSES else 0
        else:
            mal = 1 if str(base.get("benign_malignant", "")).lower() == "malignant" else 0

        tone_val = _parse_int_in_range(
            base.get("skin_tone_class") if "skin_tone_class" in base else base.get("skin_tone"),
            0,
            5,
        )
        confirms = [
            r.get("diagnosis_confirm_type")
            for r in rows
            if pd.notna(r.get("diagnosis_confirm_type")) and str(r.get("diagnosis_confirm_type")).strip()
        ]
        biopsed = True if not confirms else any(_is_histopathology(c) for c in confirms)
        monet_src = derm_row if derm_row is not None else base

        records.append(
            _RawLesionRecord(
                lesion_uid=f"milk10k::{lid}",
                raw_patient_id=str(raw_pid).strip() if has_pid else f"milk10k::{lid}",
                has_explicit_patient_id=has_pid,
                source_dataset="milk10k",
                modality=modality,
                derm_image_path=derm_path,
                clin_image_path=clin_path,
                age=_normalize_age(base.get("age_approx") or base.get("age")),
                sex=_normalize_sex(base.get("sex")),
                anatomical_site=site,
                anatomical_domain=derive_anatomical_domain(site),
                fst_clinician=None,  # Strict anti-shortcut isolation: never map MILK10k tone to FST
                milk_tone_inverted=tone_val,
                biopsy_proven=biopsed,
                malignancy_binary=mal,
                dx_11class=dx11,
                monet_json=_extract_monet_json(monet_src),
                derm7pt_json=None,
                braaff_json=None,
                has_ruler_label=False,
            )
        )
    return records


def _parse_bald(raw_dir: Path) -> list[_RawLesionRecord]:
    ds_dir = raw_dir / "bald"
    meta_csv = ds_dir / "isic" / "metadata.csv"
    if not meta_csv.exists():
        return []
    df = pd.read_csv(meta_csv)
    ann_csv = ds_dir / "github_annotations" / "BALD_metadata_with_annotations_isic.csv"
    if ann_csv.exists():
        with ann_csv.open("r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
        sep = ";" if ";" in first_line else ","
        ann_df = pd.read_csv(ann_csv, sep=sep)
        if "isic_id" in ann_df.columns and "isic_id" in df.columns:
            df = df.merge(ann_df, on="isic_id", how="left", suffixes=("", "_ann"))

    lookup = _build_image_lookup(ds_dir)
    braaff_count_map = {
        "irregular_blotch": "irregular_blotch_count",
        "parallel_ridge_pattern": "par_ridge_count",
        "asymmetry_structures": "asy_struct_count",
        "asymmetry_colors": "asy_color_count",
        "parallel_furrow_pattern": "par_furrows_count",
        "fibrillar_pattern": "fib_pattern_count",
    }

    records: list[_RawLesionRecord] = []
    for _, row in df.iterrows():
        isic_id = str(row.get("isic_id")).strip()
        derm_path = _resolve_image_path(ds_dir, isic_id, lookup)
        if derm_path is None:
            continue

        site = _normalize_site(
            row.get("site")
            or row.get("anatom_site_3")
            or row.get("anatom_site_general")
            or row.get("anatomical_site"),
            default_site=AnatomicalSite.SOLE,
        )
        bm = str(
            row.get("benign_malignant")
            or row.get("diagnosis_1")
            or row.get("diagnosis_ann")
            or row.get("diagnosis")
            or ""
        ).lower()
        bm_tokens = set(re.findall(r"[a-z0-9]+", bm))
        mal = 1 if ("malignan" in bm or "melanoma" in bm or "mel" in bm_tokens) else 0
        dx11 = DX11Class.MEL if mal == 1 else DX11Class.NV

        num_rated = row.get("num_rated")
        n_raters = float(num_rated) if pd.notna(num_rated) and float(num_rated) > 0 else 0.0
        braaff: dict[str, float] = {}
        for k in BRAAFF_FEATURE_KEYS:
            if k in row and pd.notna(row[k]):
                braaff[k] = int(float(row[k]))
            else:
                cnt_col = braaff_count_map.get(k)
                if cnt_col and cnt_col in row and pd.notna(row[cnt_col]) and n_raters > 0.0:
                    braaff[k] = round(min(max(float(row[cnt_col]) / n_raters, 0.0), 1.0), 4)

        confirm = row.get("diagnosis_confirm_type")
        biopsed = True if confirm is None or pd.isna(confirm) else _is_histopathology(confirm)

        records.append(
            _RawLesionRecord(
                lesion_uid=f"bald::{isic_id}",
                raw_patient_id=f"bald::{isic_id}",
                has_explicit_patient_id=False,
                source_dataset="bald",
                modality=Modality.DERMOSCOPIC,
                derm_image_path=derm_path,
                clin_image_path=None,
                age=_normalize_age(row.get("age_approx") or row.get("age_ann") or row.get("age")),
                sex=_normalize_sex(row.get("sex")),
                anatomical_site=site,
                anatomical_domain=derive_anatomical_domain(site),
                fst_clinician=None,
                milk_tone_inverted=None,
                biopsy_proven=biopsed,
                malignancy_binary=mal,
                dx_11class=dx11,
                monet_json=None,
                derm7pt_json=None,
                braaff_json=json.dumps(braaff, sort_keys=True) if braaff else None,
                has_ruler_label=False,
            )
        )
    return records


def _parse_derm7pt(raw_dir: Path) -> list[_RawLesionRecord]:
    ds_dir = raw_dir / "derm7pt"
    meta_csv = ds_dir / "meta" / "meta.csv"
    if not meta_csv.exists():
        return []
    df = pd.read_csv(meta_csv)
    lookup = _build_image_lookup(ds_dir)

    records: list[_RawLesionRecord] = []
    for idx, row in df.iterrows():
        case_id = str(row.get("case_num") if pd.notna(row.get("case_num")) else idx).strip()
        derm_path = _resolve_image_path(ds_dir, row.get("derm"), lookup)
        clin_path = _resolve_image_path(ds_dir, row.get("clinic"), lookup)
        if derm_path is not None and clin_path is not None:
            modality = Modality.PAIRED
        elif derm_path is not None:
            modality = Modality.DERMOSCOPIC
        elif clin_path is not None:
            modality = Modality.CLINICAL
        else:
            continue

        site = _normalize_site(row.get("location"))
        dx11 = _map_dx_to_11class(row.get("diagnosis"))
        mal = 1 if (dx11 in MALIGNANT_11_CLASSES) else 0

        def _is_atypical(val: object, positive_words: tuple[str, ...]) -> int:
            s = str(val or "").strip().lower()
            return 1 if any(w in s for w in positive_words) else 0

        d7 = {
            "atypical_pigment_network": _is_atypical(row.get("pigment_network"), ("atypical",)),
            "blue_whitish_veil": _is_atypical(row.get("blue_whitish_veil"), ("present",)),
            "atypical_vascular_structures": _is_atypical(
                row.get("vascular_structures"), ("irregular", "dotted", "linear", "arborizing", "atypical")
            ),
            "irregular_streaks": _is_atypical(row.get("streaks"), ("irregular",)),
            "irregular_dots_globules": _is_atypical(row.get("dots_and_globules"), ("irregular",)),
            "irregular_blotches": _is_atypical(row.get("pigmentation"), ("irregular",)),
            "regression_structures": _is_atypical(row.get("regression_structures"), ("present", "blue", "white")),
        }

        mgmt = str(row.get("management") or "").lower()
        biopsed = True if not mgmt else ("excision" in mgmt or "biopsy" in mgmt or mal == 1)

        records.append(
            _RawLesionRecord(
                lesion_uid=f"derm7pt::{case_id}",
                raw_patient_id=f"derm7pt::{case_id}",
                has_explicit_patient_id=False,
                source_dataset="derm7pt",
                modality=modality,
                derm_image_path=derm_path,
                clin_image_path=clin_path,
                age=_normalize_age(row.get("age")),
                sex=_normalize_sex(row.get("sex")),
                anatomical_site=site,
                anatomical_domain=derive_anatomical_domain(site),
                fst_clinician=None,
                milk_tone_inverted=None,
                biopsy_proven=biopsed,
                malignancy_binary=mal,
                dx_11class=dx11,
                monet_json=None,
                derm7pt_json=json.dumps(d7, sort_keys=True),
                braaff_json=None,
                has_ruler_label=False,
            )
        )
    return records


def _parse_pad_ufes_20(raw_dir: Path) -> list[_RawLesionRecord]:
    ds_dir = raw_dir / "pad_ufes_20"
    meta_csv = ds_dir / "metadata.csv"
    if not meta_csv.exists():
        return []
    df = pd.read_csv(meta_csv)
    lookup = _build_image_lookup(ds_dir)

    # Deduplicate multi-angle smartphone images of the same lesion deterministically
    df = df.sort_values(by=[c for c in ("patient_id", "lesion_id", "img_id") if c in df.columns])
    seen_lesions: set[tuple[str, str]] = set()
    records: list[_RawLesionRecord] = []
    for _, row in df.iterrows():
        pat_id = str(row.get("patient_id")).strip()
        les_id = str(row.get("lesion_id")).strip()
        if (pat_id, les_id) in seen_lesions:
            continue
        clin_path = _resolve_image_path(ds_dir, row.get("img_id"), lookup)
        if clin_path is None:
            continue
        seen_lesions.add((pat_id, les_id))

        site = _normalize_site(row.get("region"))
        dx11 = _map_dx_to_11class(row.get("diagnostic"))
        mal = 1 if (dx11 in MALIGNANT_11_CLASSES) else 0
        fst = _parse_int_in_range(row.get("fitspatrick"), 1, 6)
        biopsed = _parse_bool(row.get("biopsed"), default=False)

        records.append(
            _RawLesionRecord(
                lesion_uid=f"pad_ufes_20::{pat_id}::{les_id}",
                raw_patient_id=pat_id,
                has_explicit_patient_id=True,
                source_dataset="pad_ufes_20",
                modality=Modality.CLINICAL,
                derm_image_path=None,
                clin_image_path=clin_path,
                age=_normalize_age(row.get("age")),
                sex=_normalize_sex(row.get("gender")),
                anatomical_site=site,
                anatomical_domain=derive_anatomical_domain(site),
                fst_clinician=fst,
                milk_tone_inverted=None,
                biopsy_proven=biopsed,
                malignancy_binary=mal,
                dx_11class=dx11,
                monet_json=None,
                derm7pt_json=None,
                braaff_json=None,
                has_ruler_label=False,
            )
        )
    return records


def _parse_tier_b(raw_dir: Path) -> list[_RawLesionRecord]:
    records: list[_RawLesionRecord] = []
    seen_uids: set[str] = set()

    def _append_record(rec: _RawLesionRecord) -> None:
        if rec.lesion_uid not in seen_uids:
            seen_uids.add(rec.lesion_uid)
            records.append(rec)

    # MRA-MIDAS (Paired + clinician FST)
    midas_dir = raw_dir / "mra_midas"
    if midas_dir.exists() and any(midas_dir.rglob("*.csv")):
        lookup = _build_image_lookup(midas_dir)
        for csv_path in sorted(midas_dir.rglob("*.csv")):
            df = pd.read_csv(csv_path)
            if {"file_id", "file_name"} <= set(df.columns):
                continue
            if "midas_record_id" in df.columns:
                if "_unnamed_var" in df.columns:
                    df = df.sort_values("_unnamed_var", kind="stable")

                def _norm_key(v: object) -> str:
                    if v is None:
                        return ""
                    try:
                        if pd.isna(v):
                            return ""
                    except (TypeError, ValueError):
                        pass
                    return str(v).strip().lower()

                for rec_id, grp in df.groupby("midas_record_id", sort=False):
                    rec_id_str = _clean_id(rec_id, "unk")
                    pat_id = f"mra_midas_pat_{rec_id_str}"

                    subgroups: dict[tuple[str, str, str, str, str], list[pd.Series]] = {}
                    for _, r in grp.iterrows():
                        key = (
                            _norm_key(r.get("midas_location")),
                            _norm_key(r.get("midas_iscontrol")),
                            _norm_key(r.get("midas_path")),
                            _norm_key(r.get("length__mm_")),
                            _norm_key(r.get("width__mm_")),
                        )
                        subgroups.setdefault(key, []).append(r)

                    chunks: list[list[pd.Series]] = []
                    for sub_rows in subgroups.values():
                        cur_chunk: list[pd.Series] = []
                        has_dscope = False
                        for r in sub_rows:
                            dist = str(r.get("midas_distance") or "").strip().lower()
                            is_dscope = ("dscope" in dist) or ("derm" in dist)
                            if is_dscope and has_dscope:
                                chunks.append(cur_chunk)
                                cur_chunk = [r]
                                has_dscope = True
                            else:
                                cur_chunk.append(r)
                                if is_dscope:
                                    has_dscope = True
                        if cur_chunk:
                            chunks.append(cur_chunk)

                    resolved_chunks: list[tuple[pd.Series, Optional[Path], Optional[Path], Modality]] = []
                    for chunk in chunks:
                        derm_path: Optional[Path] = None
                        clin_6in: Optional[Path] = None
                        clin_1ft: Optional[Path] = None
                        clin_other: Optional[Path] = None
                        for r in chunk:
                            f_path = _resolve_image_path(midas_dir, r.get("midas_file_name"), lookup)
                            if f_path is None:
                                continue
                            dist = str(r.get("midas_distance") or "").strip().lower()
                            if "dscope" in dist or "derm" in dist:
                                derm_path = derm_path or f_path
                            elif "6in" in dist:
                                clin_6in = clin_6in or f_path
                            elif "1ft" in dist:
                                clin_1ft = clin_1ft or f_path
                            else:
                                clin_other = clin_other or f_path
                        clin_path = clin_6in or clin_1ft or clin_other
                        if derm_path is not None and clin_path is not None:
                            modality = Modality.PAIRED
                        elif derm_path is not None:
                            modality = Modality.DERMOSCOPIC
                        elif clin_path is not None:
                            modality = Modality.CLINICAL
                        else:
                            continue
                        resolved_chunks.append((chunk[0], derm_path, clin_path, modality))

                    multi_lesion = len(resolved_chunks) > 1
                    for lesion_idx, (base, derm_path, clin_path, modality) in enumerate(resolved_chunks):
                        lid = (
                            f"mra_midas::{rec_id_str}::L{lesion_idx}"
                            if multi_lesion
                            else f"mra_midas::{rec_id_str}"
                        )
                        site = _normalize_site(
                            base.get("midas_location") or base.get("anatomical_site") or base.get("site")
                        )
                        is_ctrl = _parse_bool(base.get("midas_iscontrol"), default=False)
                        path_raw = base.get("midas_path")
                        path_clean = (
                            ""
                            if (path_raw is None or (isinstance(path_raw, float) and np.isnan(path_raw)) or pd.isna(path_raw))
                            else str(path_raw).strip().lower()
                        )
                        # NOTE: midas_melanoma is patient-level personal history of melanoma (0 patients vary across lesions),
                        # NOT a lesion-level histopathologic diagnosis; derive biopsy/dx/malignancy strictly from midas_path.
                        biopsed = (not is_ctrl) and (
                            path_clean not in {"", "0", "nan", "none", "<na>"}
                        )
                        dx11 = _map_dx_to_11class(path_raw)
                        if pd.notna(base.get("malignancy_binary")):
                            mal = int(float(base.get("malignancy_binary", 0)))
                        elif path_clean.startswith("malignant") or (dx11 in MALIGNANT_11_CLASSES):
                            mal = 1
                        else:
                            mal = 0

                        _append_record(
                            _RawLesionRecord(
                                lesion_uid=lid,
                                raw_patient_id=pat_id,
                                has_explicit_patient_id=True,
                                source_dataset="mra_midas",
                                modality=modality,
                                derm_image_path=derm_path,
                                clin_image_path=clin_path,
                                age=_normalize_age(base.get("midas_age") or base.get("age")),
                                sex=_normalize_sex(base.get("midas_gender") or base.get("sex")),
                                anatomical_site=site,
                                anatomical_domain=derive_anatomical_domain(site),
                                fst_clinician=_parse_ddi_fst(
                                    base.get("midas_fitzpatrick") or base.get("fst_clinician") or base.get("fst")
                                ),
                                milk_tone_inverted=None,
                                biopsy_proven=biopsed,
                                malignancy_binary=mal,
                                dx_11class=dx11,
                                monet_json=None,
                                derm7pt_json=None,
                                braaff_json=None,
                                has_ruler_label=False,
                            )
                        )
                continue

            for idx, row in df.iterrows():
                lid = str(row.get("lesion_id") or f"row_{idx}").strip()
                pid = str(row.get("patient_id") or lid).strip()
                has_pid = pd.notna(row.get("patient_id"))
                derm_path = _resolve_image_path(midas_dir, row.get("derm_path"), lookup)
                clin_path = _resolve_image_path(midas_dir, row.get("clin_path"), lookup)
                if derm_path is not None and clin_path is not None:
                    modality = Modality.PAIRED
                elif derm_path is not None:
                    modality = Modality.DERMOSCOPIC
                elif clin_path is not None:
                    modality = Modality.CLINICAL
                else:
                    continue
                site = _normalize_site(row.get("anatomical_site") or row.get("site"))
                mal = int(float(row.get("malignancy_binary", 0)))
                _append_record(
                    _RawLesionRecord(
                        lesion_uid=f"mra_midas::{lid}",
                        raw_patient_id=pid,
                        has_explicit_patient_id=has_pid,
                        source_dataset="mra_midas",
                        modality=modality,
                        derm_image_path=derm_path,
                        clin_image_path=clin_path,
                        age=_normalize_age(row.get("age")),
                        sex=_normalize_sex(row.get("sex")),
                        anatomical_site=site,
                        anatomical_domain=derive_anatomical_domain(site),
                        fst_clinician=_parse_int_in_range(row.get("fst_clinician") or row.get("fst"), 1, 6),
                        milk_tone_inverted=None,
                        biopsy_proven=_parse_bool(row.get("biopsy_proven"), default=True),
                        malignancy_binary=mal,
                        dx_11class=_map_dx_to_11class(row.get("dx_11class") or row.get("diagnosis")),
                        monet_json=None,
                        derm7pt_json=None,
                        braaff_json=None,
                        has_ruler_label=False,
                    )
                )

    # DDI (Clinical + grouped skin_tone 12/34/56)
    ddi_dir = raw_dir / "ddi"
    if ddi_dir.exists() and any(ddi_dir.rglob("*.csv")):
        lookup = _build_image_lookup(ddi_dir)
        for csv_path in sorted(ddi_dir.rglob("*.csv")):
            df = pd.read_csv(csv_path)
            if {"file_id", "file_name"} <= set(df.columns):
                continue
            for idx, row in df.iterrows():
                lid = _clean_id(
                    row.get("DDI_ID") if pd.notna(row.get("DDI_ID")) else row.get("lesion_id"),
                    f"row_{idx}",
                )
                clin_path = _resolve_image_path(ddi_dir, row.get("DDI_file") or row.get("image_path"), lookup)
                if clin_path is None:
                    continue
                site = _normalize_site(row.get("site") or row.get("anatomical_site"))
                mal = 1 if _parse_bool(row.get("malignant"), default=False) else 0
                _append_record(
                    _RawLesionRecord(
                        lesion_uid=f"ddi::{lid}",
                        raw_patient_id=f"ddi::{lid}",
                        has_explicit_patient_id=False,
                        source_dataset="ddi",
                        modality=Modality.CLINICAL,
                        derm_image_path=None,
                        clin_image_path=clin_path,
                        age=_normalize_age(row.get("age")),
                        sex=_normalize_sex(row.get("sex")),
                        anatomical_site=site,
                        anatomical_domain=derive_anatomical_domain(site),
                        fst_clinician=_parse_ddi_fst(row.get("skin_tone")),
                        milk_tone_inverted=None,
                        biopsy_proven=True,
                        malignancy_binary=mal,
                        dx_11class=_map_dx_to_11class(row.get("disease")),
                        monet_json=None,
                        derm7pt_json=None,
                        braaff_json=None,
                        has_ruler_label=False,
                    )
                )

    # DDI-2 (Clinical + FST + ruler labels)
    ddi2_dir = raw_dir / "ddi2"
    if ddi2_dir.exists() and any(ddi2_dir.rglob("*.csv")):
        lookup = _build_image_lookup(ddi2_dir)
        for csv_path in sorted(ddi2_dir.rglob("*.csv")):
            df = pd.read_csv(csv_path)
            if {"file_id", "file_name"} <= set(df.columns):
                continue
            has_ruler_col = ("extra_markings" in df.columns) or any(
                "ruler" in str(c).lower() or "marker" in str(c).lower() for c in df.columns
            )
            for idx, row in df.iterrows():
                lid = _clean_id(
                    row.get("photo_id")
                    if pd.notna(row.get("photo_id"))
                    else (row.get("lesion_id") if pd.notna(row.get("lesion_id")) else row.get("DDI_ID")),
                    f"row_{idx}",
                )
                raw_pat = (
                    row.get("deidentified_patient_id")
                    if pd.notna(row.get("deidentified_patient_id"))
                    else row.get("patient_id")
                )
                has_pid = pd.notna(raw_pat) and str(raw_pat).strip() != ""
                pid = f"ddi2_pat_{_clean_id(raw_pat, lid)}" if has_pid else lid
                img_ref = (
                    row.get("image_path")
                    or row.get("DDI_file")
                    or row.get("filename")
                    or (_clean_id(row.get("photo_id"), "") if pd.notna(row.get("photo_id")) else None)
                )
                clin_path = _resolve_image_path(ddi2_dir, img_ref, lookup)
                if clin_path is None:
                    continue
                site = _normalize_site(
                    row.get("anatomical_site_detailed"),
                    default_site=AnatomicalSite.OTHER_CUTANEOUS,
                )
                if site == AnatomicalSite.OTHER_CUTANEOUS:
                    site = _normalize_site(
                        row.get("anatomical_site_general") or row.get("site") or row.get("anatomical_site")
                    )
                if pd.notna(row.get("malignancy")) or pd.notna(row.get("malignancy_binary")):
                    mal = int(float(row.get("malignancy", row.get("malignancy_binary", 0))))
                elif pd.notna(row.get("benign_malignant")):
                    mal = 1 if str(row.get("benign_malignant")).strip().lower() == "malignant" else 0
                else:
                    mal = 1 if _parse_bool(row.get("malignant"), default=False) else 0
                fst_raw = (
                    row.get("fitzpatrick_skin_type")
                    if pd.notna(row.get("fitzpatrick_skin_type"))
                    else (
                        row.get("fst")
                        if pd.notna(row.get("fst"))
                        else (
                            row.get("fst_clinician")
                            if pd.notna(row.get("fst_clinician"))
                            else row.get("skin_tone")
                        )
                    )
                )
                dx11 = (
                    _map_dx_to_11class(row.get("diagnosis_detailed"))
                    or _map_dx_to_11class(row.get("diagnosis_general"))
                    or _map_dx_to_11class(row.get("diagnosis") or row.get("disease"))
                )
                ddi2_qc: dict[str, float] = {}
                if pd.notna(row.get("extra_markings")):
                    em = str(row.get("extra_markings")).strip().lower()
                    ddi2_qc["ruler"] = 1.0 if "ruler" in em else 0.0
                    ddi2_qc["skin_markings_pen_ink_purple_pen"] = (
                        1.0 if any(t in em for t in ("marker", "pen", "ink")) else 0.0
                    )
                elif "has_ruler" in row and pd.notna(row.get("has_ruler")):
                    ddi2_qc["ruler"] = 1.0 if _parse_bool(row.get("has_ruler")) else 0.0

                _append_record(
                    _RawLesionRecord(
                        lesion_uid=f"ddi2::{lid}",
                        raw_patient_id=pid,
                        has_explicit_patient_id=has_pid,
                        source_dataset="ddi2",
                        modality=Modality.CLINICAL,
                        derm_image_path=None,
                        clin_image_path=clin_path,
                        age=_normalize_age(row.get("age")),
                        sex=_normalize_sex(row.get("sex")),
                        anatomical_site=site,
                        anatomical_domain=derive_anatomical_domain(site),
                        fst_clinician=_parse_ddi_fst(fst_raw),
                        milk_tone_inverted=None,
                        biopsy_proven=_parse_bool(row.get("biopsy_proven"), default=True),
                        malignancy_binary=mal,
                        dx_11class=dx11,
                        monet_json=json.dumps(ddi2_qc, sort_keys=True) if ddi2_qc else None,
                        derm7pt_json=None,
                        braaff_json=None,
                        has_ruler_label=has_ruler_col,
                    )
                )
    return records


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _deduplicate_patients(
    records: list[_RawLesionRecord],
    embedding_fn: Callable[[list[Path]], np.ndarray],
) -> list[str]:
    n = len(records)
    uf = _UnionFind(n)

    # 1. Union matching explicit (source_dataset, raw_patient_id)
    explicit_groups: dict[tuple[str, str], int] = {}
    for i, rec in enumerate(records):
        if rec.has_explicit_patient_id:
            key = (rec.source_dataset, rec.raw_patient_id)
            if key in explicit_groups:
                uf.union(i, explicit_groups[key])
            else:
                explicit_groups[key] = i

    # 2. Within-modality image features (derm-to-derm ONLY, clin-to-clin ONLY)
    unique_paths: list[Path] = []
    seen_path_idx: dict[Path, int] = {}
    for rec in records:
        for p in (rec.derm_image_path, rec.clin_image_path):
            if p is not None and p not in seen_path_idx:
                seen_path_idx[p] = len(unique_paths)
                unique_paths.append(p)

    phashes: dict[Path, int] = {}
    if unique_paths:
        def _hash_one(p: Path) -> tuple[Path, int]:
            return p, compute_phash_int(_load_rgb_fast(p, max_side=512))

        with ThreadPoolExecutor(max_workers=8) as pool:
            for p, h_val in pool.map(_hash_one, unique_paths):
                phashes[p] = h_val

    embs = embedding_fn(unique_paths)
    if len(embs) != len(unique_paths):
        raise ValueError("embedding_fn must return one vector per supplied image path.")
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_norm = embs / np.clip(norms, 1e-8, None)

    def _compare_modality_slot(slot_attr: str) -> None:
        indices = [i for i, rec in enumerate(records) if getattr(rec, slot_attr) is not None]
        if len(indices) < 2:
            return
        slot_paths = [getattr(records[i], slot_attr) for i in indices]
        slot_hashes = np.array([phashes[p] for p in slot_paths], dtype=np.uint64)
        slot_emb_idx = [seen_path_idx[p] for p in slot_paths]
        slot_mat = embs_norm[slot_emb_idx]
        sim_mat = slot_mat @ slot_mat.T

        for a_pos in range(len(indices) - 1):
            i = indices[a_pos]
            h_i = slot_hashes[a_pos]
            rec_i = records[i]
            xor = np.bitwise_xor(h_i, slot_hashes[a_pos + 1 :])
            dists = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)
            sims = sim_mat[a_pos, a_pos + 1 :]
            cand_offsets = np.where((dists <= 2) | ((dists <= 6) & (sims > 0.90)) | (sims > 0.97))[0]
            for off in cand_offsets:
                b_pos = a_pos + 1 + int(off)
                j = indices[b_pos]
                if uf.find(i) == uf.find(j):
                    continue
                d_val = int(dists[off])
                s_val = float(sims[off])
                if d_val <= 2 or (d_val <= 6 and s_val > 0.90):
                    uf.union(i, j)
                    continue
                rec_j = records[j]
                if (
                    s_val > 0.97
                    and rec_i.anatomical_site == rec_j.anatomical_site
                    and rec_i.sex != Sex.UNKNOWN
                    and rec_i.sex == rec_j.sex
                ):
                    uf.union(i, j)

    _compare_modality_slot("derm_image_path")
    _compare_modality_slot("clin_image_path")

    # 3. Inspect connected components and enforce integrity assertions
    components: dict[int, list[int]] = {}
    for i in range(n):
        components.setdefault(uf.find(i), []).append(i)

    patient_uids = [""] * n
    for comp_indices in components.values():
        ds_to_explicit_pids: dict[str, set[str]] = {}
        has_any_explicit = False
        for idx in comp_indices:
            rec = records[idx]
            if rec.has_explicit_patient_id:
                has_any_explicit = True
                ds_to_explicit_pids.setdefault(rec.source_dataset, set()).add(rec.raw_patient_id)

        # Guard (a): Never merge > 1 distinct explicit patient_uid within the same dataset
        for ds, pids in ds_to_explicit_pids.items():
            if len(pids) > 1:
                raise DuplicateIntegrityError(
                    f"Duplicate chaining merged distinct explicit patient IDs in {ds}: {sorted(pids)}"
                )

        # Guard (b): Synthetic components lacking explicit IDs must have size <= 20
        if not has_any_explicit and len(comp_indices) > 20:
            raise DuplicateIntegrityError(
                f"Synthetic duplicate component exceeded 20 lesions (size={len(comp_indices)})."
            )

        member_key = "|".join(sorted(records[idx].lesion_uid for idx in comp_indices))
        digest = hashlib.sha1(member_key.encode("utf-8")).hexdigest()[:16]
        unified_pid = f"PAT_{digest}"
        for idx in comp_indices:
            patient_uids[idx] = unified_pid

    return patient_uids


def _safe_stratify_targets(raw_targets: list[str], n_splits: int) -> list[str]:
    """Avoid sklearn warnings by backing off sparse (dataset, label) strata to binary label."""
    counts = pd.Series(raw_targets).value_counts().to_dict()
    backed_off = [
        t if counts[t] >= n_splits else f"sparse__{t.rsplit('__', 1)[-1]}"
        for t in raw_targets
    ]
    counts2 = pd.Series(backed_off).value_counts().to_dict()
    if any(v < n_splits for v in counts2.values()):
        return [t.rsplit("__", 1)[-1] for t in raw_targets]
    return backed_off


def _assign_splits(
    records: list[_RawLesionRecord],
    patient_uids: list[str],
    seed: int = 42,
) -> list[str]:
    n = len(records)
    splits = [""] * n

    # Any patient component touching Tier B must stay completely out of Tier A train/val (LODO)
    tier_b_pids = {
        patient_uids[i]
        for i, rec in enumerate(records)
        if rec.source_dataset.lower() in TIER_B_LODO_DATASETS
    }

    tier_a_idx = [i for i in range(n) if patient_uids[i] not in tier_b_pids]
    tier_b_idx = [i for i in range(n) if patient_uids[i] in tier_b_pids]

    if tier_a_idx:
        a_groups = [patient_uids[i] for i in tier_a_idx]
        n_groups = len(set(a_groups))
        n_splits = 20 if n_groups >= 20 else max(2, n_groups)
        raw_y = [f"{records[i].source_dataset}__{records[i].malignancy_binary}" for i in tier_a_idx]
        y_a = _safe_stratify_targets(raw_y, n_splits=n_splits)
        y_counts = pd.Series(y_a).value_counts()
        if int(y_counts.max()) < n_splits:
            splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(tier_a_idx, groups=a_groups)
        else:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(tier_a_idx, y_a, a_groups)
        for fold_idx, (_, test_pos) in enumerate(split_iter):
            if fold_idx < 12:
                sp = "train"
            elif fold_idx < 14:
                sp = "val"
            elif fold_idx < 17:
                sp = "cal"
            else:
                sp = "test"
            for pos in test_pos:
                splits[tier_a_idx[pos]] = sp

    if tier_b_idx:
        b_groups = [patient_uids[i] for i in tier_b_idx]
        if len(set(b_groups)) == 1:
            for i in tier_b_idx:
                splits[i] = "test"
        else:
            raw_yb = [f"{records[i].source_dataset}__{records[i].malignancy_binary}" for i in tier_b_idx]
            y_b = _safe_stratify_targets(raw_yb, n_splits=2)
            sgkf_b = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
            for fold_idx, (_, test_pos) in enumerate(sgkf_b.split(tier_b_idx, y_b, b_groups)):
                sp = "cal" if fold_idx == 0 else "test"
                for pos in test_pos:
                    splits[tier_b_idx[pos]] = sp

    # Biopsy gate: unbiopsied rows landing in cal/test become unbiopsied_aux (never move to train)
    for i, rec in enumerate(records):
        if splits[i] in {"cal", "test"} and not rec.biopsy_proven:
            splits[i] = "unbiopsied_aux"

    return splits


def _load_dermfm_overlap_stems(overlap_dir: Optional[Path]) -> set[str]:
    if overlap_dir is None or not overlap_dir.exists():
        return set()
    stems: set[str] = set()
    for p in overlap_dir.rglob("*"):
        if not p.is_file():
            continue
        lname = p.name.lower()
        if "deduplicated" in lname or lname == "overlap_summary.csv":
            continue
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            cols_to_read: list[str] = []
            if len(df.columns) == 1:
                cols_to_read = list(df.columns)
            else:
                for col in df.columns:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        continue
                    col_l = str(col).lower()
                    if any(tok in col_l for tok in ("image", "img", "file", "isic", "path")) or col_l in {
                        "id",
                        "image_id",
                        "lesion_id",
                        "patient_id",
                    }:
                        cols_to_read.append(col)
                if not cols_to_read:
                    for col in df.columns:
                        if pd.api.types.is_numeric_dtype(df[col]):
                            continue
                        sample_vals = df[col].dropna().astype(str).head(10).tolist()
                        if any(
                            any(v.lower().endswith(ext) for ext in IMAGE_EXTENSIONS)
                            or v.startswith(("ISIC_", "PAT_"))
                            for v in sample_vals
                        ):
                            cols_to_read.append(col)
            for col in cols_to_read:
                for val in df[col].dropna().astype(str):
                    cleaned = val.strip()
                    if cleaned:
                        stems.add(Path(cleaned).stem)
        elif p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for item in obj:
                    stems.add(Path(str(item).strip()).stem)
        elif p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    stems.add(Path(line.strip()).stem)
    return stems


def verify_master_index_invariants(df: pd.DataFrame) -> None:
    split_pids = {
        sp: set(df.loc[df["split"] == sp, "patient_uid"])
        for sp in ("train", "val", "cal", "test", "unbiopsied_aux")
    }
    for idx_a, s_a in enumerate(("train", "val", "cal", "test")):
        for s_b in ("train", "val", "cal", "test")[idx_a + 1 :]:
            overlap = split_pids[s_a] & split_pids[s_b]
            if overlap:
                raise AssertionError(f"Cross-split patient leakage between {s_a} and {s_b}: {overlap}")
    if split_pids["train"] & split_pids["unbiopsied_aux"]:
        raise AssertionError("Patient leakage between train and unbiopsied_aux.")
    if split_pids["val"] & split_pids["unbiopsied_aux"]:
        raise AssertionError("Patient leakage between val and unbiopsied_aux.")

    eval_rows = df[df["split"].isin(["cal", "test"])]
    if not eval_rows.empty and not bool((eval_rows["biopsy_proven"] == True).all()):  # noqa: E712
        raise AssertionError("Unbiopsied row found in cal/test.")

    tier_b_rows = df[df["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)]
    if not tier_b_rows.empty and set(tier_b_rows["split"]).intersection({"train", "val"}):
        raise AssertionError("Tier B LODO dataset leaked into train/val.")

    milk_rows = df[df["source_dataset"] == "milk10k"]
    if not milk_rows.empty and milk_rows["fst_clinician"].notna().any():
        raise AssertionError("MILK10k row populated fst_clinician.")


def build_master_index(
    raw_dir: Path,
    output_parquet: Path,
    overlap_dir: Optional[Path] = None,
    embedding_fn: Optional[Callable[[list[Path]], np.ndarray]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    records: list[_RawLesionRecord] = []
    records.extend(_parse_milk10k(raw_dir))
    records.extend(_parse_bald(raw_dir))
    records.extend(_parse_derm7pt(raw_dir))
    records.extend(_parse_pad_ufes_20(raw_dir))
    records.extend(_parse_tier_b(raw_dir))

    if not records:
        raise ValueError(f"No dataset records discovered under {raw_dir}.")

    embedder = embedding_fn or default_dinov2_embedder
    patient_uids = _deduplicate_patients(records, embedding_fn=embedder)
    splits = _assign_splits(records, patient_uids=patient_uids, seed=seed)

    validated_rows: list[dict[str, object]] = []
    for rec, pid, sp in zip(records, patient_uids, splits):
        model_row = MasterIndexRow(
            lesion_uid=rec.lesion_uid,
            patient_uid=pid,
            has_explicit_patient_id=rec.has_explicit_patient_id,
            source_dataset=rec.source_dataset,
            modality=rec.modality,
            derm_image_path=str(rec.derm_image_path) if rec.derm_image_path else None,
            clin_image_path=str(rec.clin_image_path) if rec.clin_image_path else None,
            age=rec.age,
            sex=rec.sex,
            anatomical_site=rec.anatomical_site,
            anatomical_domain=rec.anatomical_domain,
            fst_clinician=rec.fst_clinician,
            milk_tone_inverted=rec.milk_tone_inverted,
            biopsy_proven=rec.biopsy_proven,
            malignancy_binary=rec.malignancy_binary,  # type: ignore[arg-type]
            dx_11class=rec.dx_11class,
            monet_json=rec.monet_json,
            derm7pt_json=rec.derm7pt_json,
            braaff_json=rec.braaff_json,
            has_ruler_label=rec.has_ruler_label,
            split=sp,  # type: ignore[arg-type]
        )
        validated_rows.append(model_row.model_dump(mode="json"))

    df = pd.DataFrame(validated_rows)
    verify_master_index_invariants(df)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)

    # Pretraining contamination audit against DermFM-Zero SSCD overlap lists
    default_overlap = Path("third_party/DermFM-Zero/data_deduplication/results")
    resolved_overlap_dir = overlap_dir if overlap_dir is not None else default_overlap
    overlap_stems = _load_dermfm_overlap_stems(resolved_overlap_dir)

    flagged_eval_uids: list[str] = []
    if overlap_stems:
        for row in validated_rows:
            if row["split"] not in {"cal", "test"}:
                continue
            row_stems = {
                Path(str(p)).stem
                for p in (row.get("derm_image_path"), row.get("clin_image_path"))
                if p
            }
            if row_stems & overlap_stems:
                flagged_eval_uids.append(str(row["lesion_uid"]))

    overlap_report = {
        "overlap_dir": str(resolved_overlap_dir),
        "overlap_stems_loaded": len(overlap_stems),
        "flagged_eval_lesion_uids": flagged_eval_uids,
    }
    (output_parquet.parent / "dermfm_pretraining_overlaps.json").write_text(
        json.dumps(overlap_report, indent=2),
        encoding="utf-8",
    )
    clean_eval_df = df[~df["lesion_uid"].isin(set(flagged_eval_uids))].copy()
    clean_eval_df.to_parquet(output_parquet.parent / "master_index_clean_eval.parquet", index=False)

    return df


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deduplicated, patient-isolated, LODO-enforced master_index.parquet."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-parquet", type=Path, default=Path("data/processed/master_index.parquet"))
    parser.add_argument("--overlap-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    df = build_master_index(
        raw_dir=args.raw_dir,
        output_parquet=args.output_parquet,
        overlap_dir=args.overlap_dir,
        seed=args.seed,
    )
    print(json.dumps({"total_rows": len(df), "splits": df["split"].value_counts().to_dict()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
