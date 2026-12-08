from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import time
from urllib.parse import urlparse
import zipfile
from pathlib import Path
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from requests.auth import HTTPBasicAuth

load_dotenv()
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ISIC_COLLECTIONS_URL = "https://api.isic-archive.com/api/v2/collections/?limit=200"
MILK10K_TRAIN_DOI = "10.34970/648456"
MILK10K_BENCHMARK_DOI = "10.34970/262082"
MILK10K_S3_BASE = "https://isic-archive.s3.amazonaws.com/challenges/milk10k"
MILK10K_TRAIN_ZIP_URL = f"{MILK10K_S3_BASE}/MILK10k_Training_Input.zip"
MILK10K_TRAIN_META_URL = f"{MILK10K_S3_BASE}/MILK10k_Training_Metadata.csv"
MILK10K_TRAIN_GT_URL = f"{MILK10K_S3_BASE}/MILK10k_Training_GroundTruth.csv"
MILK10K_TRAIN_SUPP_URL = f"{MILK10K_S3_BASE}/MILK10k_Training_Supplement.csv"
BALD_ISIC_DOI = "10.34970/669187"
BALD_GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/kittler/BALD/main/BALD_metadata_with_annotations_isic.csv"
)
DERM7PT_RELEASE_URL = "https://derm.cs.sfu.ca/files/release_v0.zip"
PAD_UFES_20_HF_BASE = "https://huggingface.co/datasets/shanewei/pad-ufes-20-official-zips/resolve/main"

TIER_B_INSTRUCTIONS: dict[str, dict[str, str]] = {
    "mra_midas": {
        "doi": "10.71718/15nz-jv40",
        "source": "Stanford AIMI / Redivis (MRA-MIDAS)",
        "instructions": "Download approved MRA-MIDAS archive into data/raw/mra_midas/ (metadata CSV + images).",
    },
    "ddi": {
        "doi": "10.71718/kqee-3z39",
        "source": "Stanford AIMI / ddi-dataset.github.io (DDI)",
        "instructions": "Download approved DDI archive into data/raw/ddi/ (ddi_metadata.csv + images/).",
    },
    "ddi2": {
        "doi": "10.57761/pgwn-6b62",
        "source": "Stanford AIMI / Redivis (DDI-2)",
        "instructions": "Download approved DDI-2 archive into data/raw/ddi2/ (metadata CSV + images/).",
    },
}

REDIVIS_DATASETS: dict[str, dict[str, Any]] = {
    "mra_midas": {
        "env_var": "REDIVIS_MRA_MIDAS_REF",
        "doi": "10.71718/15nz-jv40",
        "candidate_refs": [
            "aimi.mra_midas_multimodal_image_dataset_for_ai_based_skin_cancer:dpx2:v1_0",
            "aimi.mra_midas_multimodal_image_dataset_for_ai_based_skin_cancer:dpx2",
        ],
        "archive_tokens": ("mra_midas", "mra-midas", "midas"),
    },
    "ddi": {
        "env_var": "REDIVIS_DDI_REF",
        "doi": "10.71718/kqee-3z39",
        "candidate_refs": [
            "aimi.ddi_diverse_dermatology_images:3r16:v1_0",
            "aimi.ddi_diverse_dermatology_images:3r16",
        ],
        "archive_tokens": ("ddi_", "ddi-", "ddi.zip", "ddi_dataset"),
    },
    "ddi2": {
        "env_var": "REDIVIS_DDI2_REF",
        "doi": "10.57761/pgwn-6b62",
        "candidate_refs": [
            "aimi.ddi2_diverse_dermatology_images_2:6f7f:v1_0",
            "aimi.ddi2_diverse_dermatology_images_2:6f7f",
        ],
        "archive_tokens": ("ddi2", "ddi-2", "ddi_2"),
    },
}


class Derm7ptAuthRequiredError(RuntimeError):
    """Raised when Derm7pt is not cached locally and neither credentials nor archive path exist."""


def _normalize_doi(raw_doi: Optional[str]) -> str:
    if not raw_doi:
        return ""
    cleaned = raw_doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.strip("/")


def resolve_isic_collection_id(
    doi_suffix: str,
    session: Optional[requests.Session] = None,
) -> int:
    """Resolve an ISIC Archive collection integer ID from its DOI suffix."""
    target = _normalize_doi(doi_suffix)
    http = session or requests.Session()
    next_url: Optional[str] = ISIC_COLLECTIONS_URL
    while next_url:
        resp = http.get(next_url, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        for coll in payload.get("results", []):
            if _normalize_doi(coll.get("doi")) == target:
                return int(coll["id"])
        next_url = payload.get("next")
    raise LookupError(f"ISIC collection with DOI '{doi_suffix}' was not found.")


def _isic_env(raw_dir: Path) -> dict[str, str]:
    xdg_root = raw_dir / ".xdg_data"
    xdg_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("XDG_DATA_HOME", str(xdg_root))
    env.setdefault("XDG_CONFIG_HOME", str(xdg_root))
    env.setdefault("XDG_CACHE_HOME", str(xdg_root))
    return env


def _run_isic_download(collection_id: int, out_dir: Path, raw_dir: Path, limit: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    next_url: Optional[str] = (
        f"https://api.isic-archive.com/api/v2/images/search/?collections={collection_id}&limit=100"
    )
    images: list[dict[str, Any]] = []
    while next_url:
        resp = session.get(next_url, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])
        images.extend(results)
        if limit > 0 and len(images) >= limit:
            images = images[:limit]
            break
        next_url = payload.get("next")

    def _dl_one(img: dict[str, Any]) -> dict[str, Any]:
        meta = img.get("metadata") or {}
        acq = meta.get("acquisition") or {}
        clin = meta.get("clinical") or {}
        full_info = (img.get("files") or {}).get("full") or {}
        url = full_info.get("url")
        expected_size = full_info.get("size")
        if url:
            ext = Path(urlparse(url).path).suffix.lstrip(".") or "jpg"
            dest = out_dir / f"{img['isic_id']}.{ext}"
            if not (dest.exists() and expected_size and dest.stat().st_size == int(expected_size)):
                _stream_download(url, dest)
        return {
            "isic_id": img.get("isic_id"),
            "attribution": img.get("attribution"),
            "copyright_license": img.get("copyright_license"),
            **acq,
            **clin,
        }

    with ThreadPoolExecutor(max_workers=10) as pool:
        records = list(pool.map(_dl_one, images))

    extra_fields = sorted(
        {
            k
            for rec in records
            for k in rec.keys()
            if k not in {"isic_id", "attribution", "copyright_license"}
        }
    )
    headers = ["isic_id", "attribution", "copyright_license", *extra_fields]
    with (out_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if not (member_path == dest_resolved or str(member_path).startswith(str(dest_resolved) + os.sep)):
                raise ValueError(f"Blocked unsafe zip path traversal entry: {member.filename}")
        zf.extractall(dest_dir)


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not (member_path == dest_resolved or str(member_path).startswith(str(dest_resolved) + os.sep)):
                raise ValueError(f"Blocked unsafe tar path traversal entry: {member.name}")
        tf.extractall(dest_dir, filter="data")


def _flatten_single_wrapper_dir(dest_dir: Path, expected_rel: str) -> None:
    """If archive extracted into dest_dir/<wrapper>/<expected_rel>, promote contents cleanly."""
    if (dest_dir / expected_rel).exists():
        return
    subdirs = [p for p in dest_dir.iterdir() if p.is_dir() and not p.name.startswith("__MACOSX")]
    if len(subdirs) == 1 and (subdirs[0] / expected_rel).exists():
        wrapper = subdirs[0]
        for item in list(wrapper.iterdir()):
            target = dest_dir / item.name
            if not target.exists():
                shutil.move(str(item), str(target))
        if not any(wrapper.iterdir()):
            wrapper.rmdir()


def _stream_download(
    url: str,
    dest_path: Path,
    auth: Optional[HTTPBasicAuth] = None,
    session: Optional[requests.Session] = None,
    headers: Optional[dict[str, str]] = None,
    retries: int = 3,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            with http.get(url, auth=auth, headers=headers, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with part_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            part_path.replace(dest_path)
            return dest_path
        except Exception as exc:
            last_exc = exc
            part_path.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    assert last_exc is not None
    raise last_exc


def extract_nested_zips(target_dir: Path) -> list[Path]:
    """Unpack nested image zips (e.g. PAD-UFES-20 imgs_part_*.zip) into target_dir/images/."""
    extracted: list[Path] = []
    images_dir = target_dir / "images"
    for nested in sorted(target_dir.rglob("*.zip")):
        if nested.name.startswith("imgs_part_") or "image" in nested.name.lower():
            _safe_extract_zip(nested, images_dir)
        else:
            _safe_extract_zip(nested, target_dir)
        extracted.append(nested)
    return extracted


def fetch_milk10k(raw_dir: Path, limit: int = 0, dry_run: bool = False) -> dict[str, Any]:
    target = raw_dir / "milk10k"
    s3_ready = (
        (target / "MILK10k_Training_Metadata.csv").exists()
        and (target / "MILK10k_Training_GroundTruth.csv").exists()
        and any(target.rglob("*.jpg"))
    )
    train_dir = target / "train_isic"
    bench_dir = target / "benchmark_isic"
    legacy_ready = (train_dir / "metadata.csv").exists() and (bench_dir / "metadata.csv").exists()
    if s3_ready or legacy_ready:
        return {"dataset": "milk10k", "status": "READY", "path": str(target)}
    if dry_run:
        return {
            "dataset": "milk10k",
            "status": "DRY_RUN_PLANNED",
            "dois": [MILK10K_TRAIN_DOI],
            "s3_base": MILK10K_S3_BASE,
            "path": str(target),
        }

    if limit > 0:
        train_id = resolve_isic_collection_id(MILK10K_TRAIN_DOI)
        _run_isic_download(train_id, train_dir, raw_dir, limit=limit)
        return {
            "dataset": "milk10k",
            "status": "DOWNLOADED",
            "collection_ids": [train_id],
            "path": str(target),
        }

    target.mkdir(parents=True, exist_ok=True)
    for fname, url in (
        ("MILK10k_Training_Metadata.csv", MILK10K_TRAIN_META_URL),
        ("MILK10k_Training_GroundTruth.csv", MILK10K_TRAIN_GT_URL),
        ("MILK10k_Training_Supplement.csv", MILK10K_TRAIN_SUPP_URL),
    ):
        dest = target / fname
        if not dest.exists():
            _stream_download(url, dest)

    train_images_dir = target / "train_images"
    if not (train_images_dir.exists() and any(train_images_dir.rglob("*.jpg"))):
        zip_path = target / "MILK10k_Training_Input.zip"
        _stream_download(MILK10K_TRAIN_ZIP_URL, zip_path)
        _safe_extract_zip(zip_path, train_images_dir)
        zip_path.unlink(missing_ok=True)

    return {
        "dataset": "milk10k",
        "status": "DOWNLOADED",
        "source": "isic_s3_challenge",
        "path": str(target),
    }


def fetch_bald(raw_dir: Path, limit: int = 0, dry_run: bool = False) -> dict[str, Any]:
    target = raw_dir / "bald"
    isic_dir = target / "isic"
    ann_csv = target / "github_annotations" / "BALD_metadata_with_annotations_isic.csv"
    if (isic_dir / "metadata.csv").exists() and ann_csv.exists():
        return {"dataset": "bald", "status": "READY", "path": str(target)}
    if dry_run:
        return {
            "dataset": "bald",
            "status": "DRY_RUN_PLANNED",
            "dois": [BALD_ISIC_DOI],
            "annotations_url": BALD_GITHUB_RAW_URL,
            "path": str(target),
        }

    coll_id = resolve_isic_collection_id(BALD_ISIC_DOI)
    _run_isic_download(coll_id, isic_dir, raw_dir, limit=limit)
    _stream_download(BALD_GITHUB_RAW_URL, ann_csv)
    return {
        "dataset": "bald",
        "status": "DOWNLOADED",
        "collection_id": coll_id,
        "path": str(target),
    }


def fetch_derm7pt(
    raw_dir: Path,
    derm7pt_zip: Optional[Path] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    target = raw_dir / "derm7pt"
    if (target / "meta" / "meta.csv").exists():
        return {"dataset": "derm7pt", "status": "READY", "path": str(target)}

    env_archive = os.environ.get("DERM7PT_ARCHIVE_PATH")
    archive_path = Path(derm7pt_zip) if derm7pt_zip is not None else (Path(env_archive) if env_archive else None)
    user = os.environ.get("DERM7PT_USER")
    password = os.environ.get("DERM7PT_PASS")

    if dry_run:
        return {
            "dataset": "derm7pt",
            "status": "DRY_RUN_PLANNED",
            "has_archive": bool(archive_path and archive_path.exists()),
            "has_credentials": bool(user and password),
            "path": str(target),
        }

    if archive_path is not None and archive_path.exists():
        if archive_path.suffix == ".zip":
            _safe_extract_zip(archive_path, target)
        else:
            _safe_extract_tar(archive_path, target)
        _flatten_single_wrapper_dir(target, "meta/meta.csv")
        if not (target / "meta" / "meta.csv").exists():
            raise FileNotFoundError(f"Extracted archive {archive_path} did not contain meta/meta.csv.")
        return {"dataset": "derm7pt", "status": "READY", "path": str(target)}

    if user and password:
        downloaded = _stream_download(
            DERM7PT_RELEASE_URL,
            target / "release_v0.zip",
            auth=HTTPBasicAuth(user, password),
        )
        _safe_extract_zip(downloaded, target)
        _flatten_single_wrapper_dir(target, "meta/meta.csv")
        return {"dataset": "derm7pt", "status": "DOWNLOADED", "path": str(target)}

    raise Derm7ptAuthRequiredError(
        "Derm7pt requires SFU portal registration (CC BY-NC-ND 4.0 at https://derm.cs.sfu.ca/). "
        "Set DERM7PT_USER and DERM7PT_PASS, or pass --derm7pt-zip /path/to/release_v0.zip."
    )


def fetch_pad_ufes_20(raw_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    target = raw_dir / "pad_ufes_20"
    if (target / "metadata.csv").exists() and any(target.rglob("*.png")):
        return {"dataset": "pad_ufes_20", "status": "READY", "path": str(target)}
    if dry_run:
        return {
            "dataset": "pad_ufes_20",
            "status": "DRY_RUN_PLANNED",
            "url": PAD_UFES_20_HF_BASE,
            "path": str(target),
        }

    target.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None

    meta_path = target / "metadata.csv"
    if not meta_path.exists():
        _stream_download(f"{PAD_UFES_20_HF_BASE}/metadata.csv", meta_path, headers=headers)

    images_dir = target / "images"
    for part_name in ("imgs_part_1.zip", "imgs_part_2.zip", "imgs_part_3.zip"):
        zp = target / part_name
        _stream_download(f"{PAD_UFES_20_HF_BASE}/{part_name}", zp, headers=headers)
        _safe_extract_zip(zp, images_dir)
        zp.unlink(missing_ok=True)

    return {"dataset": "pad_ufes_20", "status": "DOWNLOADED", "path": str(target)}


def verify_tier_b_plugin(raw_dir: Path, dataset_name: str) -> dict[str, Any]:
    """Verify manually ingested Stanford AIMI / Redivis Tier B external LODO directories."""
    key = dataset_name.lower()
    if key not in TIER_B_INSTRUCTIONS:
        raise ValueError(f"Unknown Tier B dataset: {dataset_name}")

    target = raw_dir / key
    has_csv = target.exists() and any(target.rglob("*.csv"))
    has_images = target.exists() and any(
        p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in target.rglob("*") if p.is_file()
    )
    info = TIER_B_INSTRUCTIONS[key]
    if has_csv and has_images:
        return {
            "dataset": key,
            "status": "READY",
            "role": "LODO_EXTERNAL_EVAL_ONLY",
            "doi": info["doi"],
            "path": str(target),
        }
    return {
        "dataset": key,
        "status": "MISSING_AWAITING_APPROVAL",
        "role": "LODO_EXTERNAL_EVAL_ONLY",
        "doi": info["doi"],
        "source": info["source"],
        "instructions": info["instructions"],
        "path": str(target),
    }


def _extract_local_tier_b_archives(raw_dir: Path, dataset_name: str) -> None:
    target = raw_dir / dataset_name
    spec = REDIVIS_DATASETS[dataset_name]
    tokens = spec["archive_tokens"]

    candidate_zips: list[Path] = []
    if target.exists():
        candidate_zips.extend(sorted(target.glob("*.zip")))
    stuff_dir = PROJECT_ROOT / "Stuff"
    if stuff_dir.exists():
        for zp in sorted(stuff_dir.glob("*.zip")):
            lname = zp.name.lower()
            if dataset_name == "ddi" and any(t in lname for t in ("ddi2", "ddi-2", "ddi_2")):
                continue
            if any(tok in lname for tok in tokens):
                candidate_zips.append(zp)

    for zp in candidate_zips:
        _safe_extract_zip(zp, target)
    if target.exists():
        extract_nested_zips(target)


def _resolve_redivis_dataset(dataset_name: str):
    import redivis

    spec = REDIVIS_DATASETS[dataset_name]
    override = os.environ.get(spec["env_var"])
    candidates = ([override] if override else []) + list(spec["candidate_refs"])

    for ref in candidates:
        if not ref:
            continue
        try:
            return redivis.dataset(ref).get()
        except Exception:
            continue
    raise LookupError(
        f"Could not locate Redivis dataset for {dataset_name}. Set {spec['env_var']}=owner.dataset_slug."
    )


def fetch_or_verify_tier_b(
    raw_dir: Path,
    dataset_name: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Check local archives / Stuff/ drops, or fetch via REDIVIS_API_TOKEN when configured."""
    key = dataset_name.lower()
    if key not in TIER_B_INSTRUCTIONS:
        raise ValueError(f"Unknown Tier B dataset: {dataset_name}")

    status = verify_tier_b_plugin(raw_dir, key)
    if dry_run:
        return status

    _extract_local_tier_b_archives(raw_dir, key)
    target = raw_dir / key
    in_progress_marker = target / ".redivis_in_progress"
    complete_marker = target / ".redivis_complete.json"
    status = verify_tier_b_plugin(raw_dir, key)
    if status["status"] == "READY" and (
        not os.environ.get("REDIVIS_API_TOKEN")
        or complete_marker.exists()
        or not in_progress_marker.exists()
    ):
        return status

    if os.environ.get("REDIVIS_API_TOKEN"):
        target.mkdir(parents=True, exist_ok=True)
        images_dir = target / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        in_progress_marker.write_text("in_progress\n", encoding="utf-8")
        try:
            ds = _resolve_redivis_dataset(key)
            downloaded_tables: list[str] = []
            expected_file_count = 0
            for table in ds.list_tables():
                table.get()
                props = table.properties or {}
                is_file_index = bool(props.get("isFileIndex"))
                if is_file_index:
                    expected_file_count += int(props.get("numRows") or 0)
                    table.to_directory().download(path=str(images_dir), overwrite=True)
                else:
                    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in table.name)
                    df = table.to_pandas_dataframe(dtype_backend="numpy_nullable")
                    csv_path = target / f"{safe_name}.csv"
                    df.to_csv(csv_path, index=False)
                    downloaded_tables.append(csv_path.name)
            complete_marker.write_text(
                json.dumps(
                    {
                        "qualified_reference": ds.qualified_reference,
                        "tables": downloaded_tables,
                        "expected_files": expected_file_count,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if in_progress_marker.exists():
                in_progress_marker.unlink()
        except Exception as exc:
            logger.error("Redivis API download for %s failed: %s", key, exc)

    return verify_tier_b_plugin(raw_dir, key)


def run_downloads(
    raw_dir: Path,
    datasets: list[str],
    derm7pt_zip: Optional[Path] = None,
    limit: int = 0,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for ds in datasets:
        name = ds.lower()
        if name == "milk10k":
            results.append(fetch_milk10k(raw_dir, limit=limit, dry_run=dry_run))
        elif name == "bald":
            results.append(fetch_bald(raw_dir, limit=limit, dry_run=dry_run))
        elif name == "derm7pt":
            results.append(fetch_derm7pt(raw_dir, derm7pt_zip=derm7pt_zip, dry_run=dry_run))
        elif name == "pad_ufes_20":
            results.append(fetch_pad_ufes_20(raw_dir, dry_run=dry_run))
        elif name in TIER_B_INSTRUCTIONS:
            results.append(fetch_or_verify_tier_b(raw_dir, name, dry_run=dry_run))
        else:
            raise ValueError(f"Unsupported dataset: {ds}")
    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download Tier A public dermatology datasets and verify Tier B LODO plug-ins."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"],
    )
    parser.add_argument("--derm7pt-zip", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    summary = run_downloads(
        raw_dir=args.raw_dir,
        datasets=args.datasets,
        derm7pt_zip=args.derm7pt_zip,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
