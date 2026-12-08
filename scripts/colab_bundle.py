from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from typing import Optional

import pandas as pd
from PIL import Image

ALLOWED_UNPACK_EXACT = frozenset(
    {
        "data/processed/conformal_quantiles.json",
        "data/processed/conformal_pareto.csv",
        "data/processed/retrieval_cutoffs.json",
        "data/processed/tripod_benchmarks.json",
    }
)

SKIP_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".git", ".venv", ".venv312", "venv"})
SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".pyd"})
SKIP_FILE_NAMES = frozenset({".DS_Store", ".env"})


def _is_valid_rel_path(val: object) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and pd.isna(val):
        return False
    return bool(str(val).strip())


def _safe_arc_path(raw_name: str) -> PurePosixPath:
    posix_name = raw_name.replace("\\", "/")
    while posix_name.startswith("./"):
        posix_name = posix_name[2:]
    p = PurePosixPath(posix_name)
    if p.is_absolute() or ".." in p.parts or not posix_name:
        raise ValueError(f"Unsafe tar member path rejected: {raw_name!r}")
    return p


def _should_allow_unpack_member(rel_posix: str) -> bool:
    p = PurePosixPath(rel_posix)
    if rel_posix in ALLOWED_UNPACK_EXACT:
        return True
    if len(p.parts) == 3 and p.parts[0] == "data" and p.parts[1] == "weights":
        return p.name.startswith("v2_") and p.name.endswith(".pt")
    if len(p.parts) == 3 and p.parts[0] == "data" and p.parts[1] == "evidence_bank":
        return bool(p.name)
    if len(p.parts) == 3 and p.parts[0] == "data" and p.parts[1] == "processed":
        if p.name.startswith("predictions_") and p.name.endswith(".parquet"):
            return True
        if p.name.startswith("tripod_benchmarks") and p.name.endswith(".json"):
            return True
    return False


def _resize_one_image(
    orig_rel: str,
    dest_abs: Path,
    project_root: Path,
    image_size: int,
    jpeg_quality: int,
) -> None:
    src = Path(orig_rel)
    if not src.is_absolute():
        src = project_root / src
    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        if rgb.size != (image_size, image_size):
            rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
        rgb.save(dest_abs, format="JPEG", quality=jpeg_quality, optimize=True)


def _tar_code_filter(tarinfo: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
    parts = PurePosixPath(tarinfo.name).parts
    if any(part in SKIP_DIR_NAMES for part in parts):
        return None
    name = PurePosixPath(tarinfo.name).name
    if name in SKIP_FILE_NAMES or name.startswith(".env."):
        return None
    if any(name.endswith(sfx) for sfx in SKIP_SUFFIXES):
        return None
    return tarinfo


def pack_colab_bundles(
    master_parquet: Path = Path("data/processed/master_index.parquet"),
    clean_eval_parquet: Optional[Path] = Path("data/processed/master_index_clean_eval.parquet"),
    output_dir: Path = Path("data/colab_upload"),
    image_size: int = 256,
    jpeg_quality: int = 92,
    project_root: Path = Path("."),
) -> tuple[Path, Path]:
    """Pack resized 256x256 dataset tar + clean code tar.gz for Google Colab Pro."""
    project_root = project_root.resolve()
    master_abs = master_parquet if master_parquet.is_absolute() else (project_root / master_parquet)
    if not master_abs.exists():
        raise FileNotFoundError(f"Master parquet not found: {master_abs}")

    clean_abs: Optional[Path] = None
    if clean_eval_parquet is not None:
        candidate = (
            clean_eval_parquet
            if clean_eval_parquet.is_absolute()
            else (project_root / clean_eval_parquet)
        )
        if candidate.exists():
            clean_abs = candidate

    df_master = pd.read_parquet(master_abs)
    dfs: list[tuple[str, pd.DataFrame]] = [("data/processed/master_index.parquet", df_master.copy())]
    if clean_abs is not None:
        dfs.append(("data/processed/master_index_clean_eval.parquet", pd.read_parquet(clean_abs).copy()))

    unique_paths: set[str] = set()
    for _, frame in dfs:
        for col in ("derm_image_path", "clin_image_path"):
            if col in frame.columns:
                for val in frame[col].tolist():
                    if _is_valid_rel_path(val):
                        unique_paths.add(str(val))

    path_map: dict[str, str] = {}
    for orig in sorted(unique_paths):
        digest = hashlib.sha1(orig.encode("utf-8")).hexdigest()[:16]
        path_map[orig] = f"data/colab_images/{digest}.jpg"

    output_abs = output_dir if output_dir.is_absolute() else (project_root / output_dir)
    output_abs.mkdir(parents=True, exist_ok=True)
    dataset_tar = output_abs / f"colab_dataset_{int(image_size)}.tar"
    code_tar = output_abs / "colab_code_v2.tar.gz"

    with tempfile.TemporaryDirectory(prefix="colab_pack_") as tmp_dir_str:
        staging = Path(tmp_dir_str)
        img_tasks = [
            (orig, staging / rel_out) for orig, rel_out in path_map.items()
        ]
        max_workers = min(8, max(1, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _resize_one_image,
                    orig,
                    dest_abs,
                    project_root,
                    int(image_size),
                    int(jpeg_quality),
                )
                for orig, dest_abs in img_tasks
            ]
            for fut in futures:
                fut.result()

        for rel_parquet, frame in dfs:
            for col in ("derm_image_path", "clin_image_path"):
                if col in frame.columns:
                    frame[col] = frame[col].apply(
                        lambda v: path_map[str(v)] if _is_valid_rel_path(v) else None
                    )
            dest_pq = staging / rel_parquet
            dest_pq.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(dest_pq, index=False)

        overlaps_src = project_root / "data" / "processed" / "dermfm_pretraining_overlaps.json"
        if overlaps_src.exists():
            overlaps_dst = staging / "data" / "processed" / "dermfm_pretraining_overlaps.json"
            overlaps_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(overlaps_src, overlaps_dst)

        with tarfile.open(dataset_tar, "w") as tf:
            for item in sorted(staging.rglob("*")):
                if item.is_file():
                    arcname = item.relative_to(staging).as_posix()
                    tf.add(item, arcname=arcname, recursive=False)

    code_items = [
        "backend",
        "scripts",
        "third_party/DermFM-Zero",
        "pytest.ini",
    ]
    with tarfile.open(code_tar, "w:gz") as tf:
        for rel in code_items:
            src = project_root / rel
            if src.exists():
                tf.add(src, arcname=rel, filter=_tar_code_filter)

    return code_tar, dataset_tar


def unpack_colab_results(
    results_tar: Path,
    project_root: Path = Path("."),
    local_master_parquet: Path = Path("data/processed/master_index.parquet"),
) -> list[Path]:
    """Safely unpack Colab weights/benchmarks/conformal/FAISS artifacts and restore local Mac image paths."""
    project_root = project_root.resolve()
    master_abs = (
        local_master_parquet
        if local_master_parquet.is_absolute()
        else (project_root / local_master_parquet)
    )
    if not master_abs.exists():
        raise FileNotFoundError(f"Local master parquet not found: {master_abs}")
    tar_abs = results_tar if results_tar.is_absolute() else (project_root / results_tar)
    if not tar_abs.exists():
        raise FileNotFoundError(f"Results archive not found: {tar_abs}")

    local_df = pd.read_parquet(master_abs, columns=["lesion_uid", "derm_image_path", "clin_image_path"])
    derm_lookup = dict(zip(local_df["lesion_uid"].astype(str), local_df["derm_image_path"]))
    clin_lookup = dict(zip(local_df["lesion_uid"].astype(str), local_df["clin_image_path"]))

    extracted: list[Path] = []
    with tarfile.open(tar_abs, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            safe_p = _safe_arc_path(member.name)
            rel_posix = safe_p.as_posix()
            if not _should_allow_unpack_member(rel_posix):
                continue
            dest = (project_root / rel_posix).resolve()
            dest.relative_to(project_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh, dest.open("wb") as out_fh:
                shutil.copyfileobj(src_fh, out_fh)
            extracted.append(dest)

    # Restore local Mac raw image paths on prediction parquets
    for path in extracted:
        if path.parent.name == "processed" and path.name.startswith("predictions_") and path.suffix == ".parquet":
            pred_df = pd.read_parquet(path)
            if "lesion_uid" in pred_df.columns:
                uids = pred_df["lesion_uid"].astype(str)
                pred_df["derm_image_path"] = uids.map(derm_lookup)
                pred_df["clin_image_path"] = uids.map(clin_lookup)
                pred_df.to_parquet(path, index=False)

    primary_bench = project_root / "data" / "processed" / "tripod_benchmarks_dermfm_zero.json"
    alias_bench = project_root / "data" / "processed" / "tripod_benchmarks.json"
    if primary_bench.exists():
        shutil.copy2(primary_bench, alias_bench)
        if alias_bench not in extracted:
            extracted.append(alias_bench)

    return extracted


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pack/unpack datasets and LoRA results for Google Colab Pro.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack_p = subparsers.add_parser("pack", help="Build compact code + 256x256 image bundles for Colab Pro.")
    pack_p.add_argument("--master-parquet", type=Path, default=Path("data/processed/master_index.parquet"))
    pack_p.add_argument(
        "--clean-eval-parquet",
        type=Path,
        default=Path("data/processed/master_index_clean_eval.parquet"),
    )
    pack_p.add_argument("--output-dir", type=Path, default=Path("data/colab_upload"))
    pack_p.add_argument("--image-size", type=int, default=256)
    pack_p.add_argument("--jpeg-quality", type=int, default=92)

    unpack_p = subparsers.add_parser("unpack", help="Unpack Colab results archive into local workspace.")
    unpack_p.add_argument("--results-tar", type=Path, required=True)
    unpack_p.add_argument("--project-root", type=Path, default=Path("."))
    unpack_p.add_argument("--local-master-parquet", type=Path, default=Path("data/processed/master_index.parquet"))

    args = parser.parse_args(argv)
    if args.command == "pack":
        code_tar, dataset_tar = pack_colab_bundles(
            master_parquet=args.master_parquet,
            clean_eval_parquet=args.clean_eval_parquet,
            output_dir=args.output_dir,
            image_size=args.image_size,
            jpeg_quality=args.jpeg_quality,
        )
        print(
            f"Packed Colab bundles:\n"
            f"  - Code   : {code_tar} ({code_tar.stat().st_size / (1024 * 1024):.2f} MiB)\n"
            f"  - Dataset: {dataset_tar} ({dataset_tar.stat().st_size / (1024 * 1024):.2f} MiB)"
        )
        return 0

    extracted = unpack_colab_results(
        results_tar=args.results_tar,
        project_root=args.project_root,
        local_master_parquet=args.local_master_parquet,
    )
    print(f"Unpacked {len(extracted)} Colab result files into {Path(args.project_root).resolve()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
