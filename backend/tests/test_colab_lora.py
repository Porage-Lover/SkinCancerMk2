from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from backend.core import dependencies as deps_mod
from backend.core.schemas import BackboneId, Sex
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.dual_stream import DOMAIN_TO_ID, SEX_TO_ID, SITE_TO_ID
from scripts import export_predictions as export_mod
from scripts import train_multiview as train_mod
from scripts.colab_bundle import pack_colab_bundles, unpack_colab_results
from scripts.export_predictions import export_predictions
from scripts.train_multiview import train_multiview


def _make_tiny_dataset(root: Path, n_rows: int = 8) -> Path:
    raw_dir = root / "raw_imgs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(n_rows):
        is_paired = idx % 2 == 0
        is_clin_only = idx % 4 == 1
        derm_p = ""
        clin_p = ""
        if is_paired or not is_clin_only:
            p = raw_dir / f"derm_{idx}.png"
            arr = np.full((64, 64, 3), fill_value=(30 + idx * 20) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(p)
            derm_p = str(p)
        if is_paired or is_clin_only:
            p = raw_dir / f"clin_{idx}.png"
            arr = np.full((64, 64, 3), fill_value=(90 + idx * 17) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(p)
            clin_p = str(p)

        modality = "paired" if (derm_p and clin_p) else ("dermoscopic" if derm_p else "clinical")
        rows.append(
            {
                "lesion_uid": f"synth::{idx}",
                "patient_uid": f"pat::{idx}",
                "has_explicit_patient_id": True,
                "source_dataset": "milk10k" if is_paired else "pad_ufes_20",
                "modality": modality,
                "derm_image_path": derm_p if derm_p else None,
                "clin_image_path": clin_p if clin_p else None,
                "age": 40.0 + idx * 3,
                "sex": "female" if idx % 2 == 0 else "male",
                "anatomical_site": "torso",
                "anatomical_domain": "NON_ACRAL_CUTANEOUS",
                "fst_clinician": 2,
                "milk_tone_inverted": None,
                "biopsy_proven": True,
                "malignancy_binary": idx % 2,
                "dx_11class": "mel" if idx % 2 else "nv",
                "monet_json": None,
                "derm7pt_json": json.dumps({"atypical_pigment_network": float(idx % 2)}) if derm_p else None,
                "braaff_json": None,
                "has_ruler_label": False,
                "split": "val" if idx >= n_rows - 2 else "train",
            }
        )
    pq_path = root / "master_index.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)
    return pq_path


@pytest.mark.parametrize("backbone_id", [BackboneId.DINOV2_VITB14, BackboneId.DERMFM_ZERO])
def test_lora_train_export_and_registry_reload_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backbone_id: BackboneId
) -> None:
    torch.manual_seed(7)
    master_pq = _make_tiny_dataset(tmp_path, n_rows=8)
    weights_dir = tmp_path / "weights"

    # Simulate deterministic pretrained base weights even offline (pretrained=False)
    orig_adapter_cls = BackboneAdapter

    def _deterministic_offline_adapter(
        backbone_id: BackboneId, pretrained: bool = True, image_size: int = 224, device=None
    ) -> BackboneAdapter:
        torch.manual_seed(2026)
        return orig_adapter_cls(
            backbone_id=backbone_id,
            pretrained=False,
            image_size=image_size,
            device=torch.device("cpu"),
        )

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(train_mod, "BackboneAdapter", _deterministic_offline_adapter)
    monkeypatch.setattr(export_mod, "BackboneAdapter", _deterministic_offline_adapter)
    monkeypatch.setattr(deps_mod, "BackboneAdapter", _deterministic_offline_adapter)

    ckpt_path = train_multiview(
        master_parquet=master_pq,
        backbone_id=backbone_id,
        output_dir=weights_dir,
        epochs=2,
        batch_size=4,
        lr=1e-2,
        lora_lr=5e-3,
        enable_lora=True,
        lora_r=4,
        pretrained_backbone=False,
        num_workers=0,
    )
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["lora_enabled"] is True
    assert ckpt["lora_r"] == 4
    assert ckpt["lora_alpha"] == 8
    assert ckpt["lora_target_modules"]
    assert ckpt["backbone_lora_state_dict"]
    # Ensure at least one LoRA weight matrix became non-zero during training
    assert any(torch.any(v != 0).item() for v in ckpt["backbone_lora_state_dict"].values())

    pred_pq = tmp_path / f"preds_{backbone_id.value}.parquet"
    export_predictions(
        master_parquet=master_pq,
        checkpoint_path=ckpt_path,
        backbone_id=backbone_id,
        output_parquet=pred_pq,
        batch_size=4,
        pretrained_backbone=False,
        num_workers=0,
    )
    pred_df = pd.read_parquet(pred_pq)
    assert len(pred_df) == 8

    monkeypatch.setattr(deps_mod, "DEFAULT_WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr(deps_mod, "DEFAULT_QUANTILES_PATH", tmp_path / "missing_quantiles.json")
    monkeypatch.setattr(deps_mod, "DEFAULT_EVIDENCE_DIR", tmp_path / "missing_evidence")

    reg = deps_mod.ModelRegistry()
    reg.test_mode = False
    reg.device = torch.device("cpu")
    reg.load_backbone_bundle(backbone_id)
    assert reg.backbone is not None and reg.fusion is not None
    assert reg.backbone.lora_enabled is True

    # Compare predicted probabilities on paired row 0 between export_predictions and reloaded registry
    row0 = pred_df.iloc[0]
    with torch.no_grad():
        derm_pil = Image.open(Path(str(row0["derm_image_path"]))).convert("RGB")
        clin_pil = Image.open(Path(str(row0["clin_image_path"]))).convert("RGB")
        x_d = reg.backbone.preprocess(derm_pil).unsqueeze(0).to(reg.device)
        x_c = reg.backbone.preprocess(clin_pil).unsqueeze(0).to(reg.device)
        c_d, _ = reg.backbone.encode_image(x_d)
        c_c, _ = reg.backbone.encode_image(x_c)
        age_norm = (float(row0["age"]) - 50.0) / 25.0
        sex_key = next(k for k in SEX_TO_ID if k.value == str(row0["sex"]))
        site_key = next(k for k in SITE_TO_ID if k.value == str(row0["anatomical_site"]))
        dom_key = next(k for k in DOMAIN_TO_ID if k.value == str(row0["anatomical_domain"]))
        out = reg.fusion(
            derm_cls=c_d,
            clin_cls=c_c,
            modality_mask=torch.tensor([[1.0, 1.0]], dtype=torch.float32, device=reg.device),
            age_norm=torch.tensor([age_norm], dtype=torch.float32, device=reg.device),
            sex_id=torch.tensor([SEX_TO_ID[sex_key]], dtype=torch.long, device=reg.device),
            site_id=torch.tensor([SITE_TO_ID[site_key]], dtype=torch.long, device=reg.device),
            domain_id=torch.tensor([DOMAIN_TO_ID[dom_key]], dtype=torch.long, device=reg.device),
        )
        reloaded_p_mal = float(reg.fusion.calibrated_malignancy_prob(out["logits_mal"])[0].item())

    reg.unload_all()
    assert np.isclose(float(row0["p_mal"]), reloaded_p_mal, atol=1e-5)


def test_colab_bundle_pack_and_unpack_roundtrip(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    (proj / "backend").mkdir(parents=True)
    (proj / "scripts").mkdir(parents=True)
    (proj / "backend" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "scripts" / "train_multiview.py").write_text("# ok\n", encoding="utf-8")
    (proj / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (proj / "data" / "raw" / "ds").mkdir(parents=True)
    (proj / "data" / "processed").mkdir(parents=True)

    img1 = proj / "data" / "raw" / "ds" / "lesion_1.png"
    img2 = proj / "data" / "raw" / "ds" / "lesion_2.jpg"
    Image.new("RGB", (600, 400), (120, 40, 20)).save(img1)
    Image.new("RGB", (320, 320), (10, 180, 70)).save(img2)

    df = pd.DataFrame(
        [
            {
                "lesion_uid": "ds::1",
                "derm_image_path": "data/raw/ds/lesion_1.png",
                "clin_image_path": "data/raw/ds/lesion_2.jpg",
                "p_mal": 0.85,
            }
        ]
    )
    master_pq = proj / "data" / "processed" / "master_index.parquet"
    clean_pq = proj / "data" / "processed" / "master_index_clean_eval.parquet"
    df[["lesion_uid", "derm_image_path", "clin_image_path"]].to_parquet(master_pq, index=False)
    df[["lesion_uid", "derm_image_path", "clin_image_path"]].to_parquet(clean_pq, index=False)

    upload_dir = proj / "data" / "colab_upload"
    code_tar, dataset_tar = pack_colab_bundles(
        master_parquet=master_pq,
        clean_eval_parquet=clean_pq,
        output_dir=upload_dir,
        image_size=256,
        jpeg_quality=90,
        project_root=proj,
    )
    assert code_tar.exists() and dataset_tar.exists()

    with tarfile.open(code_tar, "r:gz") as tf:
        names = tf.getnames()
        assert "backend/__init__.py" in names
        assert not any(".env" in n for n in names)

    extract_check = tmp_path / "colab_check"
    extract_check.mkdir()
    with tarfile.open(dataset_tar, "r:") as tf:
        tf.extractall(extract_check, filter="data")
    packed_df = pd.read_parquet(extract_check / "data/processed/master_index.parquet")
    packed_derm = str(packed_df.loc[0, "derm_image_path"])
    assert packed_derm.startswith("data/colab_images/") and packed_derm.endswith(".jpg")
    with Image.open(extract_check / packed_derm) as im:
        assert im.size == (256, 256)

    # Simulate Colab results archive and unpack back into proj
    results_src = tmp_path / "colab_results_src"
    (results_src / "data/weights").mkdir(parents=True)
    (results_src / "data/processed").mkdir(parents=True)
    (results_src / "data/evidence_bank").mkdir(parents=True)
    torch.save({"backbone_id": "dermfm_zero"}, results_src / "data/weights/v2_dermfm_zero.pt")
    packed_df["p_mal"] = [0.91]
    packed_df.to_parquet(results_src / "data/processed/predictions_dermfm_zero.parquet", index=False)
    (results_src / "data/processed/tripod_benchmarks_dermfm_zero.json").write_text('{"ok": true}', encoding="utf-8")
    (results_src / "data/processed/conformal_quantiles.json").write_text('{"alpha_fn": 0.05}', encoding="utf-8")
    (results_src / "data/evidence_bank/faiss_dermfm_zero.index").write_bytes(b"idx")

    results_tar = tmp_path / "colab_v2_results.tar.gz"
    with tarfile.open(results_tar, "w:gz") as tf:
        for p in sorted(results_src.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(results_src).as_posix())

    unpacked = unpack_colab_results(
        results_tar=results_tar,
        project_root=proj,
        local_master_parquet=master_pq,
    )
    assert len(unpacked) >= 5
    restored_pred = pd.read_parquet(proj / "data/processed/predictions_dermfm_zero.parquet")
    assert restored_pred.loc[0, "derm_image_path"] == "data/raw/ds/lesion_1.png"
    assert restored_pred.loc[0, "clin_image_path"] == "data/raw/ds/lesion_2.jpg"
    assert (proj / "data/processed/tripod_benchmarks.json").read_text(encoding="utf-8") == '{"ok": true}'

    # Path traversal archive must raise ValueError
    bad_tar = tmp_path / "bad.tar"
    with tarfile.open(bad_tar, "w") as tf:
        ti = tarfile.TarInfo("../evil.txt")
        ti.size = 1
        tf.addfile(ti, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe tar member"):
        unpack_colab_results(bad_tar, project_root=proj, local_master_parquet=master_pq)


def test_colab_notebook_valid_schema_and_python_syntax() -> None:
    nb_path = Path("notebooks/Colab_Pro_LoRA_Training.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"colab_cell_{idx}")
