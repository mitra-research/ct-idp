"""
Standalone End-to-End 2.5D DINOv3 ViT-B/16 Comparator for CT-IDP (Live Paper & Hugging Face Release).

Implements the exact end-to-end Vision Transformer comparator reported in the CT-IDP manuscript
(Table 3, Table S3, Table S7: 2.5D tri-slice DINOv3 ViT-B/16 with Global Average Pooling across
slices and 30-finding linear classification head, achieving 0.880 Macro-AUROC on MERLIN-22 vs.
0.897 for quantitative CT-IDP).

Key Engineering & Licensing Design:
  - Instantiates `DINOv3ViTModel` 100% offline from bundled `backbone_config.json` via
    `transformers.AutoConfig` + `AutoModel.from_config(...)`, requiring ZERO runtime access to
    Meta's gated `facebook/dinov3-vitb16-pretrain-lvd1689m` repository.
  - Hosted separately on Hugging Face (`mitra-research/ct-idp-dinov3-vitb16`) under Meta's DINOv3
    License so the core quantitative `ct-idp` package and `merlin-30d-v2` linear weights remain
    100% pure `Apache-2.0`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom as scipy_zoom

from .inference import (
    DISPLAY_NAMES,
    MANUSCRIPT_22_DISEASES,
    SCHEMA_VERSION,
    predict_from_ct_and_masks,
    predict_from_raw_ct,
    validate_ct_nifti,
)

DEFAULT_DINOV3_HF_REPO = "mitra-research/ct-idp-dinov3-vitb16"

IMN_MEAN = (0.485, 0.456, 0.406)
IMN_STD = (0.229, 0.224, 0.225)


def preprocess_ct_for_dinov3(
    ct_path: Union[str, Path],
    body_mask_path: Optional[Union[str, Path]] = None,
    target_spacing_mm: Tuple[float, float, float] = (1.5, 1.5, 3.0),
    target_shape_xyz: Tuple[int, int, int] = (224, 224, 160),
    hu_min: float = -1000.0,
    hu_max: float = 1000.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Preprocess a 3D CT NIfTI scan into the canonical `[1, 1, D=160, H=224, W=224]` normalized
    float32 tensor array expected by the CT-IDP 2.5D tri-slice DINOv3 ViT-B/16 comparator.
    """
    ct_meta = validate_ct_nifti(ct_path)
    nii = nib.as_closest_canonical(nib.load(str(ct_path)))
    vol = np.asarray(nii.dataobj, dtype=np.float32)
    spacing = np.abs(np.diag(nii.affine)[:3]).astype(np.float64)

    bmask: Optional[np.ndarray] = None
    if body_mask_path is not None and Path(body_mask_path).exists():
        b_nii = nib.as_closest_canonical(nib.load(str(body_mask_path)))
        b_arr = np.asarray(b_nii.dataobj)
        if b_arr.shape == vol.shape:
            bmask = (b_arr > 0).astype(np.uint8)

    z1 = spacing / np.asarray(target_spacing_mm, dtype=np.float64)
    if not np.allclose(z1, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z1, order=1, mode="nearest")
        if bmask is not None:
            bmask = scipy_zoom(bmask, z1, order=0, mode="nearest")

    z2 = np.asarray(target_shape_xyz, dtype=np.float64) / np.asarray(vol.shape, dtype=np.float64)
    if not np.allclose(z2, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z2, order=1, mode="nearest")
        if bmask is not None:
            bmask = scipy_zoom(bmask, z2, order=0, mode="nearest")

    vol_norm = ((np.clip(vol, hu_min, hu_max) - hu_min) / (hu_max - hu_min)).astype(np.float32)
    if bmask is not None:
        vol_norm[bmask == 0] = 0.0

    # Permute [X, Y, Z] -> [D=Z, H=Y, W=X] and add [B=1, C=1] dims
    vol_dhw = np.transpose(vol_norm, (2, 1, 0))[None, None, ...].copy()
    prep_info = {
        "input_path": ct_meta["path"],
        "original_shape": ct_meta["native_shape"],
        "original_spacing_mm": ct_meta["spacing_mm"],
        "target_spacing_mm": list(target_spacing_mm),
        "tensor_shape_b1dhw": list(vol_dhw.shape),
        "hu_window": [hu_min, hu_max],
        "body_masked": bmask is not None,
    }
    return vol_dhw, prep_info


def _resolve_dinov3_files(
    repo_or_dir: Optional[Union[str, Path]] = None,
    token: Optional[str] = None,
) -> Tuple[Path, Path, Path, str]:
    target = repo_or_dir or os.environ.get("CT_IDP_DINOV3_DIR") or DEFAULT_DINOV3_HF_REPO
    p = Path(target)
    if p.is_dir():
        cand = p / "dinov3-vitb16" if (p / "dinov3-vitb16" / "model.safetensors").exists() else p
        w_p = cand / "model.safetensors"
        c_p = cand / "config.json"
        b_p = cand / "backbone_config.json"
        for req in (w_p, c_p, b_p):
            if not req.exists():
                raise FileNotFoundError(f"Missing required DINOv3 artifact '{req.name}' in '{cand}'")
        return w_p, c_p, b_p, str(cand.resolve())

    from huggingface_hub import hf_hub_download

    repo_id = str(target)
    c_p = Path(hf_hub_download(repo_id=repo_id, filename="config.json", token=token))
    b_p = Path(hf_hub_download(repo_id=repo_id, filename="backbone_config.json", token=token))
    w_p = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors", token=token))
    return w_p, c_p, b_p, f"hf://{repo_id}"


class CTIDPDINOv3Classifier:
    """
    Standalone 2.5D tri-slice DINOv3 ViT-B/16 + Global Average Pooling CT classifier
    from the CT-IDP manuscript (`mitra-research/ct-idp-dinov3-vitb16`).
    """

    def __init__(
        self,
        torch_module: Any,
        config: Dict[str, Any],
        device: str,
        source_location: str,
    ) -> None:
        self.model = torch_module
        self.config = config
        self.device = device
        self.source_location = source_location
        self.diseases: List[str] = list(config["labels"])

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: Optional[Union[str, Path]] = None,
        device: str = "gpu",
        token: Optional[str] = None,
    ) -> "CTIDPDINOv3Classifier":
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from safetensors.torch import load_file
            from transformers import AutoConfig, AutoModel
        except ImportError as exc:
            raise ImportError(
                "DINOv3 ViT-B/16 inference requires PyTorch, transformers >= 4.56.0, and safetensors. "
                "Install with: pip install 'ct-idp[vit]'"
            ) from exc

        w_p, c_p, b_p, src_loc = _resolve_dinov3_files(repo_or_dir=repo_or_dir, token=token)
        cfg = json.loads(c_p.read_text(encoding="utf-8"))
        b_cfg_dict = json.loads(b_p.read_text(encoding="utf-8"))

        if "dinov3_vit" not in AutoConfig.for_model.__globals__.get("CONFIG_MAPPING", {"dinov3_vit": True}):
            pass
        try:
            mt = b_cfg_dict["model_type"]
            b_cfg = AutoConfig.for_model(mt, **{k: v for k, v in b_cfg_dict.items() if k != "model_type"})
        except Exception as exc:
            raise RuntimeError(
                "Installed `transformers` version does not yet include native `dinov3_vit` support. "
                "Upgrade with: pip install 'transformers>=4.56.0'"
            ) from exc

        class _DINOv3TriSliceGAP(nn.Module):
            def __init__(self, backbone_cfg: Any, num_diseases: int, image_size: int, tri_stride: int) -> None:
                super().__init__()
                self.backbone = AutoModel.from_config(backbone_cfg)
                self.head = nn.Linear(self.backbone.config.hidden_size, num_diseases)
                self.image_size = int(image_size)
                self.tri_stride = int(tri_stride)
                self.register_buffer("_mean", torch.tensor(IMN_MEAN).view(1, 1, 3, 1, 1))
                self.register_buffer("_std", torch.tensor(IMN_STD).view(1, 1, 3, 1, 1))

            def forward(self, image: Any, slice_chunk: int = 32) -> Any:
                B, _, D, H, W = image.shape
                centers = list(range(1, max(2, D - 1), self.tri_stride)) or [D // 2]
                T = len(centers)
                tri = torch.empty(B, T, 3, H, W, device=image.device, dtype=image.dtype)
                for t_idx, c_idx in enumerate(centers):
                    tri[:, t_idx, 0] = image[:, 0, max(0, c_idx - 1)]
                    tri[:, t_idx, 1] = image[:, 0, c_idx]
                    tri[:, t_idx, 2] = image[:, 0, min(D - 1, c_idx + 1)]
                tri = F.interpolate(
                    tri.view(B * T, 3, H, W),
                    size=(self.image_size, self.image_size),
                    mode="bilinear",
                    align_corners=False,
                ).view(B, T, 3, self.image_size, self.image_size)
                tri = (tri - self._mean) / self._std
                tri_flat = tri.view(B * T, 3, self.image_size, self.image_size)

                n_reg = int(getattr(self.backbone.config, "num_register_tokens", 0))
                pooled_chunks = []
                for s0 in range(0, B * T, slice_chunk):
                    out = self.backbone(pixel_values=tri_flat[s0 : s0 + slice_chunk])
                    tokens = out.last_hidden_state[:, 1:, :]
                    if n_reg > 0 and tokens.size(1) > n_reg:
                        tokens = tokens[:, :-n_reg, :]
                    pooled_chunks.append(tokens.mean(dim=1))
                pooled_slices = torch.cat(pooled_chunks, dim=0).view(B, T, -1).mean(dim=1)
                return self.head(pooled_slices)

        resolved_dev = "cuda" if (device in {"gpu", "cuda"} and torch.cuda.is_available()) else "cpu"
        net = _DINOv3TriSliceGAP(
            backbone_cfg=b_cfg,
            num_diseases=int(cfg.get("n_labels", 30)),
            image_size=int(cfg.get("image_size", 224)),
            tri_stride=int(cfg.get("tri_stride", 1)),
        )
        state_dict = load_file(str(w_p))
        net_keys = set(net.state_dict().keys())
        if any(k.startswith("backbone.model.layer.") for k in net_keys) and any(
            k.startswith("backbone.layer.") for k in state_dict
        ):
            state_dict = {
                ("backbone.model.layer." + k[len("backbone.layer.") :] if k.startswith("backbone.layer.") else k): v
                for k, v in state_dict.items()
            }
        net.load_state_dict(state_dict, strict=True)
        net.to(resolved_dev).eval()
        return cls(torch_module=net, config=cfg, device=resolved_dev, source_location=src_loc)

    def predict_ct_array(self, vol_b1dhw: np.ndarray) -> Dict[str, float]:
        import torch

        x = torch.from_numpy(vol_b1dhw).to(self.device, dtype=torch.float32)
        with torch.no_grad():
            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda"):
                    logits = self.model(x)
            else:
                logits = self.model(x)
            probs = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy()
        return {d: round(float(probs[i]), 6) for i, d in enumerate(self.diseases)}


_CACHED_DINOV3: Dict[Tuple[str, str], CTIDPDINOv3Classifier] = {}


def _get_cached_dinov3(model_source: Optional[Union[str, Path]], device: str) -> CTIDPDINOv3Classifier:
    key = (str(model_source or ""), device)
    if key not in _CACHED_DINOV3:
        _CACHED_DINOV3[key] = CTIDPDINOv3Classifier.from_pretrained(repo_or_dir=model_source, device=device)
    return _CACHED_DINOV3[key]


def predict_dinov3_from_ct(
    ct_path: Union[str, Path],
    body_mask_path: Optional[Union[str, Path]] = None,
    case_id: Optional[str] = None,
    model_source: Optional[Union[str, Path]] = None,
    device: str = "gpu",
    disease_subset: str = "manuscript_22",
) -> Dict[str, Any]:
    """
    Standalone DINOv3 ViT-B/16 Comparator Entry Point: Predict the 22 prespecified CT-IDP
    manuscript disease probabilities directly from a raw 3D CT NIfTI volume (~1.5 s on GPU).
    """
    t0 = time.perf_counter()
    resolved_case_id = case_id or Path(ct_path).name.replace(".nii.gz", "").replace(".nii", "")
    vol_b1dhw, prep_info = preprocess_ct_for_dinov3(ct_path=ct_path, body_mask_path=body_mask_path)
    t_prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    clf = _get_cached_dinov3(model_source=model_source, device=device)
    all_probs = clf.predict_ct_array(vol_b1dhw)
    t_pred = time.perf_counter() - t1

    if disease_subset in {"manuscript_22", "all_22"}:
        target_diseases = [d for d in MANUSCRIPT_22_DISEASES if d in all_probs]
    else:
        raise ValueError(f"Unknown disease_subset='{disease_subset}'. Use 'manuscript_22'.")

    return {
        "schema_version": SCHEMA_VERSION,
        "entry_point": "predict_dinov3_from_ct",
        "model_variant": "dinov3-vitb16",
        "model_license": "Meta DINOv3 License (see LICENSE_DINOV3_NOTICE.md)",
        "model_source": clf.source_location,
        "device_used": clf.device,
        "n_cases": 1,
        "disease_subset": disease_subset,
        "diseases_modeled": target_diseases,
        "manuscript_22_diseases": MANUSCRIPT_22_DISEASES,
        "preprocessing": prep_info,
        "timings_s": {
            "preprocess_s": round(t_prep, 3),
            "segmentation_s": 0.0,
            "prediction_s": round(t_pred, 3),
            "total_s": round(time.perf_counter() - t0, 3),
        },
        "cases": [
            {
                "case_id": resolved_case_id,
                "probabilities": {d: all_probs[d] for d in target_diseases},
                "manuscript_22_probabilities": {d: all_probs[d] for d in MANUSCRIPT_22_DISEASES if d in all_probs},
                "explanations": None,
                "interpretability_note": (
                    "End-to-end 2.5D DINOv3 ViT-B/16 Global Average Pooling black-box comparator "
                    "(85.7M parameters; no explicit physical phenotype or additive log-odds decomposition)."
                ),
            }
        ],
    }


def predict_head_to_head_from_ct(
    ct_path: Union[str, Path],
    organ_seg_path: Optional[Union[str, Path]] = None,
    body_mask_path: Optional[Union[str, Path]] = None,
    kidney_cyst_mask_path: Optional[Union[str, Path]] = None,
    case_id: Optional[str] = None,
    device: str = "gpu",
    resample_mm: Optional[float] = 1.5,
    totalseg_fast: bool = False,
    work_dir: Optional[Union[str, Path]] = None,
    ct_idp_model_source: Optional[Union[str, Path]] = None,
    dinov3_model_source: Optional[Union[str, Path]] = None,
    top_k_contributors: int = 5,
) -> Dict[str, Any]:
    """
    Run both published CT-IDP manuscript models side-by-side on the same 3D CT NIfTI scan:
      1. Quantitative `CT-IDP` (`merlin-30d-v2`, 331 physical phenotypes + exact log-odds explanations)
      2. End-to-End `DINOv3 ViT-B/16` (`dinov3-vitb16`, 85.7M-parameter 2.5D tri-slice comparator)
    """
    t0 = time.perf_counter()
    resolved_case_id = case_id or Path(ct_path).name.replace(".nii.gz", "").replace(".nii", "")

    if organ_seg_path is not None:
        quant_res = predict_from_ct_and_masks(
            ct_path=ct_path,
            organ_seg_path=organ_seg_path,
            body_mask_path=body_mask_path,
            kidney_cyst_mask_path=kidney_cyst_mask_path,
            case_id=resolved_case_id,
            model_source=ct_idp_model_source,
            top_k_contributors=top_k_contributors,
        )
    else:
        quant_res = predict_from_raw_ct(
            ct_path=ct_path,
            case_id=resolved_case_id,
            device=device,
            totalseg_fast=totalseg_fast,
            resample_mm=resample_mm,
            work_dir=work_dir,
            model_source=ct_idp_model_source,
            top_k_contributors=top_k_contributors,
        )

    vit_res = predict_dinov3_from_ct(
        ct_path=ct_path,
        body_mask_path=body_mask_path,
        case_id=resolved_case_id,
        model_source=dinov3_model_source,
        device=device,
    )

    q_p22 = quant_res["cases"][0]["manuscript_22_probabilities"]
    v_p22 = vit_res["cases"][0]["manuscript_22_probabilities"]
    comparison_22 = []
    for d in MANUSCRIPT_22_DISEASES:
        top_c = quant_res["cases"][0]["explanations"][d]["top_contributors"]
        comparison_22.append({
            "disease": d,
            "display_name": DISPLAY_NAMES.get(d, d),
            "ct_idp_prob": q_p22[d],
            "dinov3_vit_prob": v_p22[d],
            "delta_prob_ct_idp_minus_dinov3": round(q_p22[d] - v_p22[d], 6),
            "top_physical_driver": top_c[0] if top_c else None,
        })

    return {
        "schema_version": "ct_idp.head_to_head.v1",
        "case_id": resolved_case_id,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "ct_idp_quantitative": quant_res,
        "dinov3_vit_comparator": vit_res,
        "manuscript_22_comparison": comparison_22,
    }
