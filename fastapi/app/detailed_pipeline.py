"""
Runtime inference engine for the 3-task Detailed Design screening pipeline:
  Task 1 (Quality) -> Quality gate -> Task 2 (Referable DR top-3 fold ensemble) + Task 3 (DME + TTA)
  -> Screening decision rule: Retake image / Refer to specialist / Normal.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.detailed_arch import (
    EfficientNetB0Binary,
    MLEfficientNetB0Binary,
    ResNet18Binary,
    build_tta_views,
    preprocess_800,
    preprocess_task1_500_to_448,
    preprocess_task1_800_to_448,
)
from app.gradcam import _colorize_cam_rgba
from app.model_loader import ModelNotLoadedError
from app.preprocessing import _DR_TRANSFORM

if TYPE_CHECKING:
    from app.model_loader import ModelRegistry

logger = logging.getLogger(__name__)

# 5-class clinical DR severity table aligned with DeepDRiD grades 0..4
DR_SEVERITY_GRADES: dict[int, tuple[str, str]] = {
    0: ("No apparent DR", "None (Normal)"),
    1: ("Mild NPDR", "Mild (Non-referable)"),
    2: ("Moderate NPDR", "Moderate (Referable)"),
    3: ("Severe NPDR", "Severe (Referable)"),
    4: ("PDR", "Proliferative / Critical (Referable)"),
}


def _is_uwf_spectrum(rgb_image: Image.Image) -> bool:
    """Detects dual-wavelength red+green Optos UWF imagery vs standard color fundus."""
    sample = np.asarray(rgb_image.resize((112, 112)), dtype=np.float32) / 255.0
    r, b = sample[:, :, 0], sample[:, :, 2]
    fg = sample.max(axis=2) > 0.08
    if int(fg.sum()) < 50:
        return False
    blue_fg_mean = float(b[fg].mean())
    rb_ratio = float(r[fg].mean() / (blue_fg_mean + 1e-5))
    return rb_ratio >= 3.0 and blue_fg_mean <= 0.12


class DetailedPipelineRegistry:
    """Loads Task 1, Task 2 (top-3 folds), and Task 3 ensembles once at startup."""

    def __init__(self, device_name: str = "cpu") -> None:
        self.device = torch.device(device_name)
        self.loaded = False
        self.error: str | None = None

        self.t1_eff_800: EfficientNetB0Binary | None = None
        self.t1_eff_500: EfficientNetB0Binary | None = None
        self.t1_ml_eff: MLEfficientNetB0Binary | None = None

        self.t2_resnet: ResNet18Binary | None = None
        self.t2_eff: EfficientNetB0Binary | None = None
        self.t2_ml_eff: MLEfficientNetB0Binary | None = None
        self.t2_top3_folds: list[dict] = []

        self.t3_eff: EfficientNetB0Binary | None = None
        self.t3_ml_eff: MLEfficientNetB0Binary | None = None

    def load(self, detailed_dir: Path) -> None:
        try:
            t1_ckpt = torch.load(detailed_dir / "task1_quality.pth", map_location=self.device, weights_only=True)
            t2_ckpt = torch.load(detailed_dir / "task2_rdr_ensemble.pth", map_location=self.device, weights_only=True)
            t3_ckpt = torch.load(detailed_dir / "task3_dme_ensemble.pth", map_location=self.device, weights_only=True)

            # Task 1 models
            self.t1_eff_800 = EfficientNetB0Binary(pretrained=False)
            self.t1_eff_800.backbone.features.load_state_dict(t1_ckpt["eff_backbone"])
            self.t1_eff_800.backbone.classifier.load_state_dict(t1_ckpt["head_eff_800"])
            self.t1_eff_800.to(self.device).eval()

            self.t1_eff_500 = EfficientNetB0Binary(pretrained=False)
            self.t1_eff_500.backbone.features.load_state_dict(t1_ckpt["eff_backbone"])
            self.t1_eff_500.backbone.classifier.load_state_dict(t1_ckpt["head_eff_500"])
            self.t1_eff_500.to(self.device).eval()

            self.t1_ml_eff = MLEfficientNetB0Binary(pretrained=False)
            self.t1_ml_eff.features.load_state_dict(t1_ckpt["eff_backbone"])
            self.t1_ml_eff.classifier.load_state_dict(t1_ckpt["head_ml_eff"])
            self.t1_ml_eff.to(self.device).eval()

            # Task 2 models (top-3 folds)
            self.t2_resnet = ResNet18Binary(pretrained=False)
            self.t2_resnet.backbone.load_state_dict(t2_ckpt["resnet_state"])
            self.t2_resnet.to(self.device).eval()

            self.t2_eff = EfficientNetB0Binary(pretrained=False)
            self.t2_eff.backbone.features.load_state_dict(t2_ckpt["eff_features_state"])
            self.t2_eff.to(self.device).eval()

            self.t2_ml_eff = MLEfficientNetB0Binary(pretrained=False)
            self.t2_ml_eff.features.load_state_dict(t2_ckpt["eff_features_state"])
            self.t2_ml_eff.to(self.device).eval()

            self.t2_top3_folds = t2_ckpt["top3_folds"]

            # Task 3 models
            self.t3_eff = EfficientNetB0Binary(pretrained=False)
            self.t3_eff.backbone.features.load_state_dict(t3_ckpt["eff_features_state"])
            self.t3_eff.backbone.classifier.load_state_dict(t3_ckpt["head_eff"])
            self.t3_eff.to(self.device).eval()

            self.t3_ml_eff = MLEfficientNetB0Binary(pretrained=False)
            self.t3_ml_eff.features.load_state_dict(t3_ckpt["eff_features_state"])
            self.t3_ml_eff.classifier.load_state_dict(t3_ckpt["head_ml_eff"])
            self.t3_ml_eff.to(self.device).eval()

            self.loaded = True
            self.error = None
            logger.info("Detailed Design 3-task ensemble loaded from %s", detailed_dir)
        except Exception as exc:
            self.loaded = False
            self.error = str(exc)
            logger.warning("Detailed Design pipeline models not loaded from %s: %s", detailed_dir, exc)

    def _compute_binary_gradcam(
        self,
        rgb_image: Image.Image,
        best_fold: dict,
        positive_target: bool,
    ) -> str:
        """Computes Grad-CAM on Task 2 ResNet-18 (backbone.layer4[-1]) for the predicted decision."""
        import base64
        import io
        import torch.nn.functional as F

        model = copy.deepcopy(self.t2_resnet)
        model.backbone.fc.load_state_dict(best_fold["resnet_head"])
        model.to(self.device).eval()

        x = preprocess_800(rgb_image).unsqueeze(0).to(self.device).detach().requires_grad_(True)
        acts: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []

        def fwd_hook(_m: nn.Module, _in: tuple, out: torch.Tensor) -> None:
            acts.append(out)
            out.register_hook(lambda g: grads.append(g))

        handle = model.gradcam_layer.register_forward_hook(fwd_hook)
        try:
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                logit = model(x)
                target = logit if positive_target else -logit
                target.sum().backward()
        finally:
            handle.remove()

        act = acts[0].detach()
        grad = grads[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
        cmin, cmax = float(cam_up.min().item()), float(cam_up.max().item())
        cam_norm = (cam_up - cmin) / (cmax - cmin) if cmax - cmin > 1e-8 else torch.zeros_like(cam_up)

        buf = io.BytesIO()
        _colorize_cam_rgba(cam_norm.cpu().numpy()).save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    def _stage_dr_severity(
        self,
        rgb_image: Image.Image,
        rdr_positive: bool,
        model_registry: ModelRegistry | None,
    ) -> dict:
        """
        Determines 5-class DR grade (0..4) and severity label when Task 1 quality passes,
        keeping the staged grade aligned with Task 2's Referable DR (>= Class 2) decision.
        """
        staging_model = None
        staging_source = None
        if model_registry is not None:
            if _is_uwf_spectrum(rgb_image):
                staging_model = model_registry.dr_uwf_model or model_registry.dr_model
                staging_source = "DR_UWF" if model_registry.dr_uwf_model is not None else "DR"
            else:
                staging_model = model_registry.dr_model or model_registry.dr_uwf_model
                staging_source = "DR" if model_registry.dr_model is not None else "DR_UWF"

        if staging_model is None:
            dr_class = 2 if rdr_positive else 0
            label, severity = DR_SEVERITY_GRADES[dr_class]
            return {
                "dr_positive": rdr_positive,
                "dr_class": dr_class,
                "dr_class_label": label,
                "dr_severity": severity,
                "dr_severity_probabilities": None,
                "dr_staging_source": None,
            }

        x_224 = _DR_TRANSFORM(rgb_image).unsqueeze(0).to(self.device)
        logits = staging_model(x_224)
        probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()
        prob_map = {str(idx): round(float(p), 6) for idx, p in enumerate(probs)}

        # Referable DR corresponds clinically to Moderate NPDR or worse (classes 2, 3, 4);
        # Non-referable corresponds to No apparent DR (0) or Mild NPDR (1).
        candidates = (2, 3, 4) if rdr_positive else (0, 1)
        dr_class = max(candidates, key=lambda idx: probs[idx])
        label, severity = DR_SEVERITY_GRADES[dr_class]
        dr_positive = rdr_positive or (dr_class >= 1)

        return {
            "dr_positive": dr_positive,
            "dr_class": dr_class,
            "dr_class_label": label,
            "dr_severity": severity,
            "dr_severity_probabilities": prob_map,
            "dr_staging_source": staging_source,
        }

    def predict(
        self,
        rgb_image: Image.Image,
        model_registry: ModelRegistry | None = None,
    ) -> dict:
        if not self.loaded:
            raise ModelNotLoadedError(self.error or "Detailed Design pipeline models are not loaded.")

        with torch.inference_mode():
            # Task 1: Quality (448x448)
            x_800_448 = preprocess_task1_800_to_448(rgb_image).unsqueeze(0).to(self.device)
            x_500_448 = preprocess_task1_500_to_448(rgb_image).unsqueeze(0).to(self.device)

            p_q800 = float(torch.sigmoid(self.t1_eff_800(x_800_448)).item())
            p_q500 = float(torch.sigmoid(self.t1_eff_500(x_500_448)).item())
            p_qml = float(torch.sigmoid(self.t1_ml_eff(x_800_448)).item())
            quality_good_prob = (p_q800 + p_q500 + p_qml) / 3.0
            quality_is_good = quality_good_prob >= 0.5

            if not quality_is_good:
                return {
                    "success": True,
                    "model": "DETAILED_PIPELINE",
                    "decision": "Retake image",
                    "predicted_class": 2,
                    "predicted_label": "Retake image (Bad quality)",
                    "confidence": round(1.0 - quality_good_prob, 6),
                    "quality_good_prob": round(quality_good_prob, 6),
                    "quality_is_good": False,
                    "rdr_prob": None,
                    "rdr_positive": None,
                    "dr_positive": None,
                    "dr_class": None,
                    "dr_class_label": None,
                    "dr_severity": None,
                    "dr_severity_probabilities": None,
                    "dr_staging_source": None,
                    "dme_prob": None,
                    "dme_positive": None,
                    "gradcam_layer": "quality_gate",
                    "gradcam_target_class": 2,
                    "gradcam_image": None,
                    "class_probabilities": {
                        "0": round(quality_good_prob, 6),
                        "1": 0.0,
                        "2": round(1.0 - quality_good_prob, 6),
                    },
                }

            # Task 2: Referable DR (800x800, Top 3 of 5 folds)
            x_800 = preprocess_800(rgb_image).unsqueeze(0).to(self.device)
            feat_res = self.t2_resnet.extract_features(x_800)
            feat_ml = self.t2_ml_eff.extract_features(x_800)
            feat_eff = feat_ml[:, -1280:]

            res_head = copy.deepcopy(self.t2_resnet.backbone.fc).to(self.device)
            eff_head = copy.deepcopy(self.t2_eff.backbone.classifier).to(self.device)
            ml_head = copy.deepcopy(self.t2_ml_eff.classifier).to(self.device)

            fold_probs = []
            for fold in self.t2_top3_folds:
                res_head.load_state_dict(fold["resnet_head"])
                eff_head.load_state_dict(fold["eff_head"])
                ml_head.load_state_dict(fold["ml_eff_head"])
                res_head.eval(); eff_head.eval(); ml_head.eval()

                p_res = float(torch.sigmoid(res_head(feat_res)).item())
                p_eff = float(torch.sigmoid(eff_head(feat_eff)).item())
                p_ml = float(torch.sigmoid(ml_head(feat_ml)).item())
                fold_probs.append((p_res + p_eff + p_ml) / 3.0)

            rdr_prob = float(sum(fold_probs) / len(fold_probs))
            rdr_positive = rdr_prob >= 0.5
            dr_stage = self._stage_dr_severity(rgb_image, rdr_positive, model_registry)

            # Task 3: DME (Task 2 initialized weights + 4-view TTA on ML-EfficientNet-B0)
            p_t3_eff = float(torch.sigmoid(self.t3_eff.forward_from_features(feat_eff)).item())
            tta_probs = [
                float(torch.sigmoid(self.t3_ml_eff(view)).item())
                for view in build_tta_views(x_800)
            ]
            p_t3_ml_tta = float(sum(tta_probs) / len(tta_probs))
            dme_prob = (p_t3_eff + p_t3_ml_tta) / 2.0
            dme_positive = dme_prob >= 0.5

        gradcam_image = self._compute_binary_gradcam(
            rgb_image,
            self.t2_top3_folds[0],
            positive_target=rdr_positive or dme_positive,
        )

        if rdr_positive or dme_positive:
            decision: Literal["Refer to specialist", "Normal"] = "Refer to specialist"
            predicted_class = 1
            findings = []
            if rdr_positive:
                findings.append(
                    f"DR Positive - Class {dr_stage['dr_class']} ({dr_stage['dr_class_label']})"
                )
            elif dr_stage["dr_positive"]:
                findings.append(
                    f"DR Mild - Class {dr_stage['dr_class']} ({dr_stage['dr_class_label']})"
                )
            if dme_positive:
                findings.append("DME Positive")
            predicted_label = f"Refer to specialist ({' | '.join(findings)})"
            confidence = max(rdr_prob if rdr_positive else 0.0, dme_prob if dme_positive else 0.0)
        else:
            decision = "Normal"
            predicted_class = 0
            if dr_stage["dr_positive"]:
                predicted_label = (
                    f"Non-referable (DR Class {dr_stage['dr_class']}: {dr_stage['dr_class_label']} | DME Negative)"
                )
            else:
                predicted_label = "Normal (DR Negative | DME Negative)"
            confidence = min(1.0 - rdr_prob, 1.0 - dme_prob)

        return {
            "success": True,
            "model": "DETAILED_PIPELINE",
            "decision": decision,
            "predicted_class": predicted_class,
            "predicted_label": predicted_label,
            "confidence": round(confidence, 6),
            "quality_good_prob": round(quality_good_prob, 6),
            "quality_is_good": True,
            "rdr_prob": round(rdr_prob, 6),
            "rdr_positive": rdr_positive,
            **dr_stage,
            "dme_prob": round(dme_prob, 6),
            "dme_positive": dme_positive,
            "gradcam_layer": "ResNet18 layer4[-1]",
            "gradcam_target_class": predicted_class,
            "gradcam_image": gradcam_image,
            "class_probabilities": {
                "0": round(1.0 - max(rdr_prob, dme_prob), 6),
                "1": round(max(rdr_prob, dme_prob), 6),
            },
        }
