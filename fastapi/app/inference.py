from typing import Literal
import torch
import torch.nn as nn

from app.gradcam import compute_logits_and_gradcam
from app.schemas import PredictionResponse

# Verified from training/train_dr.py: numeric diagnosis classes [0, 1, 2, 3, 4]
# No text label names exist in train_dr.py or dataset CSVs, so numeric labels are returned.
DR_CLASS_LABELS: dict[int, str] = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    4: "4",
}

# Verified from DeepDRiD ultra-widefield-training/Readme.txt (grades 0..4)
UWF_DR_CLASS_LABELS: dict[int, str] = {
    0: "No apparent retinopathy",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "PDR",
}

# Verified from training/train_dme.py (line 379: target_names=["Normal", "DME"])
DME_CLASS_LABELS: dict[int, str] = {
    0: "Normal",
    1: "DME",
}


def run_inference(
    model: nn.Module,
    input_tensor: torch.Tensor,
    model_name: Literal["DR", "DR_UWF", "DME"],
    class_labels: dict[int, str],
    device: torch.device,
) -> PredictionResponse:
    """Executes inference and computes MobileNetV2 features[-1] Grad-CAM for the predicted class."""
    probabilities_tensor, predicted_class, gradcam_layer, gradcam_image = compute_logits_and_gradcam(
        model=model,
        input_tensor=input_tensor,
        device=device,
    )
    probabilities = probabilities_tensor.squeeze(0).cpu().tolist()

    confidence = round(float(probabilities[predicted_class]), 6)
    predicted_label = class_labels.get(predicted_class, str(predicted_class))
    class_probabilities = {
        str(idx): round(float(prob), 6)
        for idx, prob in enumerate(probabilities)
    }

    return PredictionResponse(
        success=True,
        model=model_name,
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        confidence=confidence,
        class_probabilities=class_probabilities,
        gradcam_layer=gradcam_layer,
        gradcam_target_class=predicted_class,
        gradcam_image=gradcam_image,
    )
