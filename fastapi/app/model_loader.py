import logging
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when an inference request targets a model that failed to load."""


def build_dr_model() -> nn.Module:
    """
    Reconstructs the exact DR MobileNetV2 architecture from training/train_dr.py:
      model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 5))
    """
    model = models.mobilenet_v2(weights=None)
    input_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(input_features, 5),
    )
    return model


def build_dme_model() -> nn.Module:
    """
    Reconstructs the exact DME MobileNetV2 architecture from training/train_dme.py:
      model.classifier[1] = nn.Linear(1280, 2)
    """
    model = models.mobilenet_v2(weights=None)
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, 2)
    return model


def _load_state_dict(model: nn.Module, model_path: Path, device: torch.device) -> nn.Module:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load PyTorch checkpoint from {model_path}: {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"Unexpected checkpoint format in {model_path}: expected a state_dict dictionary."
        )

    try:
        model.load_state_dict(checkpoint, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint {model_path.name} does not match expected MobileNetV2 architecture: {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return model


class ModelRegistry:
    """Holds preloaded DR, DR_UWF, and DME PyTorch models initialized once at startup."""

    def __init__(self, device_name: str = "cpu") -> None:
        self.device = torch.device(device_name)
        self.dr_model: nn.Module | None = None
        self.dr_uwf_model: nn.Module | None = None
        self.dme_model: nn.Module | None = None
        self.dr_error: str | None = None
        self.dr_uwf_error: str | None = None
        self.dme_error: str | None = None

    def load_all(self, dr_path: Path, dme_path: Path, dr_uwf_path: Path | None = None) -> None:
        self.dr_model, self.dr_error = self._try_load("DR", build_dr_model, dr_path)
        self.dme_model, self.dme_error = self._try_load("DME", build_dme_model, dme_path)
        if dr_uwf_path is not None:
            self.dr_uwf_model, self.dr_uwf_error = self._try_load("DR_UWF", build_dr_model, dr_uwf_path)
        else:
            self.dr_uwf_model, self.dr_uwf_error = None, "DR_UWF model path not configured."

    def _try_load(
        self,
        label: str,
        builder,
        model_path: Path,
    ) -> tuple[nn.Module | None, str | None]:
        try:
            model = builder()
            loaded = _load_state_dict(model, model_path, self.device)
            logger.info("%s model loaded successfully from %s on device=%s", label, model_path, self.device)
            return loaded, None
        except Exception as exc:
            logger.error("Failed to load %s model from %s: %s", label, model_path, exc)
            return None, str(exc)

    def get_dr_model(self) -> nn.Module:
        if self.dr_model is None:
            raise ModelNotLoadedError(self.dr_error or "DR model is not loaded.")
        return self.dr_model

    def get_dr_uwf_model(self) -> nn.Module:
        if self.dr_uwf_model is None:
            raise ModelNotLoadedError(self.dr_uwf_error or "DR_UWF model is not loaded.")
        return self.dr_uwf_model

    def get_dme_model(self) -> nn.Module:
        if self.dme_model is None:
            raise ModelNotLoadedError(self.dme_error or "DME model is not loaded.")
        return self.dme_model

    @property
    def is_healthy(self) -> bool:
        return (
            self.dr_model is not None
            and self.dr_uwf_model is not None
            and self.dme_model is not None
        )
