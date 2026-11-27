import base64
import io
import threading
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_LAYER_NAME = "features[-1]"
_MODEL_LOCKS: dict[int, threading.Lock] = {}
_LOCK_REGISTRY_GUARD = threading.Lock()


def _get_model_lock(model: nn.Module) -> threading.Lock:
    key = id(model)
    with _LOCK_REGISTRY_GUARD:
        if key not in _MODEL_LOCKS:
            _MODEL_LOCKS[key] = threading.Lock()
        return _MODEL_LOCKS[key]


def _colorize_cam_rgba(cam_2d: np.ndarray) -> Image.Image:
    """
    Maps a normalized [0, 1] 2D Grad-CAM array to a transparent RGBA heatmap image.
    Matches the UI legend gradient: blue (#2a6fdb) -> yellow (#f2d03a) -> red (#e0321f).
    Low activations stay transparent so the original retinal image remains clear underneath.
    """
    h, w = cam_2d.shape
    v = np.clip(cam_2d, 0.0, 1.0)

    r = np.zeros((h, w), dtype=np.float32)
    g = np.zeros((h, w), dtype=np.float32)
    b = np.zeros((h, w), dtype=np.float32)
    a = np.zeros((h, w), dtype=np.float32)

    low_mask = v < 0.5
    t_low = np.clip(v / 0.5, 0.0, 1.0)
    t_high = np.clip((v - 0.5) / 0.5, 0.0, 1.0)

    # Blue (42, 111, 219) -> Yellow (242, 208, 58)
    r[low_mask] = 42.0 + (242.0 - 42.0) * t_low[low_mask]
    g[low_mask] = 111.0 + (208.0 - 111.0) * t_low[low_mask]
    b[low_mask] = 219.0 + (58.0 - 219.0) * t_low[low_mask]

    # Yellow (242, 208, 58) -> Red (224, 50, 31)
    high_mask = ~low_mask
    r[high_mask] = 242.0 + (224.0 - 242.0) * t_high[high_mask]
    g[high_mask] = 208.0 + (50.0 - 208.0) * t_high[high_mask]
    b[high_mask] = 58.0 + (31.0 - 58.0) * t_high[high_mask]

    # Smooth alpha curve: near-zero background stays subtle/transparent, peaks are vivid
    a = np.where(v < 0.08, v * 250.0, 20.0 + 220.0 * np.power(v, 0.85))
    a = np.clip(a, 0.0, 240.0)

    rgba = np.stack([r, g, b, a], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def compute_logits_and_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
    output_size: tuple[int, int] = (224, 224),
) -> tuple[torch.Tensor, int, str, str]:
    """
    Runs a forward pass and Grad-CAM backward pass against MobileNetV2 `features[-1]`
    for the predicted class (argmax of softmax probabilities).

    Returns:
        (probabilities_tensor, predicted_class, target_layer_name, data_uri_png)
    """
    if not hasattr(model, "features") or len(model.features) == 0:
        raise RuntimeError("Model does not expose MobileNetV2 'features[-1]' layer for Grad-CAM.")

    target_layer = model.features[-1]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    model_lock = _get_model_lock(model)
    with model_lock:
        model.eval()
        hook_handle = target_layer.register_forward_hook(forward_hook)
        try:
            with torch.enable_grad():
                x = input_tensor.to(device).detach().requires_grad_(True)
                model.zero_grad(set_to_none=True)

                logits = model(x)
                probabilities = F.softmax(logits, dim=1).detach()
                predicted_class = int(torch.argmax(probabilities, dim=1).item())

                target_score = logits[0, predicted_class]
                target_score.backward()
        finally:
            hook_handle.remove()
            model.zero_grad(set_to_none=True)

    if not activations or not gradients:
        raise RuntimeError("Failed to capture activations or gradients from features[-1].")

    act = activations[0].detach()
    grad = gradients[0].detach()

    # Global average pooling of gradients over spatial dimensions -> channel weights
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam_upsampled = F.interpolate(
        cam,
        size=output_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    cam_min = float(cam_upsampled.min().item())
    cam_max = float(cam_upsampled.max().item())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam_upsampled - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = torch.zeros_like(cam_upsampled)

    heatmap_image = _colorize_cam_rgba(cam_norm.cpu().numpy())
    buffer = io.BytesIO()
    heatmap_image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    data_uri = f"data:image/png;base64,{encoded}"

    return probabilities, predicted_class, TARGET_LAYER_NAME, data_uri
