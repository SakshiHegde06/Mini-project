import io
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DR_INVALID_MESSAGE = "Invalid image: Please upload a retinal fundus image for DR analysis."
DR_UWF_INVALID_MESSAGE = "Invalid image: Please upload an ultra-widefield (UWF) retinal fundus image for UWF DR analysis."
DME_INVALID_MESSAGE = "Invalid image: Please upload an OCT retinal scan for DME analysis."
MIN_IMAGE_DIMENSION = 112


class InvalidImageError(ValueError):
    """Raised when an uploaded file is empty, unsupported, corrupted, or non-retinal."""


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded image exceeds the configured size limit."""


def build_dr_transform() -> transforms.Compose:
    """
    Matches eval_transform in training/train_dr.py:
      Resize((224, 224)) -> ToTensor() -> Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_dme_transform() -> transforms.Compose:
    """
    Matches val_transform in training/train_dme.py:
      Resize((224, 224)) -> ToTensor() -> Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


_DR_TRANSFORM = build_dr_transform()
_DME_TRANSFORM = build_dme_transform()


def validate_and_open_rgb_image(
    image_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    max_bytes: int,
) -> Image.Image:
    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    if len(image_bytes) > max_bytes:
        raise PayloadTooLargeError(
            f"Uploaded image exceeds maximum allowed size of {max_bytes} bytes."
        )

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise InvalidImageError(
                f"Unsupported image file extension '{ext}'. Allowed: JPG, JPEG, PNG, WEBP, BMP."
            )

    if content_type:
        normalized_type = content_type.split(";")[0].strip().lower()
        if normalized_type not in ALLOWED_CONTENT_TYPES:
            raise InvalidImageError(
                f"Unsupported content type '{content_type}'. Please upload a valid image."
            )

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            # Matches Image.open(...).convert("RGB") in both train_dr.py and train_dme.py
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError("Uploaded file is not a valid or readable image.") from exc


def _laplacian_variance(gray: np.ndarray) -> float:
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def validate_image_quality(
    rgb_image: Image.Image,
    min_lap_var: float,
) -> None:
    """
    Rejects poor-quality images (too small, severely blurry, underexposed, or overexposed)
    so unreliable images are discarded before model inference.
    """
    if rgb_image.width < MIN_IMAGE_DIMENSION or rgb_image.height < MIN_IMAGE_DIMENSION:
        raise InvalidImageError(
            f"Poor image quality: Image resolution is too low (minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels)."
        )

    sample = rgb_image.resize((224, 224))
    arr = np.asarray(sample, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    fg_mask = gray > 0.08
    fg_fraction = float(fg_mask.mean())
    if fg_fraction < 0.05:
        raise InvalidImageError(
            "Poor image quality: Image is too dark/underexposed for reliable screening."
        )

    fg_mean = float(gray[fg_mask].mean())
    if fg_mean < 0.12:
        raise InvalidImageError(
            "Poor image quality: Image is too dark/underexposed for reliable screening."
        )
    if fg_mean > 0.82:
        raise InvalidImageError(
            "Poor image quality: Image is overexposed/washed out for reliable screening."
        )

    sharpness = _laplacian_variance(gray)
    if sharpness < min_lap_var:
        raise InvalidImageError(
            "Poor image quality: Image is too blurry or out of focus. Please upload a sharper image."
        )


def validate_dr_fundus_image(rgb_image: Image.Image) -> None:
    """
    Heuristic domain check verifying that the input resembles a color retinal fundus image
    rather than an ordinary photograph (people, cartoons, landscapes, documents) or OCT scan.
    """
    if rgb_image.width < 32 or rgb_image.height < 32:
        raise InvalidImageError(DR_INVALID_MESSAGE)

    sample = rgb_image.resize((224, 224))
    arr = np.asarray(sample, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    hsv = np.asarray(sample.convert("HSV"), dtype=np.float32) / 255.0
    sat, val = hsv[:, :, 1], hsv[:, :, 2]

    foreground = val > 0.08
    if int(foreground.sum()) < 200:
        raise InvalidImageError(DR_INVALID_MESSAGE)

    gray_diff = float((np.abs(r - g).mean() + np.abs(g - b).mean()) / 2.0)
    if gray_diff < 0.02:
        # Rejects grayscale OCT scans, monochrome photos, and B&W documents
        raise InvalidImageError(DR_INVALID_MESSAGE)

    rg_ratio = float(r[foreground].mean() / (g[foreground].mean() + 1e-5))
    rb_ratio = float(r[foreground].mean() / (b[foreground].mean() + 1e-5))
    if rg_ratio < 0.92 or rb_ratio < 1.05:
        raise InvalidImageError(DR_INVALID_MESSAGE)

    pink_frac = float(((r > 0.45) & (b > 0.30) & (r > g + 0.10) & (b > g + 0.05) & foreground).mean())
    blue_frac = float(((b > r + 0.05) & (b > g + 0.02) & foreground).mean())
    green_frac = float(((g > r + 0.05) & (g > b + 0.03) & foreground).mean())
    white_frac = float(((val > 0.88) & (sat < 0.18)).mean())
    blue_fg_mean = float(b[foreground].mean())

    if (
        pink_frac > 0.03
        or blue_frac > 0.12
        or green_frac > 0.18
        or white_frac > 0.08
        or blue_fg_mean > 0.35
    ):
        raise InvalidImageError(DR_INVALID_MESSAGE)

    corners = np.concatenate([
        val[:20, :20].ravel(),
        val[:20, -20:].ravel(),
        val[-20:, :20].ravel(),
        val[-20:, -20:].ravel(),
    ])
    center = val[56:168, 56:168]
    if float(center.mean()) < 0.10 or float(arr.std()) < 0.03:
        raise InvalidImageError(DR_INVALID_MESSAGE)

    if float(corners.mean()) > float(center.mean()) * 0.88:
        raise InvalidImageError(DR_INVALID_MESSAGE)

    validate_image_quality(rgb_image, min_lap_var=0.00012)


def validate_dme_oct_image(rgb_image: Image.Image) -> None:
    """
    Heuristic domain check verifying that the input resembles a grayscale dark-background
    OCT retinal scan rather than a color photograph, fundus image, or white document.
    """
    if rgb_image.width < 32 or rgb_image.height < 32:
        raise InvalidImageError(DME_INVALID_MESSAGE)

    sample = rgb_image.resize((224, 224))
    arr = np.asarray(sample, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    gray_diff = float((np.abs(r - g).mean() + np.abs(g - b).mean()) / 2.0)
    if gray_diff > 0.03:
        raise InvalidImageError(DME_INVALID_MESSAGE)

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    if float(gray.std()) < 0.04:
        raise InvalidImageError(DME_INVALID_MESSAGE)

    white_frac = float((gray > 0.90).mean())
    dark_frac = float((gray < 0.20).mean())
    if white_frac > 0.40 or dark_frac < 0.05:
        raise InvalidImageError(DME_INVALID_MESSAGE)

    validate_image_quality(rgb_image, min_lap_var=0.0004)


def validate_uwf_dr_image(rgb_image: Image.Image) -> None:
    """
    Calibrated on DeepDRiD Optos UWF images (red+green dual-wavelength pseudocolor with
    near-zero blue channel) to reject ordinary photographs, documents, and OCT scans.
    """
    if rgb_image.width < MIN_IMAGE_DIMENSION or rgb_image.height < MIN_IMAGE_DIMENSION:
        raise InvalidImageError(
            f"Poor image quality: Image resolution is too low (minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels)."
        )

    sample = rgb_image.resize((224, 224))
    arr = np.asarray(sample, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    hsv = np.asarray(sample.convert("HSV"), dtype=np.float32) / 255.0
    sat, val = hsv[:, :, 1], hsv[:, :, 2]

    foreground = val > 0.08
    if int(foreground.sum()) < 200:
        raise InvalidImageError(DR_UWF_INVALID_MESSAGE)

    gray_diff = float((np.abs(r - g).mean() + np.abs(g - b).mean()) / 2.0)
    if gray_diff < 0.04:
        raise InvalidImageError(DR_UWF_INVALID_MESSAGE)

    rb_ratio = float(r[foreground].mean() / (b[foreground].mean() + 1e-5))
    blue_fg_mean = float(b[foreground].mean())
    pink_frac = float(((r > 0.45) & (b > 0.30) & (r > g + 0.10) & (b > g + 0.05) & foreground).mean())
    blue_frac = float(((b > r + 0.05) & (b > g + 0.02) & foreground).mean())
    white_frac = float(((val > 0.88) & (sat < 0.18)).mean())

    if (
        rb_ratio < 3.0
        or blue_fg_mean > 0.12
        or pink_frac > 0.02
        or blue_frac > 0.02
        or white_frac > 0.05
    ):
        raise InvalidImageError(DR_UWF_INVALID_MESSAGE)

    validate_image_quality(rgb_image, min_lap_var=0.00015)


def validate_fundus_domain_only(rgb_image: Image.Image) -> Image.Image:
    """
    Domain gate for the 3-task Detailed Design pipeline: rejects non-eye color photos
    (Barbie, landscapes, white documents, OCT grayscale) while allowing dark/blurry
    retinal images to reach Task 1's trained neural quality gate.
    """
    if rgb_image.width < MIN_IMAGE_DIMENSION or rgb_image.height < MIN_IMAGE_DIMENSION:
        raise InvalidImageError(
            f"Poor image quality: Image resolution is too low (minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels)."
        )

    sample = rgb_image.resize((224, 224))
    arr = np.asarray(sample, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    hsv = np.asarray(sample.convert("HSV"), dtype=np.float32) / 255.0
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    foreground = val > 0.05
    if int(foreground.sum()) < 100:
        raise InvalidImageError(DR_UWF_INVALID_MESSAGE)

    gray_diff = float((np.abs(r - g).mean() + np.abs(g - b).mean()) / 2.0)
    if gray_diff < 0.02:
        raise InvalidImageError(DR_UWF_INVALID_MESSAGE)

    pink_frac = float(((r > 0.45) & (b > 0.30) & (r > g + 0.10) & (b > g + 0.05) & foreground).mean())
    blue_frac = float(((b > r + 0.05) & (b > g + 0.02) & foreground).mean())
    white_frac = float(((val > 0.88) & (sat < 0.18)).mean())
    blue_fg_mean = float(b[foreground].mean())

    if pink_frac > 0.03 or blue_frac > 0.12 or white_frac > 0.12 or blue_fg_mean > 0.35:
        raise InvalidImageError(DR_UWF_INVALID_MESSAGE)

    return rgb_image


def preprocess_for_dr(
    image_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    max_bytes: int,
) -> torch.Tensor:
    rgb_image = validate_and_open_rgb_image(image_bytes, filename, content_type, max_bytes)
    validate_dr_fundus_image(rgb_image)
    tensor = _DR_TRANSFORM(rgb_image)
    return tensor.unsqueeze(0)


def preprocess_for_dr_uwf(
    image_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    max_bytes: int,
) -> torch.Tensor:
    rgb_image = validate_and_open_rgb_image(image_bytes, filename, content_type, max_bytes)
    validate_uwf_dr_image(rgb_image)
    tensor = _DR_TRANSFORM(rgb_image)
    return tensor.unsqueeze(0)


def preprocess_for_dme(
    image_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    max_bytes: int,
) -> torch.Tensor:
    rgb_image = validate_and_open_rgb_image(image_bytes, filename, content_type, max_bytes)
    validate_dme_oct_image(rgb_image)
    tensor = _DME_TRANSFORM(rgb_image)
    return tensor.unsqueeze(0)
