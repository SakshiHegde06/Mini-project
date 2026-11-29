import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from fastapi.testclient import TestClient

from app.config import FASTAPI_ROOT, Settings
from app.main import create_app


def _to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_fundus_like_png() -> bytes:
    """Creates a synthetic circular warm-orange fundus image for self-contained DR tests."""
    img = Image.new("RGB", (256, 256), (4, 4, 4))
    draw = ImageDraw.Draw(img)
    draw.ellipse((20, 20, 236, 236), fill=(190, 92, 34))
    draw.ellipse((158, 108, 188, 138), fill=(245, 220, 140))
    draw.line((170, 122, 65, 85), fill=(110, 20, 14), width=3)
    draw.line((170, 122, 70, 170), fill=(110, 20, 14), width=3)
    return _to_png_bytes(img)


def _make_oct_like_png() -> bytes:
    """Creates a synthetic grayscale layered OCT-like image for self-contained DME tests."""
    rng = np.random.default_rng(42)
    arr = rng.integers(8, 28, size=(256, 256), dtype=np.uint8)
    arr[115:132, :] = rng.integers(140, 225, size=(17, 256), dtype=np.uint8)
    arr[132:148, :] = rng.integers(85, 140, size=(16, 256), dtype=np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return _to_png_bytes(Image.fromarray(rgb, mode="RGB"))


def _make_barbie_like_png() -> bytes:
    """Creates a bright pink/skin ordinary photograph fixture."""
    img = Image.new("RGB", (256, 256), (255, 105, 180))
    draw = ImageDraw.Draw(img)
    draw.ellipse((70, 50, 186, 175), fill=(245, 200, 175))
    draw.rectangle((0, 0, 256, 45), fill=(255, 240, 248))
    return _to_png_bytes(img)


def _make_landscape_png() -> bytes:
    img = Image.new("RGB", (256, 256), (95, 170, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 135, 256, 256), fill=(65, 145, 55))
    return _to_png_bytes(img)


def _make_document_png() -> bytes:
    img = Image.new("RGB", (256, 256), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((25, 40, 220, 52), fill=(25, 25, 25))
    draw.rectangle((25, 70, 190, 82), fill=(25, 25, 25))
    return _to_png_bytes(img)


def _default_settings(model_dir: Path | None = None, max_bytes: int = 10 * 1024 * 1024) -> Settings:
    return Settings(
        model_dir=model_dir or (FASTAPI_ROOT / "models"),
        dr_model_filename="dr_model.pth",
        dr_uwf_model_filename="dr_uwf_model.pth",
        dme_model_filename="dme_model.pth",
        device="cpu",
        max_image_bytes=max_bytes,
        host="127.0.0.1",
        port=8000,
        cors_allowed_origins=[],
        log_level="INFO",
    )


def test_health_endpoint_loads_real_models():
    app = create_app(_default_settings())
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["device"] == "cpu"
        assert body["models"]["dr_loaded"] is True
        assert body["models"]["dr_uwf_loaded"] is True
        assert body["models"]["dme_loaded"] is True
        assert body["models"]["detailed_pipeline_loaded"] is True


def test_predict_dr_with_real_model():
    app = create_app(_default_settings())
    fundus_bytes = _make_fundus_like_png()
    with TestClient(app) as client:
        response = client.post(
            "/predict/dr",
            files={"file": ("fundus.png", fundus_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["model"] == "DR"
        assert body["predicted_class"] in [0, 1, 2, 3, 4]
        assert body["predicted_label"] == str(body["predicted_class"])
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["gradcam_layer"] == "features[-1]"
        assert body["gradcam_target_class"] == body["predicted_class"]
        assert body["gradcam_image"].startswith("data:image/png;base64,")
        probs = body["class_probabilities"]
        assert set(probs.keys()) == {"0", "1", "2", "3", "4"}
        assert abs(sum(probs.values()) - 1.0) < 1e-4


def test_predict_dme_with_real_model():
    app = create_app(_default_settings())
    oct_bytes = _make_oct_like_png()
    with TestClient(app) as client:
        response = client.post(
            "/predict/dme",
            files={"file": ("oct.png", oct_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["model"] == "DME"
        assert body["predicted_class"] in [0, 1]
        assert body["predicted_label"] == ("Normal" if body["predicted_class"] == 0 else "DME")
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["gradcam_layer"] == "features[-1]"
        assert body["gradcam_target_class"] == body["predicted_class"]
        assert body["gradcam_image"].startswith("data:image/png;base64,")
        probs = body["class_probabilities"]
        assert set(probs.keys()) == {"0", "1"}
        assert abs(sum(probs.values()) - 1.0) < 1e-4


def test_predict_dr_uwf_with_real_model():
    app = create_app(_default_settings())
    # Optos UWF dual-wavelength pseudocolor fixture (red/green with near-zero blue)
    img = Image.new("RGB", (256, 256), (2, 4, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((20, 20, 236, 236), fill=(115, 110, 1))
    draw.ellipse((158, 108, 188, 138), fill=(195, 175, 2))
    draw.line((170, 122, 65, 85), fill=(70, 35, 0), width=3)
    uwf_bytes = _to_png_bytes(img)

    with TestClient(app) as client:
        response = client.post(
            "/predict/dr-uwf",
            files={"file": ("uwf.png", uwf_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["model"] == "DR_UWF"
        assert body["predicted_class"] in [0, 1, 2, 3, 4]
        assert body["predicted_label"] in {
            "No apparent retinopathy",
            "Mild NPDR",
            "Moderate NPDR",
            "Severe NPDR",
            "PDR",
        }
        assert body["gradcam_layer"] == "features[-1]"
        assert body["gradcam_image"].startswith("data:image/png;base64,")


def test_predict_detailed_pipeline_with_real_models():
    app = create_app(_default_settings())
    img = Image.new("RGB", (800, 800), (2, 4, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 60, 740, 740), fill=(125, 110, 4))
    draw.ellipse((500, 340, 600, 440), fill=(210, 185, 8))
    draw.line((540, 390, 200, 280), fill=(70, 35, 0), width=8)
    uwf_bytes = _to_png_bytes(img)

    with TestClient(app) as client:
        response = client.post(
            "/predict/uwf-pipeline",
            files={"file": ("uwf_800.png", uwf_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["model"] == "DETAILED_PIPELINE"
        assert body["decision"] in {"Retake image", "Refer to specialist", "Normal"}
        assert body["quality_is_good"] in {True, False}
        assert 0.0 <= body["quality_good_prob"] <= 1.0
        if body["quality_is_good"]:
            assert body["dr_positive"] in {True, False}
            assert body["dr_class"] in {0, 1, 2, 3, 4}
            assert isinstance(body["dr_class_label"], str)
            assert isinstance(body["dr_severity"], str)
            assert set(body["dr_severity_probabilities"].keys()) == {"0", "1", "2", "3", "4"}
            assert body["dme_positive"] in {True, False}


def test_rejects_non_medical_and_cross_modality_images():
    app = create_app(_default_settings())
    barbie = _make_barbie_like_png()
    landscape = _make_landscape_png()
    document = _make_document_png()
    fundus = _make_fundus_like_png()
    oct_img = _make_oct_like_png()

    with TestClient(app) as client:
        for name, payload in [("barbie.png", barbie), ("landscape.png", landscape), ("doc.png", document)]:
            dr_resp = client.post("/predict/dr", files={"file": (name, payload, "image/png")})
            assert dr_resp.status_code == 400
            assert dr_resp.json()["error_code"] == "INVALID_IMAGE"
            assert "retinal fundus image" in dr_resp.json()["detail"]

            dme_resp = client.post("/predict/dme", files={"file": (name, payload, "image/png")})
            assert dme_resp.status_code == 400
            assert dme_resp.json()["error_code"] == "INVALID_IMAGE"
            assert "OCT retinal scan" in dme_resp.json()["detail"]

        # Cross-modality rejections
        oct_as_dr = client.post("/predict/dr", files={"file": ("oct.png", oct_img, "image/png")})
        assert oct_as_dr.status_code == 400
        fundus_as_dme = client.post("/predict/dme", files={"file": ("fundus.png", fundus, "image/png")})
        assert fundus_as_dme.status_code == 400


def test_rejects_poor_quality_images():
    app = create_app(_default_settings())
    fundus_img = Image.open(io.BytesIO(_make_fundus_like_png()))
    blurry_fundus = _to_png_bytes(fundus_img.filter(ImageFilter.GaussianBlur(radius=8)))
    tiny_fundus = _to_png_bytes(fundus_img.resize((64, 64)))

    dark_fundus = Image.new("RGB", (256, 256), (2, 2, 2))
    ImageDraw.Draw(dark_fundus).ellipse((30, 30, 226, 226), fill=(26, 12, 5))
    dark_bytes = _to_png_bytes(dark_fundus)

    with TestClient(app) as client:
        for name, payload in [
            ("blurry.png", blurry_fundus),
            ("tiny.png", tiny_fundus),
            ("dark.png", dark_bytes),
        ]:
            resp = client.post("/predict/dr", files={"file": (name, payload, "image/png")})
            assert resp.status_code == 400
            assert resp.json()["error_code"] == "INVALID_IMAGE"
            assert "Poor image quality" in resp.json()["detail"] or "retinal fundus image" in resp.json()["detail"]


def test_rejects_invalid_or_corrupted_image():
    app = create_app(_default_settings())
    with TestClient(app) as client:
        response = client.post(
            "/predict/dme",
            files={"file": ("broken.png", b"not-a-valid-image", "image/png")},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["error_code"] == "INVALID_IMAGE"


def test_missing_model_file_reports_degraded_and_returns_503(tmp_path: Path):
    app = create_app(_default_settings(model_dir=tmp_path))
    fundus_bytes = _make_fundus_like_png()
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        health_body = health_resp.json()
        assert health_body["status"] == "degraded"
        assert health_body["models"]["dr_loaded"] is False
        assert health_body["models"]["dme_loaded"] is False

        pred_resp = client.post(
            "/predict/dr",
            files={"file": ("fundus.png", fundus_bytes, "image/png")},
        )
        assert pred_resp.status_code == 503
        assert pred_resp.json()["error_code"] == "MODEL_NOT_LOADED"
