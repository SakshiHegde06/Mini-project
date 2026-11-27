# RetinaScreen FastAPI ML Inference Service

FastAPI inference service wrapping the pre-trained PyTorch MobileNetV2 models (`dr_model.pth` and `dme_model.pth`) for the RetinaScreen Spring Boot backend.

---

## 1. Verified Model Details (From `training/train_dr.py` & `training/train_dme.py`)

| Property | DR Model (`dr_model.pth`) | DME Model (`dme_model.pth`) |
|---|---|---|
| Base Architecture | `torchvision.models.mobilenet_v2` | `torchvision.models.mobilenet_v2` |
| Classifier Layer | `nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 5))` | `classifier[0]=Dropout(0.2)`, `classifier[1]=nn.Linear(1280, 2)` |
| Checkpoint Format | Raw `state_dict` (`OrderedDict`) | Raw `state_dict` (`OrderedDict`) |
| Input Preprocessing | `RGB` -> `Resize((224, 224))` -> `ToTensor()` -> ImageNet Normalize | `RGB` -> `Resize((224, 224))` -> `ToTensor()` -> ImageNet Normalize |
| Class Mappings | Numeric `0`, `1`, `2`, `3`, `4` | `0`: `"Normal"`, `1`: `"DME"` |

> **Note:** Neither `training/train_dr.py` nor the DR dataset CSVs define text severity names for classes `0`–`4`, so `/predict/dr` returns numeric labels `"0"`–`"4"` without fabricating clinical names.

---

## 2. Python Environment Setup

From `fastapi/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If using CPU-only PyTorch wheels explicitly:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 3. Model File Placement

Place your trained PyTorch weights in `fastapi/models/`:
- `fastapi/models/dr_model.pth`
- `fastapi/models/dme_model.pth`

Override the directory or filenames via `MODEL_DIR`, `DR_MODEL_FILENAME`, and `DME_MODEL_FILENAME` in `.env` (see `.env.example`).

---

## 4. Starting the FastAPI Service

From `fastapi/`:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Spring Boot connects to `FASTAPI_BASE_URL=http://localhost:8000` (configured in `backend/src/main/resources/application.yml`).

---

## 5. API Endpoints

### `GET /health`
Returns `200 OK` when both models are loaded (`503` if either model fails to load):

```json
{
  "status": "ok",
  "device": "cpu",
  "models": {
    "dr_loaded": true,
    "dme_loaded": true,
    "dr_error": null,
    "dme_error": null
  }
}
```

### `POST /predict/dr`
Accepts `multipart/form-data` with field `file`:

```powershell
curl -X POST http://localhost:8000/predict/dr -F "file=@sample.jpg"
```

Response (`200 OK`):

```json
{
  "success": true,
  "model": "DR",
  "predicted_class": 2,
  "predicted_label": "2",
  "confidence": 0.87,
  "class_probabilities": {
    "0": 0.02,
    "1": 0.04,
    "2": 0.87,
    "3": 0.03,
    "4": 0.04
  }
}
```

### `POST /predict/dme`
Accepts `multipart/form-data` with field `file`:

```powershell
curl -X POST http://localhost:8000/predict/dme -F "file=@sample.jpg"
```

Response (`200 OK`):

```json
{
  "success": true,
  "model": "DME",
  "predicted_class": 1,
  "predicted_label": "DME",
  "confidence": 0.92,
  "class_probabilities": {
    "0": 0.08,
    "1": 0.92
  }
}
```

---

## 6. How Spring Boot Communicates With FastAPI

1. React frontend sends image + `analysisType` (`DME` or `DR`) to Spring Boot `POST /api/predictions/analyze`.
2. `PredictionController` -> `PredictionService` -> `FastApiClient` sends a `multipart/form-data` POST to:
   - `http://localhost:8000/predict/dme` when `analysisType=DME`
   - `http://localhost:8000/predict/dr` when `analysisType=DR`
3. `FastApiClient` parses `predicted_class`, `predicted_label`, and `confidence` into `FastApiPredictionResponse`, saves the prediction record in MongoDB, and returns the unified JSON response to React.

---

## 7. Running Tests

From `fastapi/`:

```powershell
pytest -v
```
