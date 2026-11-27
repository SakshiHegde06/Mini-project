# RetinaScreen — Full-Stack Setup & API Guide

RetinaScreen is an AI-assisted retinal disease screening application with:
- **Frontend**: React + Vite + TypeScript (`src/`)
- **Backend**: Java 17 + Spring Boot 3.4 + Maven + Spring Data MongoDB (`backend/`)
- **ML Inference Service**: Python FastAPI + PyTorch (external service at `FASTAPI_BASE_URL`, default `http://localhost:8000`)
- **Database**: MongoDB (`mongodb://localhost:27017/retinascreen`)

---

## 1. Expected Python FastAPI Contract

Because no FastAPI source code exists in this repository yet, the Spring Boot backend defines a clear, configurable contract in `backend/src/main/resources/application.yml`:

| Purpose | Method & Default Path | Env Override |
|---|---|---|
| DME inference | `POST /predict/dme` | `FASTAPI_DME_ENDPOINT` |
| DR inference | `POST /predict/dr` | `FASTAPI_DR_ENDPOINT` |
| ML health check | `GET /health` | `FASTAPI_HEALTH_ENDPOINT` |

### Request sent by Spring Boot (`FastApiClient`)
- `Content-Type: multipart/form-data`
- Form parts:
  - `file` (configurable via `FASTAPI_FILE_FIELD`): uploaded retinal image bytes with original filename and MIME content type
  - `analysis_type`: `"DME"` or `"DR"`

### Expected FastAPI JSON response
```json
{
  "predicted_class": 1,
  "predicted_label": "DME",
  "confidence": 0.92
}
```
(`predictedClass` / `predictedLabel` / `confidence` in camelCase are also accepted via `@JsonAlias`.)

### Expected FastAPI `/health` response
HTTP `200 OK`, e.g. `{"status": "ok"}`.

---

## 2. Backend Configuration (`backend/.env.example`)

Copy `backend/.env.example` or export environment variables:
- `SERVER_PORT=8080`
- `MONGODB_URI=mongodb://localhost:27017/retinascreen`
- `FASTAPI_BASE_URL=http://localhost:8000`
- `MAX_FILE_SIZE=10MB`
- `UPLOAD_SAVE_TO_DISK=true`
- `UPLOAD_DIR=./uploads`

---

## 3. Running Locally (End-to-End)

### A. Verify MongoDB
Ensure MongoDB is running on `localhost:27017` (or set `MONGODB_URI`):
```powershell
mongosh --eval "db.runCommand({ ping: 1 })"
```

### B. Verify FastAPI ML Service
```powershell
curl http://localhost:8000/health
```

### C. Start Spring Boot Backend
```powershell
cd backend
mvn.cmd spring-boot:run
```
Verify backend health:
```powershell
curl http://localhost:8080/api/health
```

### D. Start React Frontend
```powershell
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` to `http://localhost:8080` and Spring Boot CORS allows `http://localhost:5173`.

---

## 4. REST API & Postman / cURL Testing

### 1. Analyze Image (`POST /api/predictions/analyze`)
- **Postman**:
  - Method: `POST`
  - URL: `http://localhost:8080/api/predictions/analyze`
  - Body -> `form-data`:
    - `image` (Type: `File`) -> select a `.jpg` / `.png` / `.webp` fundus image
    - `analysisType` (Type: `Text`) -> `DME` or `DR`
- **cURL**:
```powershell
curl -X POST http://localhost:8080/api/predictions/analyze `
  -F "image=@C:\path\to\retina.jpg" `
  -F "analysisType=DME"
```
- **Expected Response (`200 OK`)**:
```json
{
  "success": true,
  "message": "Analysis completed successfully",
  "data": {
    "id": "6745a1b2c3d4e5f60718293a",
    "imageName": "retina.jpg",
    "analysisType": "DME",
    "predictedClass": 1,
    "predictedLabel": "DME",
    "confidence": 0.92,
    "predictionDate": "2026-11-26T10:30:00",
    "imagePath": "./uploads/..."
  }
}
```

### 2. List Predictions (`GET /api/predictions`)
```powershell
curl "http://localhost:8080/api/predictions?page=0&size=10"
```

### 3. Get Single Prediction (`GET /api/predictions/{id}`)
```powershell
curl http://localhost:8080/api/predictions/<prediction-id>
```

### 4. Backend Health (`GET /api/health`)
```powershell
curl http://localhost:8080/api/health
```
