from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.detailed_pipeline import DetailedPipelineRegistry
from app.inference import (
    DME_CLASS_LABELS,
    DR_CLASS_LABELS,
    UWF_DR_CLASS_LABELS,
    run_inference,
)
from app.model_loader import ModelNotLoadedError, ModelRegistry
from app.preprocessing import (
    InvalidImageError,
    PayloadTooLargeError,
    preprocess_for_dme,
    preprocess_for_dr,
    preprocess_for_dr_uwf,
    validate_and_open_rgb_image,
    validate_fundus_domain_only,
)
from app.schemas import ErrorResponse, HealthResponse, ModelLoadStatus, PredictionResponse

logger = logging.getLogger("retinascreen.fastapi")


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        registry = ModelRegistry(device_name=settings.device)
        registry.load_all(
            settings.dr_model_path,
            settings.dme_model_path,
            settings.dr_uwf_model_path,
        )
        detailed_registry = DetailedPipelineRegistry(device_name=settings.device)
        detailed_registry.load(settings.model_dir / "detailed")
        application.state.model_registry = registry
        application.state.detailed_registry = detailed_registry
        application.state.settings = settings
        yield

    application = FastAPI(
        title="RetinaScreen ML Inference Service",
        version="1.0.0",
        description="PyTorch MobileNetV2 inference API for Diabetic Retinopathy (DR) and Diabetic Macular Edema (DME).",
        lifespan=lifespan,
    )

    if settings.cors_allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    @application.exception_handler(InvalidImageError)
    async def handle_invalid_image(_request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_code="INVALID_IMAGE").model_dump(),
        )

    @application.exception_handler(PayloadTooLargeError)
    async def handle_payload_too_large(_request: Request, exc: PayloadTooLargeError) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content=ErrorResponse(detail=str(exc), error_code="FILE_TOO_LARGE").model_dump(),
        )

    @application.exception_handler(ModelNotLoadedError)
    async def handle_model_not_loaded(_request: Request, exc: ModelNotLoadedError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(detail=str(exc), error_code="MODEL_NOT_LOADED").model_dump(),
        )

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> JSONResponse:
        registry: ModelRegistry = request.app.state.model_registry
        detailed_registry: DetailedPipelineRegistry = request.app.state.detailed_registry
        payload = HealthResponse(
            status="ok" if registry.is_healthy else "degraded",
            device=str(registry.device),
            models=ModelLoadStatus(
                dr_loaded=registry.dr_model is not None,
                dr_uwf_loaded=registry.dr_uwf_model is not None,
                dme_loaded=registry.dme_model is not None,
                detailed_pipeline_loaded=detailed_registry.loaded,
                dr_error=registry.dr_error,
                dr_uwf_error=registry.dr_uwf_error,
                dme_error=registry.dme_error,
                detailed_pipeline_error=detailed_registry.error,
            ),
        )
        status_code = 200 if registry.is_healthy else 503
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    @application.post("/predict/dr", response_model=PredictionResponse)
    async def predict_dr(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
        registry: ModelRegistry = request.app.state.model_registry
        active_settings: Settings = request.app.state.settings
        model = registry.get_dr_model()

        image_bytes = await file.read()
        tensor = preprocess_for_dr(
            image_bytes=image_bytes,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=active_settings.max_image_bytes,
        )
        return run_inference(
            model=model,
            input_tensor=tensor,
            model_name="DR",
            class_labels=DR_CLASS_LABELS,
            device=registry.device,
        )

    @application.post("/predict/dr-uwf", response_model=PredictionResponse)
    async def predict_dr_uwf(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
        registry: ModelRegistry = request.app.state.model_registry
        active_settings: Settings = request.app.state.settings
        model = registry.get_dr_uwf_model()

        image_bytes = await file.read()
        tensor = preprocess_for_dr_uwf(
            image_bytes=image_bytes,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=active_settings.max_image_bytes,
        )
        return run_inference(
            model=model,
            input_tensor=tensor,
            model_name="DR_UWF",
            class_labels=UWF_DR_CLASS_LABELS,
            device=registry.device,
        )

    @application.post("/predict/uwf-pipeline", response_model=PredictionResponse)
    async def predict_uwf_pipeline(
        request: Request,
        file: UploadFile = File(...),
    ) -> PredictionResponse:
        detailed_registry: DetailedPipelineRegistry = request.app.state.detailed_registry
        active_settings: Settings = request.app.state.settings

        image_bytes = await file.read()
        rgb_image = validate_and_open_rgb_image(
            image_bytes=image_bytes,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=active_settings.max_image_bytes,
        )
        validate_fundus_domain_only(rgb_image)
        model_registry: ModelRegistry = request.app.state.model_registry
        result = detailed_registry.predict(rgb_image, model_registry=model_registry)
        return PredictionResponse(**result)

    @application.post("/predict/dme", response_model=PredictionResponse)
    async def predict_dme(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
        registry: ModelRegistry = request.app.state.model_registry
        active_settings: Settings = request.app.state.settings
        model = registry.get_dme_model()

        image_bytes = await file.read()
        tensor = preprocess_for_dme(
            image_bytes=image_bytes,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=active_settings.max_image_bytes,
        )
        return run_inference(
            model=model,
            input_tensor=tensor,
            model_name="DME",
            class_labels=DME_CLASS_LABELS,
            device=registry.device,
        )

    return application


app = create_app()
