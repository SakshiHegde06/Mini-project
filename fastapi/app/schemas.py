from typing import Literal
from pydantic import BaseModel


class ModelLoadStatus(BaseModel):
    dr_loaded: bool
    dr_uwf_loaded: bool
    dme_loaded: bool
    detailed_pipeline_loaded: bool = False
    dr_error: str | None = None
    dr_uwf_error: str | None = None
    dme_error: str | None = None
    detailed_pipeline_error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    device: str
    models: ModelLoadStatus


class PredictionResponse(BaseModel):
    success: bool = True
    model: Literal["DR", "DR_UWF", "DME", "DETAILED_PIPELINE"]
    predicted_class: int
    predicted_label: str
    confidence: float
    class_probabilities: dict[str, float]
    gradcam_layer: str
    gradcam_target_class: int
    gradcam_image: str | None = None
    decision: str | None = None
    quality_good_prob: float | None = None
    quality_is_good: bool | None = None
    rdr_prob: float | None = None
    rdr_positive: bool | None = None
    dr_positive: bool | None = None
    dr_class: int | None = None
    dr_class_label: str | None = None
    dr_severity: str | None = None
    dr_severity_probabilities: dict[str, float] | None = None
    dr_staging_source: str | None = None
    dme_prob: float | None = None
    dme_positive: bool | None = None


class ErrorResponse(BaseModel):
    success: bool = False
    detail: str
    error_code: str
