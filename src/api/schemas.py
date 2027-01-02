"""Pydantic schemas for API requests and responses."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.api.config import MAX_TEXT_LENGTH


class TextDetectionRequest(BaseModel):
    """Request schema for text detection."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="Text content to analyze.",
        examples=[
            "Artificial intelligence is changing the world."
        ],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:

        if not value.strip():
            raise ValueError(
                "Text content cannot contain only whitespace."
            )

        return value


class PredictionSchema(BaseModel):
    """Prediction information."""

    label: Optional[str] = None
    score: Optional[float] = None
    ai_score: Optional[float] = None
    score_semantics: Optional[str] = None


class ErrorSchema(BaseModel):
    """Standardized error information."""

    type: str
    message: str


class DetectionResponse(BaseModel):
    """Standardized API detection response."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.0"

    status: str

    modality: Optional[str] = None

    input: Dict[str, Any] = Field(default_factory=dict)

    prediction: Optional[Dict[str, Any]] = None

    confidence: Dict[str, Any] = Field(default_factory=dict)

    models: List[Dict[str, Any]] = Field(default_factory=list)

    ensemble: Dict[str, Any] = Field(default_factory=dict)

    thresholds: Dict[str, Any] = Field(default_factory=dict)

    warnings: List[str] = Field(default_factory=list)

    limitations: List[str] = Field(default_factory=list)

    error: Optional[Dict[str, Any]] = None

    timing: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Application health information."""

    status: str

    application: str

    version: str


class ModelStatus(BaseModel):
    """Individual model initialization status."""

    initialized: bool

    initialization_strategy: str = "lazy"


class ReadinessResponse(BaseModel):
    """Application readiness information."""

    ready: bool

    status: str

    models: Dict[str, ModelStatus]