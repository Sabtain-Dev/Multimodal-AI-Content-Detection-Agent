"""FastAPI application for multimodal AI content detection."""

import logging
import mimetypes
import tempfile
import time

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.api.config import (
    APP_NAME,
    APP_VERSION,
    API_PREFIX,
    MAX_IMAGE_SIZE_BYTES,
    MAX_AUDIO_SIZE_BYTES,
    MAX_TEXT_LENGTH,
    UPLOAD_CHUNK_SIZE,
    TEMP_DIRECTORY,
    ALLOWED_IMAGE_TYPES,
    ALLOWED_AUDIO_TYPES,
    LOG_LEVEL,
)
from src.api.dependencies import get_detection_service
from src.api.media_validation import validate_media_file
from src.api.schemas import (
    TextDetectionRequest,
    DetectionResponse,
    HealthResponse,
    ReadinessResponse,
    ModelStatus,
)


# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    """
    Manage application startup and shutdown.

    Detector models are deliberately NOT initialized here.
    They are initialized lazily when their modality is first used.
    """

    application.state.lifecycle_status = "starting"

    logger.info("%s starting.", APP_NAME)
    logger.info("Detector model initialization is lazy.")

    try:
        application.state.lifecycle_status = "running"
        yield

    finally:
        application.state.lifecycle_status = "stopped"
        logger.info("%s shutting down.", APP_NAME)


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title=APP_NAME,
    description=(
        "REST API for detecting AI-generated "
        "text, images, and audio."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ---------------------------------------------------------
# Standardized errors
# ---------------------------------------------------------

def error_response(
    message: str,
    error_type: str,
    modality: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the standard API error response."""

    return {
        "schema_version": "1.0",
        "status": "error",
        "modality": modality,
        "input": {},
        "prediction": None,
        "confidence": {
            "indicator": None,
            "basis": "not_available",
        },
        "models": [],
        "ensemble": {},
        "thresholds": {},
        "warnings": [],
        "limitations": [],
        "error": {
            "type": error_type,
            "message": message,
        },
        "timing": {},
    }


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request,
    exc: RequestValidationError,
):
    logger.warning(
        "Request validation failed: %s",
        exc.errors(),
    )

    return JSONResponse(
        status_code=422,
        content=error_response(
            message="Request validation failed.",
            error_type="ValidationError",
        ),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request,
    exc: HTTPException,
):
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(
            message=str(exc.detail),
            error_type="HTTPException",
        ),
        headers=exc.headers,
    )


# ---------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
async def health_check():
    """
    Return basic application health.

    This endpoint does not initialize the detection service
    or any detector models.
    """

    return HealthResponse(
        status="healthy",
        application=APP_NAME,
        version=APP_VERSION,
    )


# ---------------------------------------------------------
# Readiness endpoint
# ---------------------------------------------------------

@app.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["System"],
)
async def readiness_check():
    """
    Check whether the detection service is available.

    Important:
    - The service must be obtainable.
    - Its detection and model-status interfaces must be callable.
    - Its model-status response must contain all supported modalities.
    - Individual models may remain uninitialized because initialization
      is lazy.

    A service that satisfies these conditions can accept requests.
    """

    try:
        service = get_detection_service()

        if service is None:
            raise RuntimeError(
                "Detection service is not available."
            )

        if not callable(getattr(service, "detect", None)):
            raise RuntimeError(
                "Detection service has no valid detect interface."
            )

        if not callable(
            getattr(service, "get_model_status", None)
        ):
            raise RuntimeError(
                "Detection service has no model-status interface."
            )

        model_status = service.get_model_status()

        if not isinstance(model_status, dict):
            raise RuntimeError(
                "Model status must be returned as a dictionary."
            )

        required_modalities = {
            "text",
            "image",
            "audio",
        }

        missing_modalities = (
            required_modalities - set(model_status)
        )

        if missing_modalities:
            raise RuntimeError(
                "Model status is missing modalities: "
                + ", ".join(sorted(missing_modalities))
            )

        invalid_statuses = [
            name
            for name in required_modalities
            if not isinstance(model_status[name], bool)
        ]

        if invalid_statuses:
            raise RuntimeError(
                "Invalid model initialization status for: "
                + ", ".join(sorted(invalid_statuses))
            )

        models = {
            name: ModelStatus(
                initialized=model_status[name],
                initialization_strategy="lazy",
            )
            for name in sorted(required_modalities)
        }

        # The service is ready to accept requests.
        # Individual models can initialize on first use.
        return ReadinessResponse(
            ready=True,
            status="ready",
            models=models,
        )

    except Exception as exc:
        logger.exception(
            "Detection service readiness check failed."
        )

        raise HTTPException(
            status_code=503,
            detail="Detection service is unavailable.",
        ) from exc


# ---------------------------------------------------------
# Detection execution
# ---------------------------------------------------------

async def execute_detection(
    service,
    file_path: str,
    modality: str,
    original_filename: str,
    text_content: Optional[str] = None,
):
    """Run detection in a worker thread and normalize API metadata."""

    start_time = time.perf_counter()

    try:
        result = await run_in_threadpool(
            service.detect,
            file_path,
            text_content,
        )

        elapsed = time.perf_counter() - start_time

        result["timing"] = {
            "inference_time_ms": round(
                elapsed * 1000,
                3,
            ),
            "unit": "milliseconds",
        }

        if result.get("input") is not None:
            result["input"]["file_name"] = original_filename

            result["input"]["file_extension"] = (
                Path(original_filename).suffix.lower()
            )

            result["input"]["mime_type"] = mimetypes.guess_type(
                original_filename
            )[0]

        result["file_name"] = original_filename

        logger.info(
            "%s detection completed in %.3f ms",
            modality,
            elapsed * 1000,
        )

        return result

    except Exception as exc:
        elapsed = time.perf_counter() - start_time

        logger.exception(
            "%s detection failed after %.3f ms",
            modality,
            elapsed * 1000,
        )

        return JSONResponse(
            status_code=500,
            content={
                **error_response(
                    message=(
                        "Detection failed because of an "
                        "internal inference error."
                    ),
                    error_type=type(exc).__name__,
                    modality=modality,
                ),
                "timing": {
                    "inference_time_ms": round(
                        elapsed * 1000,
                        3,
                    ),
                    "unit": "milliseconds",
                },
            },
        )


# ---------------------------------------------------------
# Temporary upload management and validation
# ---------------------------------------------------------

async def save_validated_upload(
    upload: UploadFile,
    allowed_types: Dict[str, set],
    max_size: int,
    modality: str,
) -> str:
    """
    Save an upload temporarily and validate its actual contents.

    Validation stages:
    1. Check filename and extension.
    2. Check client-declared MIME type.
    3. Stream upload while enforcing the size limit.
    4. Reject empty files.
    5. Validate actual media content.

    The caller is responsible for deleting the returned file.
    """

    if not upload.filename:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must have a filename.",
        )

    filename = Path(upload.filename).name
    extension = Path(filename).suffix.lower()

    if extension not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported {modality} file extension: "
                f"{extension or 'missing'}"
            ),
        )

    declared_mime = (
        upload.content_type or ""
    ).split(";")[0].strip().lower()

    expected_mimes = allowed_types[extension]

    if declared_mime not in expected_mimes:
        raise HTTPException(
            status_code=415,
            detail=(
                "File extension and declared MIME type "
                "do not match."
            ),
        )

    temporary_path = None
    total_size = 0

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=extension,
            prefix="multimodal_api_",
            dir=TEMP_DIRECTORY,
            delete=False,
        ) as temporary_file:

            temporary_path = temporary_file.name

            while True:
                chunk = await upload.read(
                    UPLOAD_CHUNK_SIZE
                )

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"{modality.capitalize()} file exceeds "
                            "the maximum configured size."
                        ),
                    )

                temporary_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        try:
            validate_media_file(
                file_path=temporary_path,
                extension=extension,
                modality=modality,
            )

        except ValueError as exc:
            logger.warning(
                "Rejected invalid %s upload (%s): %s",
                modality,
                extension,
                exc,
            )

            raise HTTPException(
                status_code=415,
                detail=(
                    f"Uploaded {modality} content is invalid "
                    "or does not match its file extension."
                ),
            ) from exc

        logger.info(
            "%s upload validated: %s bytes",
            modality,
            total_size,
        )

        return temporary_path

    except Exception:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)

        raise

    finally:
        await upload.close()


# ---------------------------------------------------------
# Text detection endpoint
# ---------------------------------------------------------

@app.post(
    f"{API_PREFIX}/detect/text",
    response_model=DetectionResponse,
    tags=["Detection"],
)
async def detect_text(
    request: TextDetectionRequest,
):
    start_time = time.perf_counter()
    temporary_path = None

    if len(request.text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=413,
            detail="Text input exceeds the configured limit.",
        )

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".txt",
            prefix="multimodal_text_",
            dir=TEMP_DIRECTORY,
            delete=False,
        ) as temporary_file:

            temporary_file.write(request.text)
            temporary_path = temporary_file.name

        service = get_detection_service()

        return await execute_detection(
            service=service,
            file_path=temporary_path,
            modality="text",
            original_filename="text_input.txt",
            text_content=request.text,
        )

    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)

        elapsed = time.perf_counter() - start_time

        logger.info(
            "Text endpoint finished in %.3f ms",
            elapsed * 1000,
        )


# ---------------------------------------------------------
# Image detection endpoint
# ---------------------------------------------------------

@app.post(
    f"{API_PREFIX}/detect/image",
    response_model=DetectionResponse,
    tags=["Detection"],
)
async def detect_image(
    file: UploadFile = File(...),
):
    temporary_path = None

    try:
        temporary_path = await save_validated_upload(
            upload=file,
            allowed_types=ALLOWED_IMAGE_TYPES,
            max_size=MAX_IMAGE_SIZE_BYTES,
            modality="image",
        )

        service = get_detection_service()

        return await execute_detection(
            service=service,
            file_path=temporary_path,
            modality="image",
            original_filename=Path(file.filename).name,
        )

    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


# ---------------------------------------------------------
# Audio detection endpoint
# ---------------------------------------------------------

@app.post(
    f"{API_PREFIX}/detect/audio",
    response_model=DetectionResponse,
    tags=["Detection"],
)
async def detect_audio(
    file: UploadFile = File(...),
):
    temporary_path = None

    try:
        temporary_path = await save_validated_upload(
            upload=file,
            allowed_types=ALLOWED_AUDIO_TYPES,
            max_size=MAX_AUDIO_SIZE_BYTES,
            modality="audio",
        )

        service = get_detection_service()

        return await execute_detection(
            service=service,
            file_path=temporary_path,
            modality="audio",
            original_filename=Path(file.filename).name,
        )

    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)