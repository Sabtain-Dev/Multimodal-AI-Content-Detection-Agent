# Phase 4 — FastAPI Backend

## 1. Purpose

The FastAPI backend exposes the existing multimodal detection
agent through REST endpoints.

The API supports:

- Text detection
- Image detection
- Audio detection

Video detection remains outside the main agent's supported scope.

## 2. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Basic application health |
| GET | `/ready` | Detection service readiness |
| POST | `/api/v1/detect/text` | Text detection |
| POST | `/api/v1/detect/image` | Image detection |
| POST | `/api/v1/detect/audio` | Audio detection |

Interactive API documentation:

- Swagger UI: `/docs`
- ReDoc: `/redoc`

## 3. Application Lifecycle

The application uses FastAPI's lifespan context manager.

The lifecycle manager handles:

- Application startup
- Application shutdown
- Lifecycle logging
- Application lifecycle state

Detector models are not initialized during startup.

The detection service uses lazy model initialization. Each detector
is created when its corresponding modality is first accessed.

This avoids unnecessary model loading during API startup.

## 4. Health and Readiness

### GET /health

The health endpoint returns basic application information.

Example:

```json
{
  "status": "healthy",
  "application": "Multimodal AI Content Detection API",
  "version": "1.0.0"
}
```

This endpoint does not initialize the detection service or detector
models.

### GET /ready

The readiness endpoint checks whether the detection service can
accept detection requests.

It verifies:

1. The detection service can be obtained.
2. The service exposes a callable `detect()` method.
3. The service exposes a callable `get_model_status()` method.
4. All supported modalities have a Boolean initialization status.

A successful readiness response can contain uninitialized models.

This is expected because model initialization is lazy.

Example:

```json
{
  "ready": true,
  "status": "ready",
  "models": {
    "text": {
      "initialized": false,
      "initialization_strategy": "lazy"
    },
    "image": {
      "initialized": false,
      "initialization_strategy": "lazy"
    },
    "audio": {
      "initialized": false,
      "initialization_strategy": "lazy"
    }
  }
}
```

If the detection service is unavailable or its status interface
fails, the endpoint returns HTTP 503.

**Readiness and model initialization are separate concepts.**

A ready service does not necessarily mean that all detector models
have already been loaded.

## 5. Supported Upload Formats

The API accepts only extensions supported by the main modality
router.

### Images

- `.jpg`
- `.jpeg`
- `.png`
- `.webp`

### Audio

- `.wav`
- `.mp3`
- `.ogg`
- `.m4a`
- `.flac`

Video formats are not accepted by these endpoints.

## 6. Upload Validation

Image and audio uploads pass through these validation stages:

1. Check that a filename is provided.
2. Check that the extension is supported.
3. Check that the declared MIME type matches the extension.
4. Stream the upload into a temporary file.
5. Enforce the configured maximum file size.
6. Reject empty uploads.
7. Validate actual file content.
8. Pass the validated file to the detection service.
9. Delete the temporary file after processing.

### Image validation

Pillow opens and verifies uploaded images.

The decoded image format must match the filename extension.

| Extension | Expected format |
|---|---|
| `.jpg` | JPEG |
| `.jpeg` | JPEG |
| `.png` | PNG |
| `.webp` | WEBP |

### Audio validation

The API checks the expected file/container signature.

| Extension | Signature/container |
|---|---|
| `.wav` | RIFF/WAVE |
| `.mp3` | ID3 tag or MPEG frame sync |
| `.ogg` | OggS |
| `.m4a` | ISO Base Media File Format `ftyp` box |
| `.flac` | fLaC |

WAV files also receive a structural check using Python's `wave`
module.

These checks do not guarantee that every audio codec can be fully
decoded. The detector's audio decoding and inference pipeline remains
the final validation stage for codec-specific content.

## 7. Configuration

The following environment variables configure the API:

| Variable | Default | Description |
|---|---:|---|
| `MAX_TEXT_LENGTH` | `100000` | Maximum text characters |
| `MAX_IMAGE_SIZE_MB` | `10` | Maximum image upload size |
| `MAX_AUDIO_SIZE_MB` | `25` | Maximum audio upload size |
| `API_TEMP_DIRECTORY` | System default | Temporary upload directory |
| `LOG_LEVEL` | `INFO` | Application logging level |

## 8. Error Responses

The API uses a standardized error response structure.

| HTTP status | Meaning |
|---|---|
| 400 | Empty upload or missing filename |
| 413 | File or text exceeds configured size limit |
| 415 | Unsupported extension, MIME mismatch, or invalid media |
| 422 | Request schema validation failed |
| 500 | Internal detection/inference failure |
| 503 | Detection service is unavailable |

Internal exception messages and tracebacks are not returned to API
clients.

## 9. Testing

Run the lifecycle tests:

```bash
python -m pytest -v tests/test_api_lifecycle.py
```

Run all API tests:

```bash
python -m pytest -v tests/test_api.py tests/test_api_lifecycle.py
```

Run the complete project test suite:

```bash
python -m pytest -v
```

Compile the API and tests:

```bash
python -m compileall src/api tests
```

## 10. Running the API

From the repository root:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open the following URLs:

- Health: `http://127.0.0.1:8000/health`
- Readiness: `http://127.0.0.1:8000/ready`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`