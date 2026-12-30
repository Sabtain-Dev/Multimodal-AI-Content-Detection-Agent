# Phase 4 — FastAPI Backend

## Purpose

This phase provides a REST API for the existing multimodal detection
agent.

The API exposes text, image, and audio detection endpoints. Video
detection remains outside the main agent's supported scope.

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health |
| GET | `/ready` | Service and model initialization status |
| POST | `/api/v1/detect/text` | Text detection |
| POST | `/api/v1/detect/image` | Image detection |
| POST | `/api/v1/detect/audio` | Audio detection |

Interactive API documentation:

- Swagger UI: `/docs`
- ReDoc: `/redoc`

## Supported upload formats

The API accepts only extensions supported by the main modality router.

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

## Upload validation

Image and audio uploads pass through the following validation stages:

1. Check that a filename is provided.
2. Check that the extension is supported.
3. Check that the declared MIME type matches the extension.
4. Stream the upload into a temporary file.
5. Enforce the configured maximum file size.
6. Reject empty uploads.
7. Validate the actual file content.
8. Pass the validated temporary file to the detection service.
9. Delete the temporary file after processing.

### Image validation

Pillow opens and verifies uploaded image files.

The decoded image format must match the filename extension:

| Extension | Expected format |
|---|---|
| `.jpg` | JPEG |
| `.jpeg` | JPEG |
| `.png` | PNG |
| `.webp` | WEBP |

Corrupt images and extension/content mismatches are rejected with
HTTP 415.

### Audio validation

The API checks the expected file/container signature:

| Extension | Signature/container |
|---|---|
| `.wav` | RIFF/WAVE |
| `.mp3` | ID3 tag or MPEG frame sync |
| `.ogg` | OggS |
| `.m4a` | ISO Base Media File Format `ftyp` box |
| `.flac` | fLaC |

WAV files also receive a structural check using Python's `wave` module.

These checks reject arbitrary bytes and obvious format mismatches.
They do not guarantee that every audio codec can be fully decoded.
The detector's audio decoding and inference pipeline remains the
final validation stage for codec-specific content.

## Configuration

The following environment variables configure the API:

| Variable | Default | Description |
|---|---:|---|
| `MAX_TEXT_LENGTH` | `100000` | Maximum text characters |
| `MAX_IMAGE_SIZE_MB` | `10` | Maximum image upload size |
| `MAX_AUDIO_SIZE_MB` | `25` | Maximum audio upload size |
| `API_TEMP_DIRECTORY` | System default | Temporary upload directory |
| `LOG_LEVEL` | `INFO` | Application logging level |

## Error responses

The API uses a standardized error response structure.

Examples of HTTP status codes:

| Status | Meaning |
|---|---|
| 400 | Empty upload or missing filename |
| 413 | File or text exceeds configured size limit |
| 415 | Unsupported extension, MIME mismatch, or invalid media |
| 422 | Request schema validation failed |
| 500 | Internal detection/inference failure |

Internal exception messages and tracebacks are not returned to API
clients.

## Tests

Run the API tests:

```bash
python -m pytest -v tests/test_api.py