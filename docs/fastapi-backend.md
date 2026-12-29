
# Phase 4 — FastAPI Backend

## Status

Under correction and verification.

## Implemented endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health |
| GET | `/ready` | Detector readiness |
| POST | `/api/v1/detect/text` | Text detection |
| POST | `/api/v1/detect/image` | Image detection |
| POST | `/api/v1/detect/audio` | Audio detection |

## Architecture

FastAPI delegates detection to the existing
`MultimodalAgent`.

The API must not duplicate detector inference logic.

## Supported input formats

### Text

The text endpoint accepts JSON text.

The internal modality router supports:

- `.txt`
- `.md`
- `.csv`

### Images

The API supports:

- `.jpg`
- `.jpeg`
- `.png`
- `.webp`

### Audio

The API supports:

- `.wav`
- `.mp3`
- `.ogg`
- `.m4a`
- `.flac`

Video is intentionally excluded.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `MAX_TEXT_LENGTH` | 100000 | Maximum text characters |
| `MAX_IMAGE_SIZE_MB` | 10 | Maximum image upload size |
| `MAX_AUDIO_SIZE_MB` | 25 | Maximum audio upload size |
| `API_TEMP_DIRECTORY` | System temporary directory | Upload storage |
| `LOG_LEVEL` | INFO | Logging level |

## Correction 1 — Format compatibility

The API allowlists must match the extension sets in
`src/agent/modality_router.py`.

Unsupported formats must be rejected before detector execution.

The configuration now checks this compatibility at import time.

## Remaining verification work

1. Validate actual image and audio file signatures.
2. Validate media decoding before inference.
3. Implement meaningful readiness reporting.
4. Improve detector error classification.
5. Verify model lifecycle and resource management.
6. Expand API integration tests.
7. Verify standardized responses and cleanup.
8. Run the complete regression test suite.

## Acceptance criteria

Phase 4 is approved only when:

- All five endpoints work.
- All supported formats are validated.
- Invalid and corrupted files are rejected.
- Temporary files are cleaned up.
- Detector failures produce standardized errors.
- Text, image and audio inference work through the actual detectors.
- The full regression test suite passes.