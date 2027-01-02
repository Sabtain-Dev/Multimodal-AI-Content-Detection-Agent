# Phase 5 — LangGraph AI Agent

## 1. Overview

The project uses LangGraph to orchestrate the existing multimodal
detection pipelines.

The graph supports:

- Text detection
- Image detection
- Audio detection

Video detection is intentionally excluded.

LangGraph controls workflow execution. It does not replace detector
models or independently generate prediction labels.

## 2. Architecture

The workflow consists of these stages:

1. Input validation
2. Modality identification
3. Conditional routing
4. Detector execution
5. Result normalization
6. Result validation
7. Final response generation

The graph uses a typed `DetectionGraphState`.

## 3. Conditional routing

The modality router identifies the input from its file extension.

| Modality | Supported extensions |
|---|---|
| Text | `.txt`, `.md`, `.csv` |
| Image | `.jpg`, `.jpeg`, `.png`, `.webp` |
| Audio | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` |

The graph routes the identified modality to its corresponding
detector node.

Unsupported extensions, including video formats, are rejected.

## 4. Detector integration

The graph delegates detector execution to the existing
`MultimodalAgent`.

The original detector implementations remain responsible for:

- Model inference
- Model-specific thresholds
- Ensemble decisions
- Prediction labels
- Model scores
- Confidence indicators
- Model disagreement information

The graph does not recalculate or replace these values.

## 5. Model disagreement

Model disagreement is preserved in the detector response.

Examples include:

- Text model votes and agreement strength.
- Image model agreement and Model 2 fallback policy.
- Audio model agreement and threshold-gated decision policy.

The graph preserves the model evidence, thresholds, ensemble
metadata, warnings, and details returned by the detector.

## 6. Error handling

Errors are returned using the existing version 1.0 response schema.

Examples:

- Missing input file
- Invalid input path
- Unsupported modality
- Detector inference failure
- Invalid detector response

Internal exceptions are logged. Standardized error responses are
returned to callers.

## 7. FastAPI integration

FastAPI uses `DetectionService`.

`DetectionService` creates one `LangGraphDetectionAgent` and reuses
it across requests.

The existing API endpoint contract remains unchanged:

- `GET /health`
- `GET /ready`
- `POST /api/v1/detect/text`
- `POST /api/v1/detect/image`
- `POST /api/v1/detect/audio`

Detector models continue to initialize lazily.

## 8. Installation

Install the updated dependencies:

```bash
python -m pip install -r requirements.txt