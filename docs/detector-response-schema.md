# Multimodal Detector Response Contract

**Schema version:** `1.0`

The main agent returns one common top-level structure for Text, Image, and Audio. Modality-specific evidence is stored in `models`, `ensemble`, and `thresholds`.

## Contract

```json
{
  "schema_version": "1.0",
  "status": "success",
  "modality": "image",
  "input": {
    "file_name": "sample.png",
    "file_extension": ".png",
    "mime_type": "image/png"
  },
  "prediction": {
    "label": "AI",
    "score": 0.82,
    "ai_score": 0.82,
    "score_semantics": "model_2_final_class_score_not_calibrated"
  },
  "confidence": {
    "indicator": "Moderate",
    "basis": "model_2_score_heuristic_capped_on_disagreement",
    "calibrated": false
  },
  "models": [],
  "ensemble": {},
  "thresholds": {},
  "warnings": [],
  "limitations": [],
  "error": null
}
```

## Field definitions

| Field | Meaning |
|---|---|
| `schema_version` | Version of the response contract |
| `status` | `success` or `error` |
| `modality` | `text`, `image`, `audio`, or null when routing failed |
| `input` | File name, extension, and guessed MIME type |
| `prediction.label` | Canonical `AI` or `HUMAN` label |
| `prediction.score` | The modality's documented raw/aggregate score |
| `prediction.ai_score` | AI-oriented score where the detector output permits conversion |
| `prediction.score_semantics` | Explicit description of what `score` represents |
| `confidence` | Heuristic indicator and its basis; not a calibrated probability |
| `models` | Per-model labels, scores, and available thresholds |
| `ensemble` | Decision rule and agreement telemetry |
| `thresholds` | Active model thresholds |
| `warnings` | Input/model disagreement or detector warnings |
| `limitations` | Relevant interpretation limitations |
| `error` | Structured error object or null |

## Score semantics by modality

- **Text:** `score` is the arithmetic mean of the three model AI scores. The final label is determined by unanimous AI voting, not by comparing this mean with one global threshold.
- **Image:** `score` is the final-class score derived from Model 2. When the final label is HUMAN, `ai_score` is `1 - score`.
- **Audio:** `score` is the final-class score derived from Model 2. When the final label is HUMAN, `ai_score` is `1 - score`.

None of these fields should be described as statistically calibrated confidence without a calibration study on a representative labeled dataset.

## Error contract

Errors return:
- `status: "error"`
- `prediction: null`
- `error.type`
- `error.message`

Call `MultimodalAgent.detect(..., raise_errors=True)` when exception-based behavior is required.

## Backwards compatibility

The response also retains:
- `label`
- `score`
- `confidence_indicator` (for Text, the legacy alias retains `agreement_strength`; use `confidence.indicator` in new integrations)
- `details`
- `file_name`

These are migration aliases. New integrations should use the versioned nested fields.