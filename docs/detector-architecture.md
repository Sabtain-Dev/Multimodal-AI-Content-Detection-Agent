# Detector Architecture and Dataflow

This document describes the current text, image, and audio detector
implementations. Video is intentionally excluded because it remains a
standalone experimental module outside the main detector scope.

## Shared Runtime Boundary

The main file-based agent routes supported files through
`src/agent/modality_router.py` and orchestrates results in
`src/agent/multimodal_agent.py`.

Supported input extensions:

| Modality | Extensions |
|---|---|
| Text | `.txt`, `.md`, `.csv` |
| Image | `.jpg`, `.jpeg`, `.png`, `.webp` |
| Audio | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` |

The detector packages expose reusable classes and functions under
`src/detectors/`. The main agent converts detector-specific payloads to the
shared output fields `modality`, `label`, `score`,
`confidence_indicator`, `details`, and `file_name`.

## Text Detector

### Structure

The text detector consists of:

- `src/detectors/text/detector.py`
  - Loads one model at a time.
  - Cleans and chunks input text.
  - Converts logits to an AI probability.
  - Returns a `TextDetectionResult`.
- `src/detectors/text/ensemble.py`
  - Runs TMR, multilingual, and Gradient detectors sequentially.
  - Frees model memory after each detector.
  - Applies the consensus policy.
- `src/detectors/text/preprocessing.py`
  - Validates text.
  - Normalizes whitespace.
  - Creates overlapping tokenizer-based chunks.
- `src/detectors/text/schemas.py`
  - Defines detector and ensemble result schemas.

The models are:

| Model | Default threshold | Role |
|---|---:|---|
| `Oxidane/tmr-ai-text-detector` | 0.70 | English-focused primary signal |
| `mujian2026/multilingual-ai-text-detector` | 0.50 | Multilingual signal |
| `ShantanuT01/gradient-ai-text-detector` | 0.50 | Independent third signal |

### Dataflow

```mermaid
flowchart TD
    A["Text file or text string"] --> B["Validate and normalize whitespace"]
    B --> C["Tokenizer-based sliding-window chunks"]
    C --> D["Run TMR detector"]
    D --> E["Release TMR model and memory"]
    E --> F["Run multilingual detector"]
    F --> G["Release multilingual model and memory"]
    G --> H["Run Gradient detector"]
    H --> I{"All three predictions are AI?"}
    I -->|Yes| J["Final: likely_ai_generated"]
    I -->|No| K["Final: likely_human"]
    J --> L["Return model summaries, votes, and agreement"]
    K --> L
```

The ensemble uses unanimous AI consensus. A 2/3 AI vote is deliberately
treated as `likely_human` to reduce false positives. A 3/3 vote is `Strong`;
a 2/3 human vote is `Moderate`.

## Image Detector

### Structure

The image detector consists of:

- `src/detectors/image/image_detectors.py`
  - Validates the image path.
  - Lazily loads both Hugging Face image classifiers.
  - Runs model inference when scores are not supplied.
  - Converts model output to an AI probability.
- `src/detectors/image/ensemble.py`
  - Applies model-specific thresholds.
  - Derives binary labels.
  - Uses Model 2 as the primary fallback.
  - Produces model-level telemetry.
- `src/detectors/image/label_normalization.py`
  - Normalizes model labels to `AI` or `HUMAN`.

The models are:

| Model | Default threshold | Role |
|---|---:|---|
| `Ateeqq/ai-vs-human-image-detector` | 0.70 | Supporting validator |
| `haywoodsloan/ai-image-detector-deploy` | 0.50 | Primary decision model |

### Dataflow

```mermaid
flowchart TD
    A["Image file"] --> B["Validate file exists"]
    B --> C{"Caller supplied both scores?"}
    C -->|Yes| D["Use supplied scores"]
    C -->|No| E["Load/run Model 1"]
    E --> F["Load/run Model 2"]
    D --> G["Apply model thresholds"]
    F --> G
    G --> H{"Labels agree?"}
    H -->|Yes| I["Use shared label"]
    H -->|No| J["Use Model 2 label"]
    I --> K["Calculate confidence"]
    J --> L["Cap confidence at Moderate"]
    K --> M["Return normalized result"]
    L --> M
```

If only one caller-provided score is supplied, the detector runs the missing
model. The `ImageDetector` constructor thresholds are passed to the ensemble;
the default thresholds are 0.70 for Model 1 and 0.50 for Model 2.

## Audio Detector

### Structure

The audio detector consists of:

- `src/detectors/audio/audio_detectors.py`
  - Loads a Hugging Face audio classification pipeline.
  - Validates the audio path.
  - Normalizes the top label and computes an AI probability.
- `src/detectors/audio/ensemble.py`
  - Runs Model 1 and Model 2.
  - Applies the agreement-gated AI policy.
  - Produces model and agreement telemetry.
- `src/detectors/audio/label_normalization.py`
  - Maps native labels and computes confidence indicators.

The models are:

| Model | Native labels | Default threshold | Role |
|---|---|---:|---|
| `Sayantan090/audio-fake-detector` | `FAKE`, `REAL` | None | Consensus check |
| `Mahmoud59/wav2vec2-fake-audio-detector` | `LABEL_0`, `LABEL_1` | 0.90 | Primary decision model |

### Dataflow

```mermaid
flowchart TD
    A["Audio file"] --> B["Validate file exists"]
    B --> C["Run Model 1"]
    C --> D["Normalize Model 1 label and AI score"]
    D --> E["Run Model 2"]
    E --> F["Normalize Model 2 label and AI score"]
    F --> G{"Model 2 score >= 0.90 and Model 1 is AI?"}
    G -->|Yes| H["Final: AI"]
    G -->|No| I["Final: HUMAN"]
    H --> J["Calculate confidence and agreement telemetry"]
    I --> J
    J --> K["Return normalized result"]
```

The final score is the Model 2 AI probability for an AI result, or
`1.0 - Model_2_AI_probability` for a HUMAN result.

## Main Agent Result Mapping

The main agent maps detector results to a common shape:

```text
Text  -> final_prediction -> AI/HUMAN
Image -> model_score       -> confidence score
Audio -> model_score       -> confidence score
```

The image branch now reads `model_score`, which is the score returned by the
image ensemble. The main agent preserves detector details for diagnostics.

## Testing Entry Points

The unit tests for these detectors are:

```bash
python -m pytest tests/test_text_detector.py \
  tests/test_image_detector_package.py \
  tests/test_audio_label_normalization.py \
  tests/test_audio_detector_package.py \
  tests/test_multimodal_agent.py -q
```

For repeatable manual testing, see
[Detector Manual Testing](./detector-manual-testing.md).
