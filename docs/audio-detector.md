# Audio Detector Architecture and Pipeline

The audio detector uses two pretrained classifiers and a conservative agreement-gated decision policy.

## Models and label normalization

| Model | Native labels | Normalized labels | Role |
|---|---|---|---|
| `Sayantan090/audio-fake-detector` | `FAKE`, `REAL` | `AI`, `HUMAN` | Supporting model and agreement check |
| `Mahmoud59/wav2vec2-fake-audio-detector` | `LABEL_0`, `LABEL_1` | `AI`, `HUMAN` | Primary decision model |

Model 1 maps `FAKE` to AI and `REAL` to HUMAN. Model 2 maps `LABEL_0` to AI and `LABEL_1` to HUMAN.

## Decision policy

The final label is AI only when both conditions hold:
1. Model 2's AI score is at least `0.90`.
2. Model 1's normalized label is AI.

Otherwise, the final label is HUMAN.

The `0.90` value is the configured operating threshold. It is not described as a calibrated threshold because statistical calibration evidence is not established by the repository audit.

## Confidence indicator

`High`, `Moderate`, and `Low` are heuristic score bands, not calibrated confidence estimates. A High result is capped at Moderate when the models disagree or Model 2's normalized label does not match the final ensemble label. The raw model outputs and disagreement flags remain available for inspection.

## Result fields

The detector result includes:
- final label and final-class model score;
- each model's raw and normalized labels;
- each model's raw score and AI score;
- `models_agree`;
- `primary_agrees_with_final`;
- decision model and threshold;
- heuristic confidence indicator.

The multimodal agent maps these fields into the common contract documented in [detector-response-schema.md](detector-response-schema.md).

## Tests

Run deterministic audio tests:

```bash
python -m pytest tests/test_audio_label_normalization.py \
  tests/test_audio_detector_package.py \
  tests/test_audio_confidence_policy.py -q
```

Run model-backed inference only when the model weights and audio samples are available:

```bash
python scripts/audio_detector/pipeline.py \
  --input scripts/audio_detector/dev/samples/AI.mp3

python scripts/audio_detector/pipeline.py \
  --input scripts/audio_detector/dev/samples/Human.ogg
```

Model-backed results can vary with model revisions and runtime versions. Record the environment and model outputs when repeating manual validation.