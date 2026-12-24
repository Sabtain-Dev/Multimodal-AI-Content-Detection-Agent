# Detector Manual Testing

This guide provides repeatable manual tests for the text, image, and audio
detectors. Video detector tests are intentionally excluded.

## Prerequisites

From the repository root:

```bash
source .venv/bin/activate
export PYTHONPATH=.
```

The first model-backed run may download pretrained weights. An internet
connection or an existing Hugging Face cache is required. Deterministic
unit tests can run without model downloads; model-backed tests require the
weights or cache.

## Actual Test Execution Summary

The following execution results were observed on 2026-12-24:

- **Python:** 3.12.13
- **Tested branch:** `feature/video-detector`
- **Commit:** `6d07f52`
- **Detector test suite:** 31 passed, 1 warning in 66.92 seconds
- **Text main-agent integration:** passed
- **Audio main-agent integration:** passed

The detector test suite command was:

```bash
python -m pytest tests/test_text_detector.py \
  tests/test_image_detector_package.py \
  tests/test_audio_label_normalization.py \
  tests/test_audio_detector_package.py \
  tests/test_multimodal_agent.py -q
```

The text integration check returned `HUMAN`, score `0.659`, and 2/3 AI votes.
The audio integration check for `AI.mp3` returned `AI`, score `0.9991`, and
both models agreed.

## Automated Unit Tests

Run deterministic non-video unit tests without model downloads:

```bash
python -m pytest tests/test_image_detector_package.py \
  tests/test_audio_label_normalization.py \
  tests/test_audio_detector_package.py -q
```

Run the non-video detector tests, including model-backed tests:

```bash
python -m pytest tests/test_text_detector.py \
  tests/test_image_detector_package.py \
  tests/test_audio_label_normalization.py \
  tests/test_audio_detector_package.py \
  tests/test_multimodal_agent.py -q
```

The text and multimodal test files contain model-backed cases. The complete
repository test suite also runs them.

Run the complete repository test suite:

```bash
python -m pytest -q
```

## Text Detector Manual Test

### Structure Under Test

- `TextDetectorEnsemble`
- TMR, multilingual, and Gradient models
- Tokenizer chunking and unanimous AI consensus

### Run the Included Text Smoke Test

```bash
python scripts/text_detector/test_text_agent.py
```

This script exercises clear human, clear AI, ambiguous, and short-text samples.

### Run a Controlled Two-of-Three Sample

```bash
python - <<'PY'
from src.detectors.text import TextDetectorEnsemble

text = (
    "I was fixing the bug in my code today. It took me a while, "
    "but I finally figured out the missing comma."
)

result = TextDetectorEnsemble().detect(text)

print("TMR:", result.tmr.prediction, result.tmr.ai_score)
print("Multilingual:", result.multilingual.prediction, result.multilingual.ai_score)
print("Gradient:", result.gradient.prediction, result.gradient.ai_score)
print("Final:", result.final_prediction)
print("Votes:", result.votes_ai, result.votes_human)
print("Agreement:", result.agreement_strength)
PY
```

Expected behavior:

- The final prediction is `likely_ai_generated` only when all three models
  vote AI.
- The vote count totals three.
- `agreement_strength` is `Strong` for 3/3 agreement and `Moderate` for 2/3.

| AI votes | Final result |
| --- | --- |
| 3/3 | AI |
| 2/3 | HUMAN |
| 1/3 | HUMAN |
| 0/3 | HUMAN |

### Run a Clear AI Sample

```bash
python - <<'PY'
from src.detectors.text import TextDetectorEnsemble

text = (
    "This paper presents a novel neural architecture that improves "
    "benchmark accuracy through systematic optimization and "
    "comprehensive evaluation."
)

result = TextDetectorEnsemble().detect(text)
print(result.final_prediction, result.votes_ai, result.votes_human)
PY
```

Expected behavior:

- A clear AI sample should produce `likely_ai_generated` when all three
  models vote AI.
- Review individual model scores when the result differs.

## Image Detector Manual Test

### Structure Under Test

- `ImageDetector`
- Model 1: `Ateeqq/ai-vs-human-image-detector`
- Model 2: `haywoodsloan/ai-image-detector-deploy`
- Model-specific thresholds and fallback policy

### Create a Test Image and Run Both Models

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from src.detectors.image import ImageDetector

with TemporaryDirectory() as directory:
    image_path = Path(directory) / "sample.png"
    Image.new("RGB", (224, 224), (120, 120, 120)).save(image_path)

    result = ImageDetector().predict(str(image_path))
    print(result)
PY
```

Expected behavior:

- The image file is loaded and both models run.
- `model_1` and `model_2` contain normalized labels and scores.
- `label` is `AI` or `HUMAN`.
- `models_agree` reports whether the binary labels agree.
- `model_score` is the final confidence score.

### Image Ensemble Policy Test — Precomputed Scores

This test exercises the image ensemble decision policy with supplied scores.
It does not load an image, decode image data, or run model inference.
The separate real-image test above is the inference smoke test.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from src.detectors.image import ImageDetector

with TemporaryDirectory() as directory:
    image_path = Path(directory) / "sample.png"
    image_path.write_bytes(b"placeholder; scores are supplied")

    result = ImageDetector(
        m1_threshold=0.90,
        m2_threshold=0.50,
    ).predict(
        str(image_path),
        m1_score=0.80,
        m2_score=0.80,
    )

    print(result)
PY
```

Expected behavior:

- Model 1 labels the 0.80 score as `HUMAN` because its threshold is 0.90.
- Model 2 labels the 0.80 score as `AI` because its threshold is 0.50.
- The final label follows Model 2.
- `models_agree` is `false`.
- `confidence_indicator` is `Moderate`.

Observed disagreement result:

- Model 1: `HUMAN` at score `0.80`
- Model 2: `AI` at score `0.80`
- Final label: `AI`
- `models_agree`: `false`
- `confidence_indicator`: `Moderate`

### Verify Missing-File Rejection

```bash
python - <<'PY'
from src.detectors.image import ImageDetector

try:
    ImageDetector().predict("/tmp/missing-image.png")
except FileNotFoundError as error:
    print("PASS:", error)
else:
    raise AssertionError("Missing image was accepted")
PY
```

## Audio Detector Manual Test

### Structure Under Test

- `PrimaryDecisionAudioEnsemble`
- Model 1: `Sayantan090/audio-fake-detector`
- Model 2: `Mahmoud59/wav2vec2-fake-audio-detector`
- Agreement-gated 0.90 threshold

### Run the Included Audio CLI

The repository includes known sample files:

```bash
python scripts/audio_detector/pipeline.py \
  --input scripts/audio_detector/dev/samples/AI.mp3

python scripts/audio_detector/pipeline.py \
  --input scripts/audio_detector/dev/samples/Human.ogg
```

Expected behavior:

- The AI sample should return `AI`.
- The Human sample should return `HUMAN`.
- `models_agree` and `primary_agrees_with_final` should be inspected for
  disagreement diagnostics.

### Run a Controlled Python Check

```bash
python - <<'PY'
from src.detectors.audio import PrimaryDecisionAudioEnsemble

detector = PrimaryDecisionAudioEnsemble()

for path in (
    "scripts/audio_detector/dev/samples/AI.mp3",
    "scripts/audio_detector/dev/samples/Human.ogg",
):
    result = detector.predict(path)
    print(path)
    print("Final:", result["label"], result["model_score"])
    print("Model 1:", result["model_1"]["normalized_label"])
    print("Model 2:", result["model_2"]["normalized_label"])
    print("Agreement:", result["models_agree"])
PY
```

Expected behavior:

- An AI result requires Model 2 to meet 0.90 and Model 1 to return AI.
- If Model 1 disagrees with Model 2, the final label is HUMAN.
- `primary_agrees_with_final` distinguishes threshold behavior from the final
  consensus policy.

Observed disagreement result for `Human.ogg`:

- Model 1: `HUMAN` with score `0.9774` and AI score `0.0226`
- Model 2: `AI` with score `0.9533` and AI score `0.9533`
- Final label: `HUMAN`
- `models_agree`: `false`
- `primary_agrees_with_final`: `false`
- `confidence_indicator`: `High`

## Main Agent Manual Test

The main agent can verify the common output shape for text, image, and audio.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from src.agent.multimodal_agent import MultimodalAgent

agent = MultimodalAgent()

with TemporaryDirectory() as directory:
    image_path = Path(directory) / "sample.png"
    Image.new("RGB", (224, 224), (120, 120, 120)).save(image_path)
    print(agent.detect(str(image_path)))
PY
```

Expected behavior:

- The result contains `modality`, `label`, `score`,
  `confidence_indicator`, `details`, and `file_name`.
- The image score is the model ensemble score, not a hard-coded zero.

### Observed Main-Agent Integration Results

The following checks exercised text and audio through `MultimodalAgent.detect`
and verified the common output structure:

| Modality | Input | Observed result |
| --- | --- | --- |
| Text | Temporary `sample.txt` | `HUMAN`, score `0.659`, 2/3 AI votes |
| Audio | `scripts/audio_detector/dev/samples/AI.mp3` | `AI`, score `0.9991`, models agree |

Both checks asserted that `modality` was correct, `label` was `AI` or
`HUMAN`, and `score` was between 0.0 and 1.0.

## Known Warnings and Limitations

- The first model-backed run can download weights and requires internet access
  or an existing Hugging Face cache.
- The observed test run emitted one `torch.jit.script` deprecation
  `FutureWarning`.
- Model-backed runs may emit an unauthenticated Hugging Face Hub warning.
- ONNX Runtime may emit a PCI bus discovery warning in virtualized
  environments.
- The precomputed image policy test validates threshold and disagreement
  policy only; it does not validate image decoding or model inference.
- Model scores and labels can vary with model/runtime changes, so observed
  values should be treated as a snapshot of the tested environment.

## Manual Test Checklist

For every detector:

- [ ] Unit tests pass.
- [ ] A known AI sample produces the expected AI path.
- [ ] A known human sample produces the expected HUMAN path.
- [ ] The output score is within 0.0–1.0.
- [ ] Missing-file behavior is explicit.
- [ ] Model disagreement is visible in telemetry.
- [ ] The detector result can be mapped through `MultimodalAgent`.

For text only:

- [ ] 3/3 AI votes produce AI.
- [ ] 2/3 AI votes produce HUMAN.
- [ ] Short text emits a warning.

For image only:

- [ ] Both models run when scores are omitted.
- [ ] Configured thresholds are honored.
- [ ] Model 2 wins disagreement cases.

For audio only:

- [ ] Model 2 must meet 0.90.
- [ ] Model 1 must agree before the final label can be AI.
- [ ] Model disagreement produces a HUMAN final label.
