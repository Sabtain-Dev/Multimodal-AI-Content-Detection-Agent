# Multimodal AI Content Detection Agent

**Status:** Text, image, and audio detection are implemented in the
main multimodal agent. Video detection has been evaluated as a
standalone experimental module and is not integrated into the main agent.

## Description

A multimodal AI-content detection project designed to identify
potentially AI-generated text, images, audio, and video.

The main file-based agent currently supports text, image, and audio.
Video detection is maintained separately as an experimental research
module, with independent evaluation and model-selection results.

Video files are not currently accepted by the main multimodal agent.

## Project Objective
Develop a resource-efficient AI-content detection system using
existing pretrained and fine-tuned model checkpoints, without
performing additional model fine-tuning in Version 1.

## Modalities Progress

* 🟢 **Text:** Three-model detector and conservative consensus agent implemented.
* 🟢 **Image:** Dual-model inference and ensemble decision logic implemented.
* 🟢 **Audio:** Two-model detector, agreement-gated ensemble, CLI pipeline,
  tests, and evaluation tooling implemented.
* 🟡 **Video:** Standalone experimental evaluation completed. Model 3
  (VideoMAE-K400 + V-PVP) is retained as the primary research candidate.
  Video routing is not enabled in the main multimodal agent.

## Current Multimodal Agent

The main file-based agent supports:

- Text: `.txt`, `.md`, `.csv`
- Image: `.jpg`, `.jpeg`, `.png`, `.webp`
- Audio: `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`

Video extensions such as `.mp4` are intentionally unsupported by the
main agent. The standalone video evaluation scripts are separate from
the main routing and inference pipeline.

The image route loads and runs both image models by default. Caller-provided
model scores remain supported for compatibility.

## Tech Stack
* **Core Language & ML Frameworks:** Python, PyTorch, Transformers
* **Model Sources & Runtime:** Hugging Face, ONNX Runtime
* **Data & Evaluation:** Pandas, scikit-learn, KaggleHub
* **Testing & Quality:** Pytest
* **Version Control & Compute:** GitHub Codespaces, Google Colab

FastAPI, Gradio, and LangGraph are not currently implemented in this
repository and remain future integration options.

## Architecture & Model Decisions

### Text Detection Architecture (V1)
* **Primary Detector (English):** `Oxidane/tmr-ai-text-detector` (RoBERTa-base fine-tuned on 50k RAID samples with Focal Loss to minimize false positives).
* **Secondary Detector (Multilingual):** `mujian2026/multilingual-ai-text-detector` (XLM-RoBERTa-base derivative reserved for cross-lingual screening).
* **Third Detector:** `ShantanuT01/gradient-ai-text-detector` (DeBERTa-v3-based single-logit classifier).
* **Pipeline Flow:** `Input Validation` $\rightarrow$ `Token Chunking` $\rightarrow$ `Sequential Three-Model Inference` $\rightarrow$ `Softmax/Sigmoid Logit Normalization` $\rightarrow$ `Unanimous AI Consensus` $\rightarrow$ `Standardized Schema Output`.

### Image Detection Architecture (V1)
* **Primary Image Model:** `Ateeqq/ai-vs-human-image-detector` with threshold `0.70`.
* **Secondary Image Model:** `haywoodsloan/ai-image-detector-deploy` with threshold `0.50`.
* **Ensemble Policy:** The second model acts as the primary decision-maker; if both models disagree, the final label follows the model-2 output while confidence stays capped as `Moderate`.
* **Pipeline Flow:** `Image Input` $\rightarrow$ `Model 1 Inference + Model 2 Inference` $\rightarrow$ `Binary Label Derivation` $\rightarrow$ `Consensus / Fallback Decision` $\rightarrow$ `Normalized Output Payload`.

### Audio Detection Architecture (V1)
* **Supporting Model:** `Sayantan090/audio-fake-detector` (`FAKE` → `AI`; `REAL` → `HUMAN`).
* **Primary Model:** `Mahmoud59/wav2vec2-fake-audio-detector` (`LABEL_0` → `AI`; `LABEL_1` → `HUMAN`), using a `0.90` AI-score threshold.
* **Ensemble Policy:** Model 2 must exceed the threshold and agree with Model 1 before an AI label is accepted.
* **Pipeline Flow:** `Audio File(s)` $\rightarrow$ `Model 1 Inference` $\rightarrow$ `Model 2 Inference` $\rightarrow$ `Agreement-Gated Threshold Decision` $\rightarrow$ `Confidence + Agreement Telemetry` $\rightarrow$ `Structured Result`.

### Video Detection Architecture (Experimental)

Video detection is maintained as a standalone experimental module.
It is not connected to `MultimodalAgent` or `modality_router.py`.

Four pretrained video-detection approaches were evaluated:

1. VideoMAE deepfake detector.
2. CommunityForensics ViT detector.
3. VideoMAE-K400 + V-PVP.
4. AEGIS video detector.

An independent validation set containing 39 unique videos was used:
19 AI-generated videos and 20 human-recorded videos. One byte-identical
duplicate was excluded before evaluation. This check does not establish
that the remaining videos are independent of the models' training data.

Model 3 was retained as the primary experimental candidate because
it achieved the strongest valid independent results among the
evaluated models:

- Accuracy: 64.10%
- Balanced accuracy: 63.82%
- AI precision: 66.67%
- AI recall: 52.63%
- F1 score: 58.82%
- Matthews correlation coefficient: 0.2839

No secondary model or ensemble is retained.

Model 1 is excluded from the final selection because its checkpoint
has unresolved compatibility issues with the installed Transformers
implementation. Its results should not be treated as a fully verified
comparison until compatibility is established and the model is
re-evaluated. Model 2 has inadequate AI recall, and Model 4 demonstrated
weak independent generalization.

These results are preliminary and do not establish production
reliability. The validation dataset is small, and dataset provenance
and potential training-data overlap still require verification.

See `results/validation/final_model_selection/FINAL_MODEL_DECISION.md`
for the detailed model-selection report.

**Important:** Retaining Model 3 as a research candidate does not mean
that it is integrated into the main application or ready for
production deployment.

### Latest Evaluation

The project retains the previously reported benchmark results below. The linked
Kaggle text and image datasets are the evaluation datasets already used for
project testing; another direct Kaggle download or evaluation run is not
required.

| Dataset source | Configuration | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Historical local benchmark (validated) | Gradient alone | 82.18% | 100.00% | 64.00% | 0.7805 |
| Historical local benchmark (validated) | Legacy two-of-three majority | 84.16% | 84.00% | 84.00% | 0.8400 |

The agent loads the three text models sequentially to reduce peak memory usage. An AI label is accepted only when all three models agree; otherwise the result is `likely_human`. The result reports each model score, vote counts, and agreement strength.

### Evaluation Datasets

These are the Kaggle dataset collections used for text and image evaluation:

- [AI vs. Human Text Detection Dataset](https://www.kaggle.com/datasets/itssabtain/ai-vs-human-text-detection-dataset)
- [Synthetic vs. Real Image Classifier](https://www.kaggle.com/datasets/itssabtain/image-detector-ai-vs-human)

The evaluation scripts first honor `MULTIMODAL_TEXT_DATASET_DIR` or
`MULTIMODAL_IMAGE_DATASET_DIR`, then use `data/<modality>/evaluation` when
local evaluation data is present. If it is absent, the shared dataset resolver
can download the corresponding Kaggle dataset and place its files under that
local data path.

## Relevant Repository Structure

```text
multimodal-ai-content-detection-agent/
│
├── src/
│   └── detectors/
│       ├── audio/
│       ├── image/
│       ├── text/
│       └── video/
│
├── scripts/
│   └── video_detector/
│       ├── model_1/
│       ├── model_3/
│       └── model_4/
│
└── results/
    └── validation/
        └── final_model_selection/
```

See [docs/architecture.md](docs/architecture.md) for the current routing
overview and [docs/audio-detector.md](docs/audio-detector.md) for the audio
execution graph, output contract, test commands, and evaluation artifacts.

## License
This project is licensed under the [Apache License 2.0](LICENSE).

## Quickstart & Testing
### Install Dependencies:
```Bash
pip install -r requirements.txt
```

### Run Standardized Tests:
```Bash
pytest -s
```

### Run the Text Detector:
```Bash
python3 scripts/text_detector/test_text_agent.py
```

### Run the Image Detector Smoke Test:
```Bash
python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from src.detectors.image import ImageDetector

with TemporaryDirectory() as directory:
    path = Path(directory) / "sample.png"
    Image.new("RGB", (224, 224), (120, 120, 120)).save(path)
    print(ImageDetector().predict(str(path)))
PY
```

### Run the Audio Detector:
```Bash
python3 scripts/audio_detector/pipeline.py --input path/to/audio.wav
```

Run the audio unit tests with:
```Bash
python3 -m pytest tests/test_audio_label_normalization.py tests/test_audio_detector_package.py -q
```

See [docs/audio-detector.md](docs/audio-detector.md) for the complete audio output schema, execution diagram, test commands, and evaluation artifact list.

For the non-video detector architecture and repeatable manual tests, see:

- [Detector Architecture and Dataflow](docs/detector-architecture.md)
- [Detector Manual Testing](docs/detector-manual-testing.md)

The project uses a virtual environment in `.venv`. Activate it first when the
system Python does not contain the required dependencies:

```Bash
source .venv/bin/activate
```

Detailed evaluation outputs are written to `results/`. Current video
comparison artifacts are under `results/model_comparison/`, and the final
experimental video selection report is under
`results/validation/final_model_selection/`.

### Development Approach
Learn $\rightarrow$ Experiment $\rightarrow$ Implement $\rightarrow$ Evaluate $\rightarrow$ Integrate $\rightarrow$ Deploy