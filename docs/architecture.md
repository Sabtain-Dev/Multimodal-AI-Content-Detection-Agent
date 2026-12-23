# System Architecture

---

## Implemented Scope

The current file-based multimodal agent supports text, image, and
audio inputs.

Supported extensions:

- Text: `.txt`, `.md`, `.csv`
- Image: `.jpg`, `.jpeg`, `.png`, `.webp`
- Audio: `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`

Video detection is maintained separately as an experimental research
module. Video files are not accepted by the main modality router.

The text route runs the three-model detector ensemble with an unanimous
AI-consensus policy. The audio route runs the two-model agreement-gated
ensemble. The image route loads both image classifiers and applies their
two-model decision policy.

The standalone video evaluation scripts compare four pretrained
approaches. Model 3 (VideoMAE-K400 + V-PVP) is retained as the
primary experimental candidate based on independent validation.
It is not integrated into the main agent.

## Main Agent and Experimental Video Boundary

```mermaid
flowchart LR
    subgraph MAIN["Main Multimodal Agent"]
        U["User"] --> MA["Multimodal Agent"]
        MA --> MR["Modality Router"]
        MR --> TD["Text Detector"]
        MR --> ID["Image Detector"]
        MR --> AD["Audio Detector"]
        TD --> DR["Detection Result"]
        ID --> DR
        AD --> DR
    end

    subgraph VIDEO["Standalone Experimental Video Module"]
        VR["Standalone Video Research Module"] --> FE["Four-Model Evaluation"]
        FE --> IS["Independent Model Selection"]
        IS --> M3["Model 3: Primary Experimental Candidate"]
    end
```

---

# Architecture Principles

| Principle          | Description                                         |
| ------------------ | --------------------------------------------------- |
| **Modular**        | Each modality has its own specialized detector      |
| **Extensible**     | New detectors can be added through the router       |
| **Scalable**       | FastAPI provides a lightweight asynchronous backend |
| **Intelligent**    | Detection Agent orchestrates the analysis pipeline  |
| **Evidence-Based** | Results are supported by detector-level evidence    |
| **Multi-Modal**    | Video combines visual and audio analysis            |
| **Image Inference** | Image detection runs a two-model ensemble           |
| **Unified Output** | All evidence is consolidated into one final report  |

---

## Current Image Detector Design

The image branch loads and runs two classifiers:

- `Ateeqq/ai-vs-human-image-detector` as the supporting model
- `haywoodsloan/ai-image-detector-deploy` as the primary decision model

The ensemble compares the binary labels from both models. If they agree, the shared label is kept. If they disagree, the model-2 decision wins and the confidence indicator is capped at `Moderate`. The result is returned in a normalized payload with the modality, label, score, and model-level telemetry. The multimodal agent runs both models by default; caller-provided scores remain supported for compatibility.

## Current Audio Detector Design

The audio detector runs Model 1 and Model 2. An AI label requires Model 2's AI probability to meet the `0.90` threshold and Model 1 to agree. Otherwise, the final label is `HUMAN`. The result includes each model's native and normalized label, model agreement, primary/final alignment, confidence indicator, and decision threshold. The audio branch returns its detection result through the multimodal agent's standardized output structure. See [audio-detector.md](./audio-detector.md) for the execution graph, result schema, tests, and evaluation artifacts.

For complete non-video detector structure and dataflow, see
[Detector Architecture and Dataflow](./detector-architecture.md). For
repeatable manual tests, see
[Detector Manual Testing](./detector-manual-testing.md).

---

## Standalone Video Research Module

The video research module is separate from the main multimodal
agent and is executed through scripts under `scripts/video_detector/`.

Four pretrained models were evaluated on an original benchmark
and an independent validation set.

The independent validation set contains 39 unique videos:
19 AI-generated and 20 human-recorded videos.

Model 3 (VideoMAE-K400 + V-PVP) achieved the strongest valid
independent result:

- Accuracy: 64.10%
- Balanced accuracy: 63.82%
- AI recall: 52.63%
- F1 score: 58.82%
- MCC: 0.2839

It is retained as a primary experimental candidate, not a
production-ready detector.

No secondary model or ensemble is recommended at this stage.

### Integration Boundary

The following files intentionally remain unchanged:

- `src/agent/modality_router.py`
- `src/agent/multimodal_agent.py`
- `src/agent/__init__.py`
- `tests/test_multimodal_agent.py`

The main agent must continue rejecting unsupported video extensions.

---
