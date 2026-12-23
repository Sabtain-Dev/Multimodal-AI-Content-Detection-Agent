# Project Theory

## Project Title

Multimodal AI Content Detection Agent for Text, Image, Audio, and Video

## Problem Statement

The rapid development of generative AI has made it increasingly
difficult to distinguish between human-created and AI-generated
content across text, images, audio, and video.

## Proposed Solution

The current implementation uses pretrained detectors for text, image, and
audio, with a file-based orchestration layer that routes supported inputs to
the corresponding detection logic. The image route loads both image models;
caller-provided scores remain supported for compatibility. Video detection exists as a separate experimental
research module, but it is not integrated into the multimodal agent. The full
web/API reporting flow remains future work.

## Modalities

- **Text:** Three-model detector ensemble with unanimous AI consensus
- **Image:** Two-model inference and decision ensemble
- **Audio:** Two-model detector with an agreement-gated policy
- **Video:** Standalone experimental evaluation; not supported by the main agent

## Model Strategy

The initial version will use existing pretrained models.
Fine-tuning and training models from scratch are outside the
scope of V1.

## Intended Result

The system will provide a probabilistic assessment of whether
submitted content is likely AI-generated, together with model
information, confidence/evidence, and limitations.