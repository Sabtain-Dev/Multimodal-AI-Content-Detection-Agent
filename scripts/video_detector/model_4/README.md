# Model 4 — AEGIS Video Detector

## Overview

AEGIS is a multimodal video detector designed to distinguish fully AI-generated videos from real camera footage.

It is not primarily a face-swap or face-manipulation detector.

## Architecture

The model contains three branches:

1. Pixel Branch — DINOv2, LNP, and FFT features.
2. Motion Branch — LightFlowNet and a Temporal Transformer.
3. Consistency Branch — DINOv2 embeddings and temporal consistency features.

The three branches are combined using TripleFusion.

The model produces:
- Main AI probability.
- Three individual branch scores.
- Three pairwise branch scores.

## Upstream

Repository: https://github.com/MusapYildiz/ai_video_detection_benchmark

Hugging Face: https://huggingface.co/MusapYildiz/aegis-video-detector

License: MIT.

See `vendor/aegis/UPSTREAM_SOURCE.md` for source attribution.

## Checkpoint

The implemented loader expects the official Phase 2 checkpoint:

`checkpoint_best.pt`

The checkpoint belongs to Phase 2, Epoch 7. Download and validate it with:

```bash
python scripts/video_detector/model_4/download_checkpoint.py
```

The script downloads the checkpoint from
`MusapYildiz/aegis-video-detector`, stores it at
`scripts/video_detector/model_4/checkpoints/checkpoint_best.pt`, and
validates the file and `model_state` structure.

## Implementation Policy

- Preserve Models 1, 2, and 3.
- Keep the original AEGIS implementation isolated under `vendor/aegis/`.
- Keep project-specific compatibility and loading logic outside the vendored
  upstream modules.
- Use deterministic video preprocessing during evaluation.
- Do not tune thresholds on the final evaluation set.

## Current Status

Model 4 is implemented as a standalone experimental video detector.

- `download_checkpoint.py` downloads and validates the official checkpoint.
- `inference_utils.py` loads the checkpoint with strict state-dictionary
  matching, resolves CPU/CUDA execution, performs deterministic 16-frame
  preprocessing, and extracts the main AI probability plus branch diagnostics.
- `test_model_initialization.py` validates checkpoint loading and model
  initialization.
- `test_single_video.py` runs inference for one video.
- `run_independent_validation.py` runs all four video candidates over the
  validation manifest.
- `evaluate_independent_validation.py`, `compare_models.py`, and
  `finalize_model_selection.py` calculate metrics and produce the final
  model-selection report.

The Model 4 implementation is not connected to the main multimodal agent.
The main agent continues to reject video extensions.

## Validation Holdout

`prepare_validation.py` reserves a deterministic, stratified 20% holdout from
`data/ai/` and `data/human/` (seed `42`) and writes
`results/validation/validation_manifest.csv`. Because these are the existing
evaluation videos, this holdout is not an independent unseen validation set.
If `results/validation/validation_predictions.csv` is absent, the ensemble
evaluation filters the existing normalized predictions to this manifest and
reports that those predictions are reused rather than independently evaluated.

The independent validation workflow uses the separate validation dataset
under `data/validation/`, removes byte-identical duplicates, and writes
predictions and metrics to `results/validation/`.