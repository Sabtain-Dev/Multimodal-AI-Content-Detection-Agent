# Final Video Detector Model Selection Report

## 1. Evaluation scope

- Original evaluation: 40 videos (20 AI, 20 HUMAN).
- Independent evaluation: 39 unique videos (19 AI, 20 HUMAN).
- One byte-identical duplicate was excluded from the independent set.
- Existing thresholds were retained; no threshold tuning was performed.
- Independent inference completed for all four models.
- Total reported CPU inference time across all four models: 13 minutes 59 seconds.
- Per-model inference time and peak memory were not separately measured.

The independent set is only fully independent if its videos were not used in training, checkpoint selection, or earlier development.

## 2. Independent validation results

| Model | Accuracy | Balanced accuracy | AI precision | AI recall | F1 | MCC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Model 1 - VideoMAE | 0.5385 | 0.5408 | 0.5217 | 0.6316 | 0.5714 | 0.0829 | N/A |
| Model 2 - CommunityForensics | 0.5385 | 0.5263 | 1.0000 | 0.0526 | 0.1000 | 0.1664 | N/A |
| Model 3 - VideoMAE-K400 + V-PVP | 0.6410 | 0.6382 | 0.6667 | 0.5263 | 0.5882 | 0.2839 | 0.6868 |
| Model 4 - AEGIS | 0.4872 | 0.4868 | 0.4737 | 0.4737 | 0.4737 | -0.0263 | 0.6289 |

### Interpretation

- Model 3 achieved the strongest valid independent results: 64.10% accuracy, 63.82% balanced accuracy, and MCC 0.2839.
- Model 2 achieved 100% AI precision but only 5.26% AI recall. It missed almost all AI videos and is unsuitable as a standalone detector.
- Model 4 declined from 67.50% original accuracy to 48.72% independent accuracy. Its independent MCC was negative.
- Model 1's metrics are not valid for final selection because its checkpoint did not load all expected attention-bias parameters.

## 3. Independent error analysis

| Model | Total errors | False positives | False negatives |
|---|---:|---:|---:|
| Model 1 - VideoMAE | 18 | 11 | 7 |
| Model 2 - CommunityForensics | 18 | 0 | 18 |
| Model 3 - VideoMAE-K400 + V-PVP | 14 | 5 | 9 |
| Model 4 - AEGIS | 20 | 10 | 10 |

- Videos analyzed: 39.
- Total model errors: 70.
- Unanimously wrong videos: 1.
- Unanimously correct videos: 4.

The detailed per-video error list is in `independent_difficult_videos.csv`.

## 4. Original versus independent performance

| Model | Original accuracy | Independent accuracy | Change |
|---|---:|---:|---:|
| Model 1 - VideoMAE | 0.6250 | 0.5385 | -0.0865 |
| Model 2 - CommunityForensics | 0.6000 | 0.5385 | -0.0615 |
| Model 3 - VideoMAE-K400 + V-PVP | 0.5250 | 0.6410 | 0.1160 |
| Model 4 - AEGIS | 0.6750 | 0.4872 | -0.1878 |

The original and independent datasets are different in size and composition. Performance changes are descriptive and should not be interpreted as a controlled statistical comparison.

## 5. Model suitability

| Model | Detection assessment | Complexity | Decision |
|---|---|---|---|
| Model 1 - VideoMAE | Not reliable for selection | Medium | Exclude until checkpoint compatibility is fixed |
| Model 2 - CommunityForensics | Very poor AI recall | Low to medium | Do not retain as a detector |
| Model 3 - VideoMAE-K400 + V-PVP | Best valid independent result | Medium | Retain as primary candidate |
| Model 4 - AEGIS | Weak independent generalization | High | Do not retain as a production secondary model |

### Runtime and memory

- The four-model independent run took 13 minutes 59 seconds on CPU.
- Per-model latency was not recorded, so individual speed rankings cannot be established.
- Peak RAM and VRAM were not recorded, so memory comparisons cannot be established.
- Model 4 has the highest implementation complexity because it uses multiple visual and motion components.

## 6. Final retention decision

### Primary candidate: Model 3 - VideoMAE-K400 + V-PVP

Retain Model 3 as the primary video-detection candidate. It has the best valid independent performance among the evaluated models. Its results are still moderate, not sufficient to claim production-grade reliability.

### Secondary model: None

Do not retain a secondary model at this stage:

- Model 1 is excluded until its checkpoint-loading incompatibility is resolved and re-evaluated.
- Model 2 has inadequate AI recall.
- Model 4 has weak independent performance and adds substantial implementation complexity.

### Required before production

1. Verify Model 3 on a larger, provenance-checked independent dataset.
2. Include diverse AI-generation methods, resolutions, compression levels, durations, and real-camera footage.
3. Measure per-video latency and peak memory on the intended deployment hardware.
4. Evaluate false-positive and false-negative costs against the actual application requirements.
5. Do not describe the detector as definitive proof that a video is AI-generated. Treat predictions as probabilistic evidence.

## 7. Important limitations

- The independent set contains only 39 videos.
- A byte-level duplicate audit does not detect re-encoded, cropped, or otherwise transformed duplicates.
- Dataset provenance and training-set overlap must be verified.
- Model 1's independent results are compromised by checkpoint loading.
- Model scores from different models are not assumed to be calibrated or directly comparable.
- No ensemble is recommended: exploratory voting did not outperform the best valid standalone candidate.

## 8. Decision summary

**Retain Model 3 as the primary candidate. Do not retain a secondary model for now. Keep Model 1 excluded pending a verified checkpoint compatibility fix.**
