# Detector Audit and Prioritized Repair Plan

**Audit target:** `feature/video-detector`  
**Repository:** `Sabtain-Dev/Multimodal-AI-Content-Detection-Agent`  
**Scope:** Text, Image, and Audio are the primary detectors. Video is documented separately as experimental and is not part of the main agent.

## 1. Repository baseline

The inspected branch contains:
- `src/agent/`: modality routing and multimodal orchestration.
- `src/detectors/text/`: three-model text detector and result dataclasses.
- `src/detectors/image/`: two-model image inference and ensemble policy.
- `src/detectors/audio/`: two-model audio inference and agreement-gated decision policy.
- `src/detectors/video/` and `scripts/video_detector/`: standalone experimental video work.
- `tests/`: detector and agent tests.
- `docs/`: architecture, modality documentation, and manual test procedures.
- `.github/workflows/ci.yml`: Python 3.12 CI, currently running `pytest -m "not slow"`.

The branch comparison observed during this audit reported `feature/video-detector` 3 commits ahead of `main` and 0 behind. Recheck the branch head before opening a PR because this is a point-in-time observation.

## 2. Detector implementation audit

### Text

**Observed implementation**
- Models: `Oxidane/tmr-ai-text-detector`, `mujian2026/multilingual-ai-text-detector`, and `ShantanuT01/gradient-ai-text-detector`.
- Models run sequentially to reduce peak memory use.
- Per-model AI scores are compared with model-specific thresholds.
- Final label is `likely_ai_generated` only when all three models predict AI.
- Otherwise the final label is `likely_human`.

**Findings**
- The source comment said “Majority Voting Logic”; the executable policy is unanimous AI acceptance. The comment must not misrepresent behavior.
- The main agent's average AI score is not the decision rule. The final label is based on votes.
- `agreement_strength` is an agreement descriptor, not a calibrated confidence value.
- Model scores have not been demonstrated to be calibrated probabilities.

**Required treatment**
- Preserve the unanimous AI policy until a labeled evaluation justifies changing it.
- Expose each model's prediction, AI score, and threshold in the common response.
- Do not label agreement strength as confidence.

### Image

**Observed implementation**
- Model 1: `Ateeqq/ai-vs-human-image-detector`, default AI threshold `0.70`.
- Model 2: `haywoodsloan/ai-image-detector-deploy`, default AI threshold `0.50`.
- If labels agree, the shared label is returned.
- If labels disagree, Model 2 determines the final label.
- Confidence is capped at `Moderate` on disagreement.
- Supplying both scores exercises the policy without image decoding or model inference.

**Findings**
- The image result's `model_score` is a final-class score derived from Model 2, not consistently an AI-class score.
- The agent previously exposed a generic `score` without defining its semantics.
- The optional raw-label arguments in the ensemble are not used by the inspected implementation.

**Required treatment**
- Preserve Model 2 fallback behavior.
- Report Model 1 and Model 2 evidence and thresholds separately.
- Name the score semantics explicitly; do not call it calibrated confidence.
- Keep precomputed-score tests distinct from real image inference tests.

### Audio

**Observed implementation**
- Model 1: `Sayantan090/audio-fake-detector`; `FAKE` maps to AI and `REAL` to HUMAN.
- Model 2: `Mahmoud59/wav2vec2-fake-audio-detector`; `LABEL_0` maps to AI and `LABEL_1` to HUMAN.
- Final AI requires Model 2 AI score at least `0.90` and Model 1 normalized label AI.
- Otherwise, final label is HUMAN.
- Both models are instantiated when the audio ensemble is constructed.

**Findings**
- The confidence helper used only the final score and ignored disagreement.
- A previously recorded Human.ogg run returned HUMAN while the confidence indicator was High despite model disagreement.
- The `0.90` value is a configured operating threshold. The inspected repository does not establish statistical calibration of this threshold.
- Audio model construction eagerly loads Hugging Face pipelines.

**Required treatment**
- Cap a High heuristic confidence indicator at Moderate when models disagree or the primary model's normalized label does not match the final decision.
- Describe the indicator as a heuristic, not calibrated confidence.
- Initialize the audio detector only when audio is requested.

## 3. Prioritized repair register

| Priority | Finding | Required action | Acceptance evidence |
|---|---|---|---|
| P0 | Generic score has inconsistent modality semantics | Add `score_semantics` and separate `ai_score` from final-class score | Response contract tests pass for all three modalities |
| P0 | Agent output omits consistent model and threshold evidence | Add versioned response schema with models, ensemble, thresholds, warnings, limitations | All successful modality responses contain the same top-level schema |
| P0 | Audio confidence ignores disagreement | Cap High heuristic indicator when agreement gate is contested | Audio confidence policy tests pass |
| P1 | Agent eagerly constructs all detectors | Lazy-initialize modality-specific detector | Instantiating agent does not load model pipelines |
| P1 | Agent errors are exception-only | Return structured error by default; preserve opt-in raising | Missing-file and detector-failure tests pass |
| P1 | Text comment conflicts with unanimous decision rule | Correct comment and document rule | Source and docs consistently state 3/3 AI required |
| P1 | Router accepts directories until later failure | Reject non-file paths at routing boundary | Directory test passes |
| P2 | CI excludes only tests marked slow, but some integration tests were model-backed and unmarked | Replace CI-path agent tests with deterministic fakes; reserve actual inference for manual/slow testing | CI suite passes without model downloads |
| P2 | Dependency requirements are unpinned | Freeze versions only after selecting and validating the project environment | Reproducible lock/constraints file generated from validated environment |

## 4. Video boundary

Video remains an experimental, standalone research module. Do not add video extensions to `modality_router.py`, do not instantiate a video detector in `MultimodalAgent`, and do not describe the experimental candidate as production-ready in this roadmap.

## 5. Phase acceptance

### Phase 1 — Repository and Detector Audit
- [x] Repository structure and integration boundary inspected.
- [x] Text, Image, and Audio audited independently.
- [x] Existing behavior and known risks recorded.
- [x] Independent test approach documented.
- [x] Prioritized repair register consolidated in this document.

### Phase 2 — Detector Repair and Stabilization
- [x] Text decision comment corrected without changing the decision policy.
- [x] Audio disagreement-aware confidence heuristic specified and implemented in the supplied patch.
- [x] Agent detector initialization made lazy in the supplied patch.
- [x] Router file validation and deterministic tests supplied.
- [ ] Local test suite executed after applying the patch.
- [ ] Real model inference smoke tests repeated in the target environment.

### Phase 3 — Standardized Response Architecture
- [x] Versioned response contract defined.
- [x] Model evidence, thresholds, score semantics, warnings, limitations, and errors represented.
- [x] Legacy top-level aliases retained for migration compatibility.
- [ ] Existing downstream consumers checked for assumptions about `score`, `confidence_indicator`, and exception behavior.
- [ ] Local tests and one real inference per modality completed.

**Important:** A code proposal and repository inspection do not constitute a passing test run. Phase 2 and Phase 3 are accepted only after the pending local checks are completed on the branch.