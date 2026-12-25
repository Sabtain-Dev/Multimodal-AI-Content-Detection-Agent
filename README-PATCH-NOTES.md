# Patch bundle contents

This bundle is a proposed set of copy-over files for the inspected
`feature/video-detector` branch. Extract the ZIP at the repository root so
the paths in the archive map directly to the repository.

## Included replacements

- `src/agent/response_schema.py` — new versioned response helper.
- `src/agent/multimodal_agent.py` — lazy detector construction and standardized success/error responses.
- `src/agent/modality_router.py` — file-only routing; Video remains unsupported.
- `src/detectors/audio/label_normalization.py` — explicit score validation and disagreement-aware heuristic.
- `src/detectors/audio/ensemble.py` — confidence cap when agreement is contested.
- `src/detectors/text/ensemble.py` — threshold validation and corrected policy comment.
- `tests/test_multimodal_agent.py` — deterministic fake-detector tests.
- `tests/test_audio_confidence_policy.py` — new audio confidence tests.
- `.github/workflows/ci.yml` — deterministic CI on feature branch pushes and PRs to main.
- `docs/detector-audit-and-repair-plan.md` — Phase 1 audit register.
- `docs/detector-response-schema.md` — Phase 3 response contract.
- `docs/audio-detector.md` — corrected audio threshold/confidence documentation.
- `docs/phase-completion-checklist.md` — application and acceptance steps.

## Apply safely

1. Confirm the working branch is `feature/video-detector`.
2. Review `git status --short` and preserve unrelated changes.
3. Extract at the repository root and inspect `git diff`.
4. Run the deterministic tests and then the full suite.
5. Run real model inference for each modality.
6. Review downstream UI/API code before relying on the new nested response fields.

The patch is not committed to GitHub and has not been executed against your
local model environment. Do not mark Phases 2 and 3 accepted until validation
passes locally.