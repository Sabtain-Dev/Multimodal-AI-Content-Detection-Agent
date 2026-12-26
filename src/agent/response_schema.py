"""Versioned response helpers for the multimodal detection agent.

Scores are model outputs or aggregates, not calibrated probabilities unless a
separate calibration study explicitly establishes that property.
"""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "1.0"


def _input_metadata(file_path: str) -> Dict[str, Any]:
    path = Path(file_path)
    mime_type, _ = mimetypes.guess_type(path.name)
    return {
        "file_name": path.name,
        "file_extension": path.suffix.lower(),
        "mime_type": mime_type,
    }


def build_success_response(
    *,
    file_path: str,
    modality: str,
    label: str,
    score: float,
    ai_score: float,
    score_semantics: str,
    confidence: Dict[str, Any],
    models: List[Dict[str, Any]],
    ensemble: Dict[str, Any],
    thresholds: Dict[str, Any],
    warnings: Optional[List[str]] = None,
    limitations: Optional[List[str]] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical response while retaining legacy top-level aliases."""
    warning_list = list(warnings or [])
    limitation_list = list(limitations or [])

    response = {
        "schema_version": SCHEMA_VERSION,
        "status": "success",
        "modality": modality,
        "input": _input_metadata(file_path),
        "prediction": {
            "label": label,
            "score": round(float(score), 6),
            "ai_score": round(float(ai_score), 6),
            "score_semantics": score_semantics,
        },
        "confidence": confidence,
        "models": models,
        "ensemble": ensemble,
        "thresholds": thresholds,
        "warnings": warning_list,
        "limitations": limitation_list,
        "error": None,
    }

    # Backwards-compatible aliases for existing callers.
    response.update(
        {
            "label": label,
            "score": round(float(score), 6),
            "confidence_indicator": confidence.get("indicator"),
            "details": details or {},
            "file_name": Path(file_path).name,
        }
    )
    return response


def build_error_response(
    *,
    file_path: str,
    modality: Optional[str],
    error: Exception,
) -> Dict[str, Any]:
    """Return a structured error without exposing a traceback to API callers."""
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "error",
        "modality": modality,
        "input": _input_metadata(file_path),
        "prediction": None,
        "confidence": {"indicator": None, "basis": "not_available"},
        "models": [],
        "ensemble": {},
        "thresholds": {},
        "warnings": [],
        "limitations": [],
        "error": {
            "type": type(error).__name__,
            "message": str(error),
        },
        # Backwards-compatible aliases.
        "label": None,
        "score": None,
        "confidence_indicator": None,
        "details": {},
        "file_name": Path(file_path).name,
    }