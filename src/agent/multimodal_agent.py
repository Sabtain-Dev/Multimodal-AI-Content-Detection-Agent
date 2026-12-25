"""High-level orchestration for text, image, and audio detection."""
from pathlib import Path
from typing import Any, Dict, Optional

from src.detectors.audio import PrimaryDecisionAudioEnsemble
from src.detectors.image import ImageDetector
from src.detectors.text import TextDetectorEnsemble

from .modality_router import detect_modality
from .response_schema import build_error_response, build_success_response


GENERAL_LIMITATIONS = [
    "Model scores are not calibrated probabilities unless separately validated.",
    "AI-content detection is probabilistic and can produce false positives or false negatives.",
]


class MultimodalAgent:
    """Route supported files to lazily initialized modality-specific detectors.

    Inject detector instances in tests or applications that manage model
    lifecycle themselves. Errors are returned in the versioned response by
    default; pass raise_errors=True to retain exception-based behavior.
    """

    def __init__(
        self,
        text_detector: Optional[Any] = None,
        image_detector: Optional[Any] = None,
        audio_detector: Optional[Any] = None,
    ) -> None:
        self._text_detector = text_detector
        self._image_detector = image_detector
        self._audio_detector = audio_detector

    @property
    def text_detector(self):
        if self._text_detector is None:
            self._text_detector = TextDetectorEnsemble()
        return self._text_detector

    @property
    def image_detector(self):
        if self._image_detector is None:
            self._image_detector = ImageDetector()
        return self._image_detector

    @property
    def audio_detector(self):
        if self._audio_detector is None:
            # AudioDetectorModel currently loads its HF pipelines at creation.
            # Keep this initialization inside the audio route.
            self._audio_detector = PrimaryDecisionAudioEnsemble()
        return self._audio_detector

    @staticmethod
    def _text_response(path: Path, raw_result: Any) -> Dict[str, Any]:
        final_prediction = getattr(raw_result, "final_prediction", "likely_human")
        label = "AI" if final_prediction == "likely_ai_generated" else "HUMAN"

        summaries = [
            ("tmr", getattr(raw_result, "tmr", None)),
            ("multilingual", getattr(raw_result, "multilingual", None)),
            ("gradient", getattr(raw_result, "gradient", None)),
        ]
        model_results = []
        for key, item in summaries:
            if item is None:
                continue
            model_prediction = getattr(item, "prediction", "likely_human")
            model_results.append(
                {
                    "name": getattr(item, "model_name", key),
                    "label": "AI" if model_prediction == "likely_ai_generated" else "HUMAN",
                    "ai_score": float(getattr(item, "ai_score", 0.0)),
                    "human_score": float(getattr(item, "human_score", 0.0)),
                    "threshold": float(getattr(item, "threshold_used", 0.5)),
                }
            )

        ai_scores = [item["ai_score"] for item in model_results]
        mean_ai_score = sum(ai_scores) / len(ai_scores) if ai_scores else 0.0
        votes_ai = int(getattr(raw_result, "votes_ai", 0))
        votes_human = int(getattr(raw_result, "votes_human", 0))
        agreement_strength = getattr(raw_result, "agreement_strength", None)
        warning = getattr(raw_result, "warning", None)
        warnings = [warning] if warning else []

        ensemble = {
            "decision_rule": "unanimous_ai_consensus",
            "votes_ai": votes_ai,
            "votes_human": votes_human,
            "models_agree": votes_ai == 3 or votes_human == 3,
            "agreement_strength": agreement_strength,
        }
        confidence = {
            "indicator": None,
            "basis": "not_estimated",
            "agreement_strength": agreement_strength,
            "note": "Agreement strength is not a calibrated confidence estimate.",
        }
        thresholds = {
            item["name"]: item["threshold"]
            for item in model_results
        }

        response = build_success_response(
            file_path=str(path),
            modality="text",
            label=label,
            score=mean_ai_score,
            ai_score=mean_ai_score,
            score_semantics="mean_of_model_ai_scores_not_calibrated",
            confidence=confidence,
            models=model_results,
            ensemble=ensemble,
            thresholds=thresholds,
            warnings=warnings,
            limitations=GENERAL_LIMITATIONS
            + ["The final text label follows unanimous AI voting, not the mean score."],
            details={
                "raw_prediction": final_prediction,
                "votes_ai": votes_ai,
                "votes_human": votes_human,
                "agreement_strength": agreement_strength,
                "warning": warning,
            },
        )
        # Preserve the historical text alias for existing clients. The
        # versioned confidence.indicator remains null because agreement is
        # not a calibrated confidence estimate.
        response["confidence_indicator"] = agreement_strength
        return response

    def _image_response(self, path: Path, raw_result: Dict[str, Any]) -> Dict[str, Any]:
        label = str(raw_result.get("label", "HUMAN")).upper()
        label = "AI" if label in {"AI", "FAKE"} else "HUMAN"
        final_class_score = float(raw_result.get("model_score", 0.0))
        ai_score = final_class_score if label == "AI" else 1.0 - final_class_score

        model_results = []
        for key in ("model_1", "model_2"):
            item = raw_result.get(key) or {}
            if item:
                model_results.append(
                    {
                        "name": item.get("name", key),
                        "label": item.get("label"),
                        "ai_score": item.get("score"),
                        "threshold": (
                            self.image_detector.m1_threshold if key == "model_1"
                            else self.image_detector.m2_threshold
                        ),
                    }
                )

        models_agree = bool(raw_result.get("models_agree", False))
        confidence_indicator = raw_result.get("confidence_indicator")
        warnings = [] if models_agree else [
            "Image models disagree; the configured Model 2 fallback policy selected the final label."
        ]
        thresholds = {
            "model_1_ai_score": getattr(self.image_detector, "m1_threshold", 0.70),
            "model_2_ai_score": getattr(self.image_detector, "m2_threshold", 0.50),
        }
        ensemble = {
            "decision_rule": raw_result.get("decision_mode", "model_2_primary_fallback"),
            "models_agree": models_agree,
        }
        confidence = {
            "indicator": confidence_indicator,
            "basis": "model_2_score_heuristic_capped_on_disagreement",
            "calibrated": False,
        }

        return build_success_response(
            file_path=str(path),
            modality="image",
            label=label,
            score=final_class_score,
            ai_score=ai_score,
            score_semantics="model_2_final_class_score_not_calibrated",
            confidence=confidence,
            models=model_results,
            ensemble=ensemble,
            thresholds=thresholds,
            warnings=warnings,
            limitations=GENERAL_LIMITATIONS
            + ["The final image decision follows Model 2 when model labels disagree."],
            details={
                "models_agree": models_agree,
                "model_1": raw_result.get("model_1", {}),
                "model_2": raw_result.get("model_2", {}),
                "decision_mode": raw_result.get("decision_mode"),
            },
        )

    def _audio_response(self, path: Path, raw_result: Dict[str, Any]) -> Dict[str, Any]:
        label = str(raw_result.get("label", "HUMAN")).upper()
        label = "AI" if label in {"AI", "FAKE"} else "HUMAN"
        final_class_score = float(raw_result.get("model_score", 0.0))
        ai_score = final_class_score if label == "AI" else 1.0 - final_class_score

        model_results = []
        for key in ("model_1", "model_2"):
            item = raw_result.get(key) or {}
            if item:
                model_results.append(
                    {
                        "name": item.get("name", key),
                        "raw_label": item.get("raw_label"),
                        "label": item.get("normalized_label"),
                        "score": item.get("score"),
                        "ai_score": item.get("ai_score"),
                    }
                )

        models_agree = bool(raw_result.get("models_agree", False))
        primary_agrees = bool(raw_result.get("primary_agrees_with_final", False))
        confidence_indicator = raw_result.get("confidence_indicator")
        warnings = []
        if not models_agree:
            warnings.append("Audio models disagree; the agreement gate selected HUMAN.")
        if not primary_agrees:
            warnings.append("The primary model's normalized label does not match the final ensemble label.")

        threshold = float(raw_result.get("decision_threshold", 0.90))
        ensemble = {
            "decision_rule": "model_2_threshold_and_model_1_ai_agreement",
            "models_agree": models_agree,
            "primary_agrees_with_final": primary_agrees,
            "decision_model": raw_result.get("decision_model"),
        }
        confidence = {
            "indicator": confidence_indicator,
            "basis": "model_2_score_heuristic_capped_on_disagreement_or_gate_override",
            "calibrated": False,
        }

        return build_success_response(
            file_path=str(path),
            modality="audio",
            label=label,
            score=final_class_score,
            ai_score=ai_score,
            score_semantics="model_2_final_class_score_not_calibrated",
            confidence=confidence,
            models=model_results,
            ensemble=ensemble,
            thresholds={"model_2_ai_score": threshold},
            warnings=warnings,
            limitations=GENERAL_LIMITATIONS
            + ["An AI result requires Model 2 to meet its threshold and Model 1 to predict AI."],
            details={
                "decision_model": raw_result.get("decision_model"),
                "decision_threshold": threshold,
                "models_agree": models_agree,
                "primary_agrees_with_final": primary_agrees,
                "model_1": raw_result.get("model_1", {}),
                "model_2": raw_result.get("model_2", {}),
            },
        )

    def detect(
        self,
        file_path: str,
        text_content: Optional[str] = None,
        image_m1_score: Optional[float] = None,
        image_m2_score: Optional[float] = None,
        *,
        raise_errors: bool = False,
    ) -> Dict[str, Any]:
        """Detect one file and return the versioned shared response.

        `raise_errors=True` raises detector/input exceptions instead of
        returning `status="error"`.
        """
        path = Path(file_path)
        modality = None
        try:
            modality = detect_modality(str(path))
            if not path.is_file():
                raise ValueError(f"Input path is not a file: {path}")

            if modality == "text":
                content = (
                    text_content
                    if text_content is not None
                    else path.read_text(encoding="utf-8")
                )
                return self._text_response(path, self.text_detector.detect(content))

            if modality == "image":
                raw_result = self.image_detector.predict(
                    image_path=str(path),
                    m1_score=image_m1_score,
                    m2_score=image_m2_score,
                )
                return self._image_response(path, raw_result)

            if modality == "audio":
                raw_result = self.audio_detector.predict(str(path))
                return self._audio_response(path, raw_result)

            raise ValueError(f"Unsupported modality: {modality}")
        except Exception as exc:
            if raise_errors:
                raise
            return build_error_response(
                file_path=str(path),
                modality=modality,
                error=exc,
            )