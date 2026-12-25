import gc
from typing import Optional

import torch

from .detector import TextAIDetector
from .schemas import EnsembleTextResult, ModelResultSummary

TMR_MODEL_NAME = "Oxidane/tmr-ai-text-detector"
MULTILINGUAL_MODEL_NAME = "mujian2026/multilingual-ai-text-detector"
GRADIENT_MODEL_NAME = "ShantanuT01/gradient-ai-text-detector"


class TextDetectorEnsemble:
    """Sequential three-model ensemble with unanimous AI acceptance."""

    def __init__(
        self,
        tmr_threshold: float = 0.70,
        multilingual_threshold: float = 0.50,
        gradient_threshold: float = 0.50,
        device: Optional[str] = None,
    ):
        for name, value in (
            ("tmr_threshold", tmr_threshold),
            ("multilingual_threshold", multilingual_threshold),
            ("gradient_threshold", gradient_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")

        self.tmr_threshold = tmr_threshold
        self.multilingual_threshold = multilingual_threshold
        self.gradient_threshold = gradient_threshold
        self.device = device

    def _free_memory(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_single_detector(self, model_name: str, threshold: float, text: str):
        detector = TextAIDetector(
            model_name=model_name,
            threshold=threshold,
            device=self.device,
        )
        result = detector.detect(text)
        del detector
        self._free_memory()
        return result

    def detect(self, text: str) -> EnsembleTextResult:
        # Run sequentially to reduce peak model memory use.
        tmr_res = self._run_single_detector(
            TMR_MODEL_NAME, self.tmr_threshold, text
        )
        multi_res = self._run_single_detector(
            MULTILINGUAL_MODEL_NAME, self.multilingual_threshold, text
        )
        grad_res = self._run_single_detector(
            GRADIENT_MODEL_NAME, self.gradient_threshold, text
        )

        summaries = [
            ModelResultSummary(
                model_name=result.model_name,
                ai_score=result.ai_score,
                human_score=result.human_score,
                prediction=result.prediction,
                threshold_used=result.threshold_used,
            )
            for result in (tmr_res, multi_res, grad_res)
        ]
        tmr_summary, multi_summary, grad_summary = summaries

        predictions = [
            tmr_res.prediction,
            multi_res.prediction,
            grad_res.prediction,
        ]
        ai_votes = predictions.count("likely_ai_generated")
        human_votes = predictions.count("likely_human")

        # This is unanimous AI acceptance, not ordinary majority voting.
        if ai_votes == 3:
            final_prediction = "likely_ai_generated"
            agreement_strength = "Strong"
        else:
            final_prediction = "likely_human"
            agreement_strength = "Strong" if human_votes == 3 else "Moderate"

        warning = tmr_res.warning or multi_res.warning or grad_res.warning

        return EnsembleTextResult(
            modality="text",
            final_prediction=final_prediction,
            votes_ai=ai_votes,
            votes_human=human_votes,
            agreement_strength=agreement_strength,
            tmr=tmr_summary,
            multilingual=multi_summary,
            gradient=grad_summary,
            warning=warning,
        )