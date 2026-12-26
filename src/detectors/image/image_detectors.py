"""
Main ImageDetector implementation class for production inference integration.
"""
import logging
from pathlib import Path
from typing import Dict, Any
from typing import Optional

import torch
from transformers import pipeline

from .ensemble import evaluate_image_ensemble
from .label_normalization import normalize_image_label

logger = logging.getLogger(__name__)

MODEL_1_NAME = "Ateeqq/ai-vs-human-image-detector"
MODEL_2_NAME = "haywoodsloan/ai-image-detector-deploy"


class ImageDetector:
    """
    Detector class managing dual-model image analysis pipeline.
    """

    def __init__(
        self,
        m1_threshold: float = 0.70,
        m2_threshold: float = 0.50,
        device: Optional[int] = None,
    ):
        if not 0.0 <= m1_threshold <= 1.0:
            raise ValueError("m1_threshold must be between 0.0 and 1.0")
        if not 0.0 <= m2_threshold <= 1.0:
            raise ValueError("m2_threshold must be between 0.0 and 1.0")

        self.m1_threshold = m1_threshold
        self.m2_threshold = m2_threshold
        self.device = (
            device
            if device is not None
            else (0 if torch.cuda.is_available() else -1)
        )
        self._classifiers = {}

    def _load_classifier(self, model_name: str):
        if model_name not in self._classifiers:
            self._classifiers[model_name] = pipeline(
                "image-classification",
                model=model_name,
                device=self.device,
            )
        return self._classifiers[model_name]

    def _predict_model(self, model_name: str, image_path: str) -> float:
        classifier = self._load_classifier(model_name)
        predictions = classifier(image_path, top_k=None)

        if not predictions:
            raise ValueError(f"Image model returned no predictions: {model_name}")

        if isinstance(predictions, dict):
            predictions = [predictions]

        for prediction in predictions:
            label = normalize_image_label(prediction["label"])
            score = float(prediction["score"])
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Image model returned an invalid score: {model_name}"
                )
            if label == "AI":
                return score

        top_prediction = predictions[0]
        top_label = normalize_image_label(top_prediction["label"])
        top_score = float(top_prediction["score"])
        if top_label == "HUMAN":
            return 1.0 - top_score

        raise ValueError(
            f"Image model returned no usable AI/HUMAN label: {model_name}"
        )

    def predict(
        self,
        image_path: str,
        m1_score: Optional[float] = None,
        m2_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Processes image inputs through active ensemble decision pipeline.
        
        Supplying both scores preserves the pre-computed-score API. If either
        score is omitted, the corresponding image model is run.
        """
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {path}")

        logger.info(f"Running ImageDetector on: {image_path}")
        if m1_score is None:
            m1_score = self._predict_model(MODEL_1_NAME, str(path))
        if m2_score is None:
            m2_score = self._predict_model(MODEL_2_NAME, str(path))

        return evaluate_image_ensemble(
            m1_score=m1_score,
            m2_score=m2_score,
            m1_threshold=self.m1_threshold,
            m2_threshold=self.m2_threshold,
        )