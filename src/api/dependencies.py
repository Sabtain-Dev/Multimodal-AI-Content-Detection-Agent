"""Application dependencies and detector lifecycle management."""

import logging
import threading
from functools import lru_cache
from typing import Any, Dict

from src.agent.multimodal_agent import MultimodalAgent


logger = logging.getLogger(__name__)


class DetectionService:
    """
    Shared detection service.

    One agent instance is reused across API requests.

    A resource lock protects lazy model initialization and inference.
    """

    def __init__(self) -> None:

        self.agent = MultimodalAgent()

        self._lock = threading.RLock()

        logger.info(
            "Detection service created. Models will initialize lazily."
        )

    def detect(
        self,
        file_path: str,
        text_content: str = None,
    ) -> Dict[str, Any]:
        """
        Execute detection through the existing multimodal agent.
        """

        with self._lock:

            return self.agent.detect(
                file_path=file_path,
                text_content=text_content,
                raise_errors=True,
            )

    def get_model_status(self) -> Dict[str, bool]:
        """
        Report whether detector instances have been initialized.

        This does not trigger model initialization.
        """

        return {
            "text": self.agent._text_detector is not None,
            "image": self.agent._image_detector is not None,
            "audio": self.agent._audio_detector is not None,
        }


@lru_cache(maxsize=1)
def get_detection_service() -> DetectionService:
    """
    Return one cached detection service.

    The same agent instance is reused across requests.
    """

    return DetectionService()