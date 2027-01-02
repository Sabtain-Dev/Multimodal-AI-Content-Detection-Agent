"""Application dependencies and detector lifecycle management."""

import logging
import threading
from functools import lru_cache
from typing import Any, Dict, Optional

from src.agent.langgraph_agent import LangGraphDetectionAgent


logger = logging.getLogger(__name__)


class DetectionService:
    """Shared LangGraph detection service.

    One LangGraph agent is reused across API requests.

    A resource lock protects lazy detector initialization and
    inference execution.
    """

    def __init__(self) -> None:
        self.agent = LangGraphDetectionAgent()

        self._lock = threading.RLock()

        logger.info(
            "LangGraph detection service created. "
            "Detector models will initialize lazily."
        )

    def detect(
        self,
        file_path: str,
        text_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute detection through the LangGraph workflow."""

        with self._lock:
            return self.agent.detect(
                file_path=file_path,
                text_content=text_content,
                raise_errors=True,
            )

    def get_model_status(self) -> Dict[str, bool]:
        """Report detector initialization without loading models."""

        return self.agent.get_model_status()


@lru_cache(maxsize=1)
def get_detection_service() -> DetectionService:
    """Return one cached detection service."""

    return DetectionService()