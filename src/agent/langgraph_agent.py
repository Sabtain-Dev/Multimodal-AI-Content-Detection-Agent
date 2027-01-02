"""Deterministic LangGraph orchestration for multimodal detection.

The graph coordinates the existing text, image, and audio detectors.
It does not generate, reinterpret, or modify model predictions.

Video is intentionally excluded.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.modality_router import detect_modality
from src.agent.multimodal_agent import MultimodalAgent
from src.agent.response_schema import build_error_response


logger = logging.getLogger(__name__)


SupportedModality = Literal["text", "image", "audio"]


class DetectionGraphState(TypedDict, total=False):
    """Typed state passed between LangGraph nodes."""

    file_path: str
    text_content: Optional[str]

    modality: Optional[str]

    result: Optional[Dict[str, Any]]

    error: Optional[str]

    validation_passed: bool

    detector_executed: bool

    result_validated: bool


class LangGraphDetectionAgent:
    """Deterministic LangGraph agent for text, image, and audio.

    Existing detector implementations remain responsible for model
    inference, ensemble decisions, confidence indicators, and evidence.

    LangGraph controls workflow execution and validates the resulting
    response structure.
    """

    SUPPORTED_MODALITIES = {"text", "image", "audio"}

    def __init__(
        self,
        detector_agent: Optional[MultimodalAgent] = None,
    ) -> None:
        self.detector_agent = detector_agent or MultimodalAgent()

        self.graph = self._build_graph()

        logger.info(
            "LangGraph multimodal detection agent initialized."
        )

    # -----------------------------------------------------
    # Graph construction
    # -----------------------------------------------------

    def _build_graph(self):
        """Build and compile the deterministic detection graph."""

        workflow = StateGraph(DetectionGraphState)

        workflow.add_node(
            "validate_input",
            self._validate_input,
        )

        workflow.add_node(
            "identify_modality",
            self._identify_modality,
        )

        workflow.add_node(
            "detect_text",
            self._detect_text,
        )

        workflow.add_node(
            "detect_image",
            self._detect_image,
        )

        workflow.add_node(
            "detect_audio",
            self._detect_audio,
        )

        workflow.add_node(
            "normalize_result",
            self._normalize_result,
        )

        workflow.add_node(
            "validate_result",
            self._validate_result,
        )

        workflow.add_node(
            "finalize_response",
            self._finalize_response,
        )

        # Initial input validation.
        workflow.add_edge(
            START,
            "validate_input",
        )

        workflow.add_conditional_edges(
            "validate_input",
            self._route_after_input_validation,
            {
                "continue": "identify_modality",
                "error": "finalize_response",
            },
        )

        # Identify the file modality.
        workflow.add_conditional_edges(
            "identify_modality",
            self._route_by_modality,
            {
                "text": "detect_text",
                "image": "detect_image",
                "audio": "detect_audio",
                "error": "finalize_response",
            },
        )

        # All modality-specific detector nodes continue through
        # the same normalization and validation stages.
        workflow.add_edge(
            "detect_text",
            "normalize_result",
        )

        workflow.add_edge(
            "detect_image",
            "normalize_result",
        )

        workflow.add_edge(
            "detect_audio",
            "normalize_result",
        )

        workflow.add_edge(
            "normalize_result",
            "validate_result",
        )

        workflow.add_edge(
            "validate_result",
            "finalize_response",
        )

        workflow.add_edge(
            "finalize_response",
            END,
        )

        return workflow.compile()

    # -----------------------------------------------------
    # Node 1: Input validation
    # -----------------------------------------------------

    def _validate_input(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Validate the input file and optional text content."""

        file_path = state.get("file_path")

        if not file_path:
            error = ValueError(
                "A valid input file path is required."
            )

            return {
                "validation_passed": False,
                "error": str(error),
                "result": build_error_response(
                    file_path="",
                    modality=None,
                    error=error,
                ),
            }

        path = Path(file_path)

        if not path.exists():
            error = FileNotFoundError(
                f"Input file does not exist: {file_path}"
            )

            return {
                "validation_passed": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=str(path),
                    modality=None,
                    error=error,
                ),
            }

        if not path.is_file():
            error = ValueError(
                f"Input path is not a file: {file_path}"
            )

            return {
                "validation_passed": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=str(path),
                    modality=None,
                    error=error,
                ),
            }

        text_content = state.get("text_content")

        if text_content is not None:
            if not isinstance(text_content, str):
                error = TypeError(
                    "Text content must be a string."
                )

                return {
                    "validation_passed": False,
                    "error": str(error),
                    "result": build_error_response(
                        file_path=str(path),
                        modality=None,
                        error=error,
                    ),
                }

            if path.suffix.lower() in {".txt", ".md", ".csv"}:
                if not text_content.strip():
                    error = ValueError(
                        "Text content cannot be empty."
                    )

                    return {
                        "validation_passed": False,
                        "error": str(error),
                        "result": build_error_response(
                            file_path=str(path),
                            modality="text",
                            error=error,
                        ),
                    }

        return {
            "validation_passed": True,
            "error": None,
        }

    # -----------------------------------------------------
    # Routing after input validation
    # -----------------------------------------------------

    @staticmethod
    def _route_after_input_validation(
        state: DetectionGraphState,
    ) -> Literal["continue", "error"]:
        """Continue only when the input passes validation."""

        if state.get("validation_passed"):
            return "continue"

        return "error"

    # -----------------------------------------------------
    # Node 2: Modality identification
    # -----------------------------------------------------

    def _identify_modality(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Identify the modality using the existing router."""

        file_path = state["file_path"]

        try:
            modality = detect_modality(file_path)

            if modality not in self.SUPPORTED_MODALITIES:
                raise ValueError(
                    f"Unsupported modality: {modality}"
                )

            return {
                "modality": modality,
                "error": None,
            }

        except Exception as exc:
            logger.warning(
                "Modality identification failed: %s",
                exc,
            )

            return {
                "modality": None,
                "error": str(exc),
                "result": build_error_response(
                    file_path=file_path,
                    modality=None,
                    error=exc,
                ),
            }

    # -----------------------------------------------------
    # Conditional modality routing
    # -----------------------------------------------------

    @staticmethod
    def _route_by_modality(
        state: DetectionGraphState,
    ) -> Literal["text", "image", "audio", "error"]:
        """Select the detector node based on identified modality."""

        modality = state.get("modality")

        if modality == "text":
            return "text"

        if modality == "image":
            return "image"

        if modality == "audio":
            return "audio"

        return "error"

    # -----------------------------------------------------
    # Shared detector execution
    # -----------------------------------------------------

    def _execute_detector(
        self,
        state: DetectionGraphState,
        expected_modality: SupportedModality,
    ) -> Dict[str, Any]:
        """Execute the existing detector through MultimodalAgent.

        The existing agent remains responsible for:
        - Loading the appropriate detector.
        - Running model inference.
        - Applying the established ensemble policy.
        - Generating the standardized prediction.
        - Preserving model evidence and disagreement warnings.
        """

        file_path = state["file_path"]

        actual_modality = state.get("modality")

        if actual_modality != expected_modality:
            error = RuntimeError(
                "Graph routing mismatch: expected "
                f"{expected_modality}, received {actual_modality}."
            )

            return {
                "detector_executed": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=file_path,
                    modality=actual_modality,
                    error=error,
                ),
            }

        try:
            result = self.detector_agent.detect(
                file_path=file_path,
                text_content=state.get("text_content"),
                raise_errors=True,
            )

            if not isinstance(result, dict):
                raise TypeError(
                    "Detector agent must return a dictionary."
                )

            if result.get("status") != "success":
                raise RuntimeError(
                    "Detector execution did not return a successful result."
                )

            if result.get("modality") != expected_modality:
                raise RuntimeError(
                    "Detector returned an unexpected modality."
                )

            return {
                "result": result,
                "detector_executed": True,
                "error": None,
            }

        except Exception as exc:
            logger.exception(
                "%s detector execution failed.",
                expected_modality,
            )

            return {
                "detector_executed": False,
                "error": str(exc),
                "result": build_error_response(
                    file_path=file_path,
                    modality=expected_modality,
                    error=exc,
                ),
            }

    # -----------------------------------------------------
    # Node 3: Text detector
    # -----------------------------------------------------

    def _detect_text(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Execute the existing text detection pipeline."""

        return self._execute_detector(
            state,
            expected_modality="text",
        )

    # -----------------------------------------------------
    # Node 4: Image detector
    # -----------------------------------------------------

    def _detect_image(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Execute the existing image detection pipeline."""

        return self._execute_detector(
            state,
            expected_modality="image",
        )

    # -----------------------------------------------------
    # Node 5: Audio detector
    # -----------------------------------------------------

    def _detect_audio(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Execute the existing audio detection pipeline."""

        return self._execute_detector(
            state,
            expected_modality="audio",
        )

    # -----------------------------------------------------
    # Node 6: Result normalization
    # -----------------------------------------------------

    def _normalize_result(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Check the standardized result without changing predictions.

        Existing detector responses already follow the project's
        versioned response schema.

        This node deliberately does not recalculate:
        - prediction labels
        - prediction scores
        - confidence indicators
        - ensemble decisions
        - model thresholds
        """

        result = state.get("result")

        if not isinstance(result, dict):
            error = TypeError(
                "Detection result must be a dictionary."
            )

            return {
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        if result.get("status") == "error":
            # Preserve the detector's structured error response.
            return {
                "result": result,
            }

        # Preserve the original detector result and evidence.
        # Do not rebuild or reinterpret the prediction.
        return {
            "result": result,
        }

    # -----------------------------------------------------
    # Node 7: Result validation
    # -----------------------------------------------------

    def _validate_result(
        self,
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Validate the result structure and prediction integrity."""

        result = state.get("result")

        if not isinstance(result, dict):
            error = TypeError(
                "The final detection result is invalid."
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        # A detector error is already a valid standardized response.
        if result.get("status") == "error":
            return {
                "result_validated": True,
            }

        required_fields = {
            "schema_version",
            "status",
            "modality",
            "input",
            "prediction",
            "confidence",
            "models",
            "ensemble",
            "thresholds",
            "warnings",
            "limitations",
            "error",
        }

        missing_fields = required_fields - set(result)

        if missing_fields:
            error = ValueError(
                "Detection result is missing required fields: "
                + ", ".join(sorted(missing_fields))
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        if result.get("status") != "success":
            error = ValueError(
                "Detection result has an unsupported status."
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        if result.get("modality") != state.get("modality"):
            error = ValueError(
                "Detection result modality does not match "
                "the identified input modality."
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        prediction = result.get("prediction")

        if not isinstance(prediction, dict):
            error = ValueError(
                "Detection result contains an invalid prediction."
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        if prediction.get("label") not in {"AI", "HUMAN"}:
            error = ValueError(
                "Detection result contains an unsupported prediction label."
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        if not isinstance(result.get("models"), list):
            error = ValueError(
                "Detection model evidence must be a list."
            )

            return {
                "result_validated": False,
                "error": str(error),
                "result": build_error_response(
                    file_path=state.get("file_path", ""),
                    modality=state.get("modality"),
                    error=error,
                ),
            }

        for field in (
            "input",
            "confidence",
            "ensemble",
            "thresholds",
        ):
            if not isinstance(result.get(field), dict):
                error = ValueError(
                    f"Detection result field '{field}' must be a dictionary."
                )

                return {
                    "result_validated": False,
                    "error": str(error),
                    "result": build_error_response(
                        file_path=state.get("file_path", ""),
                        modality=state.get("modality"),
                        error=error,
                    ),
                }

        for field in ("warnings", "limitations"):
            if not isinstance(result.get(field), list):
                error = ValueError(
                    f"Detection result field '{field}' must be a list."
                )

                return {
                    "result_validated": False,
                    "error": str(error),
                    "result": build_error_response(
                        file_path=state.get("file_path", ""),
                        modality=state.get("modality"),
                        error=error,
                    ),
                }

        return {
            "result_validated": True,
            "error": None,
        }

    # -----------------------------------------------------
    # Node 8: Final response
    # -----------------------------------------------------

    @staticmethod
    def _finalize_response(
        state: DetectionGraphState,
    ) -> Dict[str, Any]:
        """Return the final standardized detection response."""

        result = state.get("result")

        if isinstance(result, dict):
            return {
                "result": result,
            }

        error = RuntimeError(
            "The graph completed without producing a valid response."
        )

        return {
            "result": build_error_response(
                file_path=state.get("file_path", ""),
                modality=state.get("modality"),
                error=error,
            ),
        }

    # -----------------------------------------------------
    # Public detection interface
    # -----------------------------------------------------

    def detect(
        self,
        file_path: str,
        text_content: Optional[str] = None,
        *,
        raise_errors: bool = False,
    ) -> Dict[str, Any]:
        """Run one detection request through the compiled graph.

        Args:
            file_path:
                Path to a supported text, image, or audio file.

            text_content:
                Optional text content. When supplied for a text file,
                this content is passed to the existing text detector.

            raise_errors:
                Retained for interface compatibility. Graph failures
                normally return standardized error responses.

        Returns:
            A standardized version 1.0 detection response.
        """

        initial_state: DetectionGraphState = {
            "file_path": str(file_path),
            "text_content": text_content,
            "modality": None,
            "result": None,
            "error": None,
            "validation_passed": False,
            "detector_executed": False,
            "result_validated": False,
        }

        try:
            final_state = self.graph.invoke(initial_state)

            result = final_state.get("result")

            if not isinstance(result, dict):
                raise RuntimeError(
                    "LangGraph did not return a valid result."
                )

            return result

        except Exception as exc:
            logger.exception(
                "LangGraph detection workflow failed."
            )

            if raise_errors:
                raise

            return build_error_response(
                file_path=str(file_path),
                modality=None,
                error=exc,
            )

    # -----------------------------------------------------
    # Model readiness interface
    # -----------------------------------------------------

    def get_model_status(self) -> Dict[str, bool]:
        """Report detector initialization without loading models."""

        return {
            "text": self.detector_agent._text_detector is not None,
            "image": self.detector_agent._image_detector is not None,
            "audio": self.detector_agent._audio_detector is not None,
        }