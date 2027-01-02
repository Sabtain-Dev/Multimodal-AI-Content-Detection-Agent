"""Tests for FastAPI lifecycle and service readiness."""

import pytest
from fastapi.testclient import TestClient

from src.api import main


class FakeReadyService:
    """A service whose models have not yet been initialized."""

    def detect(self, file_path, text_content=None):
        return {}

    def get_model_status(self):
        return {
            "text": False,
            "image": False,
            "audio": False,
        }


class BrokenModelStatusService:
    """A service that cannot report model initialization status."""

    def detect(self, file_path, text_content=None):
        return {}

    def get_model_status(self):
        raise RuntimeError("Model status unavailable.")


# ---------------------------------------------------------
# Application lifecycle tests
# ---------------------------------------------------------

def test_lifespan_sets_running_and_stopped():
    """Verify application startup and shutdown state."""

    with TestClient(main.app):
        assert main.app.state.lifecycle_status == "running"

    assert main.app.state.lifecycle_status == "stopped"


def test_lifespan_does_not_initialize_detection_models(
    monkeypatch,
):
    """Application startup must not create detector models."""

    def fail_if_called():
        raise AssertionError(
            "Detection service should not be created during startup."
        )

    monkeypatch.setattr(
        main,
        "get_detection_service",
        fail_if_called,
    )

    with TestClient(main.app):
        assert main.app.state.lifecycle_status == "running"


# ---------------------------------------------------------
# Readiness tests
# ---------------------------------------------------------

def test_readiness_accepts_lazy_uninitialized_models(
    monkeypatch,
):
    """
    A valid detection service is ready even if its models
    have not been initialized yet.
    """

    fake_service = FakeReadyService()

    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: fake_service,
    )

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["ready"] is True
    assert data["status"] == "ready"

    assert data["models"]["text"]["initialized"] is False
    assert data["models"]["image"]["initialized"] is False
    assert data["models"]["audio"]["initialized"] is False

    assert (
        data["models"]["text"]["initialization_strategy"]
        == "lazy"
    )


def test_readiness_rejects_unavailable_service(
    monkeypatch,
):
    """A service-construction failure must return HTTP 503."""

    def raise_service_error():
        raise RuntimeError(
            "Unable to create detection service."
        )

    monkeypatch.setattr(
        main,
        "get_detection_service",
        raise_service_error,
    )

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 503

    data = response.json()

    assert data["status"] == "error"
    assert data["error"]["type"] == "HTTPException"


def test_readiness_rejects_missing_detection_interface(
    monkeypatch,
):
    """A service without detect() is not ready."""

    class InvalidService:
        def get_model_status(self):
            return {
                "text": False,
                "image": False,
                "audio": False,
            }

    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: InvalidService(),
    )

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 503


def test_readiness_rejects_model_status_failure(
    monkeypatch,
):
    """A model-status exception must return HTTP 503."""

    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: BrokenModelStatusService(),
    )

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 503


def test_readiness_rejects_missing_modality_status(
    monkeypatch,
):
    """All supported modalities must be reported."""

    class IncompleteService:
        def detect(self, file_path, text_content=None):
            return {}

        def get_model_status(self):
            return {
                "text": False,
                "image": False,
            }

    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: IncompleteService(),
    )

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 503


def test_readiness_rejects_non_boolean_model_status(
    monkeypatch,
):
    """Model initialization states must be Boolean."""

    class InvalidStatusService:
        def detect(self, file_path, text_content=None):
            return {}

        def get_model_status(self):
            return {
                "text": "not initialized",
                "image": False,
                "audio": False,
            }

    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: InvalidStatusService(),
    )

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 503