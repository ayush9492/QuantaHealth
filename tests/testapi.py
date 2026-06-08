"""Tests for API schemas and routing."""
import pytest
from src.api.schemas import PredictRequest, PredictResponse


def test_predict_request_validates():
    req = PredictRequest(drug_a="Aspirin", drug_b="Warfarin")
    assert req.drug_a == "Aspirin"


def test_predict_request_rejects_empty():
    with pytest.raises(ValueError):
        PredictRequest(drug_a="", drug_b="Warfarin")


def test_predict_response_schema():
    resp = PredictResponse(
        drug_a="Aspirin", drug_b="Warfarin",
        severity="Major", confidence=0.87,
        probabilities={"Major": 0.87, "Moderate": 0.10, "Minor": 0.03},
        model_used="classical", inference_ms=23.4,
    )
    assert resp.confidence == 0.87
    assert resp.severity == "Major"


def test_predict_response_rejects_invalid_severity():
    with pytest.raises(ValueError):
        PredictResponse(
            drug_a="A", drug_b="B",
            severity="Catastrophic",  # not in Literal
            confidence=0.5,
            probabilities={"Major": 1.0},
            model_used="classical", inference_ms=1.0,
        )