"""Pydantic request/response schemas."""
from pydantic import BaseModel, Field
from typing import Literal


class PredictRequest(BaseModel):
    drug_a: str = Field(..., description="First drug name (e.g. 'Aspirin')", min_length=1)
    drug_b: str = Field(..., description="Second drug name (e.g. 'Warfarin')", min_length=1)


class PredictResponse(BaseModel):
    drug_a: str
    drug_b: str
    severity: Literal["Major", "Moderate", "Minor"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_used: Literal["classical", "hybrid"]
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    classical_model_loaded: bool
    hybrid_model_loaded: bool