"""QuantaHealth FastAPI service.

Endpoints:
    GET  /health           — liveness + model status
    POST /predict          — predict severity for a drug pair
    GET  /                 — redirect to docs

A/B routing:
    Pass `X-Model-Variant: hybrid` to use the quantum model. Defaults to classical.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import RedirectResponse
from loguru import logger

from src.api.schemas import PredictRequest, PredictResponse, HealthResponse
from src.api.service import InferenceService
from src.utils.config import CONFIG


# Module-level service instance (loaded once at startup)
service: InferenceService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    global service
    logger.info("Starting QuantaHealth API...")
    service = InferenceService()
    logger.info("API ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="QuantaHealth API",
    description=(
        "Hybrid quantum-classical drug-drug interaction severity classifier.\n\n"
        "**⚠️ Research prototype — not a medical device. Do not use for clinical decisions.**"
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
async def health():
    if service is None:
        return HealthResponse(status="starting", classical_model_loaded=False, hybrid_model_loaded=False)
    return HealthResponse(
        status="ok",
        classical_model_loaded=service.classical_model is not None,
        hybrid_model_loaded=service.hybrid_model is not None,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    request: PredictRequest,
    x_model_variant: str = Header(default=None, alias="X-Model-Variant"),
):
    if service is None:
        raise HTTPException(status_code=503, detail="Service still warming up")

    variant = (x_model_variant or CONFIG["api"]["default_model"]).lower()
    if variant not in {"classical", "hybrid"}:
        raise HTTPException(status_code=400, detail=f"Invalid X-Model-Variant: {variant}. Use 'classical' or 'hybrid'.")

    try:
        result = service.predict(request.drug_a, request.drug_b, model_kind=variant)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return PredictResponse(**result)