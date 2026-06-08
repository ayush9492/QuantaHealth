"""Inference service: drug names → severity prediction.

Loads trained model + preprocessing artifacts on startup. Handles the full
inference path: PubChem lookup → fingerprint → PCA → model → softmax → severity.
"""
import pickle
import time
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from src.utils.config import CONFIG, get_path
from src.data.pubchem import PubChemClient
from src.data.featurize import pair_features
from src.models.classical import build_classical
from src.models.hybrid import build_hybrid


class InferenceService:
    """Holds preprocessing artifacts + both model variants for A/B routing."""

    def __init__(self):
        self.scaler = None
        self.pca = None
        self.label_encoder = None
        self.classical_model: Optional[torch.nn.Module] = None
        self.hybrid_model: Optional[torch.nn.Module] = None
        self.pubchem = PubChemClient()
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load preprocessing artifacts and any trained model checkpoints available."""
        dataset_path = get_path("data_processed") / "dataset.pkl"
        if not dataset_path.exists():
            logger.warning(f"No processed dataset at {dataset_path}. Run `python -m src.data.prepare` first.")
            return

        with open(dataset_path, "rb") as f:
            artifacts = pickle.load(f)
        self.scaler = artifacts["scaler"]
        self.pca = artifacts["pca"]
        self.label_encoder = artifacts["label_encoder"]
        n_classes = len(self.label_encoder.classes_)
        logger.info(f"Loaded preprocessing artifacts. Classes: {list(self.label_encoder.classes_)}")

        # Try to load model checkpoints. In production these come from the MLflow
        # registry; for local dev we fall back to fresh-initialized models so the
        # API at least responds (with garbage predictions — clearly flagged).
        try:
            import mlflow
            mlflow.set_tracking_uri(CONFIG["paths"]["mlflow_tracking_uri"])
            self.classical_model = mlflow.pytorch.load_model("models:/quantahealth-classical/latest")
            logger.success("Loaded classical model from MLflow registry")
        except Exception as e:
            logger.warning(f"Could not load classical from MLflow ({e}); using untrained model")
            self.classical_model = build_classical(n_classes=n_classes)

        try:
            import mlflow
            self.hybrid_model = mlflow.pytorch.load_model("models:/quantahealth-hybrid/latest")
            logger.success("Loaded hybrid model from MLflow registry")
        except Exception as e:
            logger.warning(f"Could not load hybrid from MLflow ({e}); using untrained model")
            try:
                self.hybrid_model = build_hybrid(n_classes=n_classes)
            except ImportError:
                logger.warning("PennyLane not installed; hybrid model unavailable")
                self.hybrid_model = None

        if self.classical_model is not None:
            self.classical_model.eval()
        if self.hybrid_model is not None:
            self.hybrid_model.eval()

    def predict(self, drug_a: str, drug_b: str, model_kind: str = "classical") -> dict:
        """Predict interaction severity for a drug pair."""
        if self.scaler is None:
            raise RuntimeError("Preprocessing artifacts not loaded. Run data prep first.")

        t0 = time.perf_counter()

        smiles_a = self.pubchem.get_smiles(drug_a)
        smiles_b = self.pubchem.get_smiles(drug_b)
        if smiles_a is None:
            raise ValueError(f"Could not find SMILES for drug: {drug_a}")
        if smiles_b is None:
            raise ValueError(f"Could not find SMILES for drug: {drug_b}")

        fp = pair_features(smiles_a, smiles_b)
        if fp is None:
            raise ValueError("Could not generate fingerprint (invalid SMILES?)")

        X = fp.astype(np.float32).reshape(1, -1)

        # Classical model trained on UNSCALED 1024-dim fingerprints (matches X_train_full)
        # Hybrid trained on SCALED + PCA-8 features (matches X_train_pca)
        if model_kind == "classical":
            X_model = X  # raw unscaled fingerprint, matches training
        else:  # hybrid
            X_s = self.scaler.transform(X).astype(np.float32)
            X_model = self.pca.transform(X_s).astype(np.float32)

        model = self._select_model(model_kind)
        with torch.no_grad():
            logits = model(torch.tensor(X_model))
            probs = F.softmax(logits, dim=1).squeeze(0).numpy()

        pred_idx = int(probs.argmax())
        severity = self.label_encoder.classes_[pred_idx]
        confidence = float(probs[pred_idx])
        prob_dict = {cls: float(p) for cls, p in zip(self.label_encoder.classes_, probs)}

        return {
            "drug_a": drug_a,
            "drug_b": drug_b,
            "severity": severity,
            "confidence": confidence,
            "probabilities": prob_dict,
            "model_used": model_kind,
            "inference_ms": (time.perf_counter() - t0) * 1000,
        }

    def _select_model(self, kind: str) -> torch.nn.Module:
        if kind == "classical":
            if self.classical_model is None:
                raise RuntimeError("Classical model not loaded")
            return self.classical_model
        if kind == "hybrid":
            if self.hybrid_model is None:
                raise RuntimeError("Hybrid model not loaded (PennyLane installed?)")
            return self.hybrid_model
        raise ValueError(f"Unknown model kind: {kind}")