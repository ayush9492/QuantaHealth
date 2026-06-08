"""Unified training entry point for classical and hybrid models.

Usage:
    python -m src.models.train --model classical
    python -m src.models.train --model hybrid

Logs everything (params, metrics, artifacts) to MLflow.
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import mlflow
import mlflow.pytorch
from loguru import logger

from src.utils.config import CONFIG, get_path
from src.models.classical import build_classical
from src.models.hybrid import build_hybrid


def load_dataset():
    path = get_path("data_processed") / "dataset.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Run `python -m src.data.prepare` first. Missing: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_targets.extend(yb.numpy())
    return np.array(all_preds), np.array(all_targets)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
    return total_loss / n


def train(model_kind: str) -> None:
    """Train and log to MLflow."""
    mlflow.set_tracking_uri(CONFIG["paths"]["mlflow_tracking_uri"])
    mlflow.set_experiment("quantahealth")

    data = load_dataset()
    le = data["label_encoder"]
    n_classes = len(le.classes_)

    # Hybrid model needs PCA-8 (matches qubit count); classical can use full fingerprints
    if model_kind == "classical":
        X_train, y_train = data["X_train_full"], data["y_train"]
        X_val,   y_val   = data["X_val_full"],   data["y_val"]
        X_test,  y_test  = data["X_test_full"],  data["y_test"]
    else:
        X_train, y_train = data["X_train_pca"], data["y_train"]
        X_val,   y_val   = data["X_val_pca"],   data["y_val"]
        X_test,  y_test  = data["X_test_pca"],  data["y_test"]


    if model_kind == "classical":
        model = build_classical(n_classes=n_classes)
        cfg = CONFIG["classical_model"]
    elif model_kind == "hybrid":
        model = build_hybrid(n_classes=n_classes)
        cfg = CONFIG["quantum_model"]
    else:
        raise ValueError(f"Unknown model kind: {model_kind}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Quantum circuit lives on CPU regardless — moving the head to GPU adds overhead
    # without speedup since the bottleneck is the simulator. Keep everything on CPU
    # for the hybrid model.
    if model_kind == "hybrid":
        device = torch.device("cpu")
    model.to(device)

    train_loader = make_loader(X_train, y_train, cfg["batch_size"], shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   cfg["batch_size"], shuffle=False)
    test_loader  = make_loader(X_test,  y_test,  cfg["batch_size"], shuffle=False)

    # Class-weighted loss for imbalanced severity classes
    class_counts = np.bincount(y_train, minlength=n_classes)
    class_weights = torch.tensor(
        len(y_train) / (n_classes * class_counts.clip(min=1)),
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    with mlflow.start_run(run_name=f"{model_kind}-baseline"):
        mlflow.log_params({
            "model_kind": model_kind,
            "n_classes": n_classes,
            "train_size": len(y_train),
            "val_size": len(y_val),
            "test_size": len(y_test),
            **{f"hp_{k}": v for k, v in cfg.items()},
        })

        best_val_f1 = -1.0
        best_state = None
        for epoch in range(cfg["epochs"]):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_preds, val_targets = evaluate(model, val_loader, device)
            val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)

            mlflow.log_metrics({"train_loss": train_loss, "val_macro_f1": val_f1}, step=epoch)
            logger.info(f"Epoch {epoch+1}/{cfg['epochs']} — loss={train_loss:.4f} val_macro_f1={val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

        # Restore best weights + test eval
        if best_state is not None:
            model.load_state_dict(best_state)
            model.to(device)

        test_preds, test_targets = evaluate(model, test_loader, device)
        test_f1 = f1_score(test_targets, test_preds, average="macro", zero_division=0)
        mlflow.log_metric("test_macro_f1", test_f1)

        report = classification_report(
            test_targets, test_preds, target_names=list(le.classes_),
            zero_division=0, digits=4,
        )
        cm = confusion_matrix(test_targets, test_preds)
        logger.info(f"\nTest classification report:\n{report}")
        logger.info(f"Confusion matrix:\n{cm}")

        # Persist artifacts
        out_dir = Path("mlruns_artifacts") / model_kind
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "classification_report.txt").write_text(report)
        np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        mlflow.log_artifacts(str(out_dir))

        # Register the model in the MLflow registry
        mlflow.pytorch.log_model(model, artifact_path="model", registered_model_name=f"quantahealth-{model_kind}")
        logger.success(f"Done. Best val macro-F1: {best_val_f1:.4f} | Test macro-F1: {test_f1:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["classical", "hybrid"], required=True)
    args = parser.parse_args()
    train(args.model)


if __name__ == "__main__":
    main()