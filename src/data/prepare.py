"""End-to-end data preparation: DDInter → SMILES → fingerprints → drug-level split.

CRITICAL: We split by DRUG, not by PAIR. If Aspirin appears in train (paired with X)
and also in test (paired with Y), the model memorizes Aspirin's fingerprint and you
get fake-good test results. Drug-level splits give honest generalization scores.
"""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from loguru import logger
from tqdm import tqdm

from src.utils.config import CONFIG, get_path
from src.data.download import load_ddinter
from src.data.pubchem import PubChemClient
from src.data.featurize import pair_features


def drug_level_split(df: pd.DataFrame, test_size: float, val_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split so that every drug appears in at most one split.

    Approach: collect all unique drugs, partition them into train/val/test sets,
    then assign each pair to the split where BOTH drugs live (drop pairs that
    straddle splits).
    """
    rng = np.random.RandomState(seed)
    drugs = pd.unique(df[["Drug_A", "Drug_B"]].values.ravel())
    rng.shuffle(drugs)

    n = len(drugs)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    test_drugs = set(drugs[:n_test])
    val_drugs = set(drugs[n_test:n_test + n_val])
    train_drugs = set(drugs[n_test + n_val:])

    def assign(row):
        a, b = row["Drug_A"], row["Drug_B"]
        if a in train_drugs and b in train_drugs:
            return "train"
        if a in val_drugs and b in val_drugs:
            return "val"
        if a in test_drugs and b in test_drugs:
            return "test"
        return "drop"  # cross-split pairs are dropped to keep splits clean

    df = df.copy()
    df["split"] = df.apply(assign, axis=1)
    dropped = (df["split"] == "drop").sum()
    logger.info(f"Drug-level split: {dropped} pairs dropped (cross-split drugs)")

    return (
        df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True),
        df[df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True),
        df[df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True),
    )


def prepare() -> None:
    """Run the full data prep pipeline and save artifacts to data/processed/."""
    out_dir = get_path("data_processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load DDInter
    df = load_ddinter()
    logger.info(f"Loaded {len(df)} pairs from DDInter")

    # 2. Fetch SMILES for every unique drug
    unique_drugs = pd.unique(df[["Drug_A", "Drug_B"]].values.ravel()).tolist()
    logger.info(f"Fetching SMILES for {len(unique_drugs)} unique drugs")
    client = PubChemClient()
    smiles_map = client.fetch_many(unique_drugs)

    # 3. Filter out pairs with missing SMILES
    df["SMILES_A"] = df["Drug_A"].map(smiles_map)
    df["SMILES_B"] = df["Drug_B"].map(smiles_map)
    before = len(df)
    df = df.dropna(subset=["SMILES_A", "SMILES_B"]).reset_index(drop=True)
    logger.info(f"Dropped {before - len(df)} pairs with missing SMILES; {len(df)} remain")
    
    # Drop "Unknown" severity — it's missing labels, not a real class
    before = len(df)
    df = df[df["Level"].isin(["Major", "Moderate", "Minor"])].reset_index(drop=True)
    logger.info(f"Dropped {before - len(df)} pairs with 'Unknown' severity; {len(df)} remain")
    
    # 4. Featurize
    logger.info("Computing pair fingerprints (this is the slow part)")
    features = []
    valid_idx = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Featurizing"):
        fp = pair_features(row["SMILES_A"], row["SMILES_B"])
        if fp is not None:
            features.append(fp)
            valid_idx.append(i)
    df = df.loc[valid_idx].reset_index(drop=True)
    X = np.array(features, dtype=np.float32)
    logger.info(f"Feature matrix: {X.shape}")

    # 5. Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df["Level"].values)
    logger.info(f"Label classes: {list(le.classes_)}")
    logger.info(f"Class distribution: {dict(zip(le.classes_, np.bincount(y)))}")

    # 6. Drug-level split
    split_cfg = CONFIG["split"]
    df_train, df_val, df_test = drug_level_split(
        df, test_size=split_cfg["test_size"], val_size=split_cfg["val_size"],
        seed=CONFIG["featurization"]["random_state"],
    )

    def slice_xy(d):
        idx = d.index
        return X[idx], y[idx]

    # We need to re-align indices — easier to map by row identity
    df_idx = df.reset_index().rename(columns={"index": "orig_idx"})
    df_train_idx = df_idx.merge(df_train[["Drug_A", "Drug_B"]], on=["Drug_A", "Drug_B"])["orig_idx"].values
    df_val_idx = df_idx.merge(df_val[["Drug_A", "Drug_B"]], on=["Drug_A", "Drug_B"])["orig_idx"].values
    df_test_idx = df_idx.merge(df_test[["Drug_A", "Drug_B"]], on=["Drug_A", "Drug_B"])["orig_idx"].values

    X_train, y_train = X[df_train_idx], y[df_train_idx]
    X_val, y_val = X[df_val_idx], y[df_val_idx]
    X_test, y_test = X[df_test_idx], y[df_test_idx]

    logger.info(f"Splits — train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    # 7. Standardize + PCA (fit on train only, transform all)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    n_components = CONFIG["featurization"]["pca_components"]
    pca = PCA(n_components=n_components, random_state=CONFIG["featurization"]["random_state"])
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p = pca.transform(X_val_s)
    X_test_p = pca.transform(X_test_s)
    logger.info(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    # 8. Save everything
    artifacts = {
        "X_train_full": X_train, "X_val_full": X_val, "X_test_full": X_test,
        "X_train_pca": X_train_p, "X_val_pca": X_val_p, "X_test_pca": X_test_p,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "label_encoder": le, "scaler": scaler, "pca": pca,
    }
    out_path = out_dir / "dataset.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(artifacts, f)
    logger.success(f"Saved processed dataset to {out_path}")


if __name__ == "__main__":
    prepare()