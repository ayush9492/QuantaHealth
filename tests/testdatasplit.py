"""Tests for data preparation, especially the drug-level split invariant."""
import pandas as pd
from src.data.prepare import drug_level_split


def test_drug_level_split_no_leakage():
    """The critical invariant: no drug may appear in more than one split."""
    df = pd.DataFrame({
        "Drug_A": ["A", "A", "B", "C", "D", "E", "F", "G", "H", "I"] * 5,
        "Drug_B": ["B", "C", "D", "E", "F", "G", "H", "I", "J", "K"] * 5,
        "Level":  ["Major"] * 50,
    })
    train, val, test = drug_level_split(df, test_size=0.2, val_size=0.2, seed=42)

    train_drugs = set(train["Drug_A"]).union(set(train["Drug_B"]))
    val_drugs   = set(val["Drug_A"]).union(set(val["Drug_B"]))
    test_drugs  = set(test["Drug_A"]).union(set(test["Drug_B"]))

    # No drug appears in more than one split
    assert train_drugs.isdisjoint(val_drugs), f"Train/val overlap: {train_drugs & val_drugs}"
    assert train_drugs.isdisjoint(test_drugs), f"Train/test overlap: {train_drugs & test_drugs}"
    assert val_drugs.isdisjoint(test_drugs), f"Val/test overlap: {val_drugs & test_drugs}"


def test_drug_level_split_deterministic():
    """Same seed must give same splits."""
    df = pd.DataFrame({
        "Drug_A": ["A", "B", "C", "D", "E"] * 4,
        "Drug_B": ["B", "C", "D", "E", "F"] * 4,
        "Level":  ["Major"] * 20,
    })
    t1, v1, te1 = drug_level_split(df, 0.2, 0.2, seed=42)
    t2, v2, te2 = drug_level_split(df, 0.2, 0.2, seed=42)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(v1, v2)
    pd.testing.assert_frame_equal(te1, te2)