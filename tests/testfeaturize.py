"""Tests for fingerprint featurization."""
import pytest
import numpy as np

rdkit = pytest.importorskip("rdkit")
from src.data.featurize import smiles_to_fingerprint, pair_features


def test_fingerprint_shape():
    aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
    fp = smiles_to_fingerprint(aspirin)
    assert fp.shape == (1024,)
    assert fp.dtype == np.int8
    assert set(np.unique(fp)).issubset({0, 1})


def test_pair_features_symmetric():
    """f(A, B) must equal f(B, A) — order independence is a correctness requirement."""
    aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
    ibuprofen = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
    fp_ab = pair_features(aspirin, ibuprofen)
    fp_ba = pair_features(ibuprofen, aspirin)
    np.testing.assert_array_equal(fp_ab, fp_ba)


def test_invalid_smiles_returns_none():
    assert smiles_to_fingerprint("not_a_real_smiles_string_!!!") is None
    assert pair_features("CC", "garbage_xyz") is None