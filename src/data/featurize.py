"""Convert SMILES strings to Morgan (ECFP) molecular fingerprints using RDKit."""
from typing import Optional
import numpy as np
from loguru import logger

from src.utils.config import CONFIG

# Import RDKit lazily so the rest of the codebase can be imported even if RDKit
# isn't installed yet (e.g. during initial setup on a fresh Windows machine).
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")  # suppress noisy RDKit warnings
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logger.warning("RDKit not installed. Featurization will fail until you install it.")


def smiles_to_fingerprint(smiles: str, radius: Optional[int] = None, n_bits: Optional[int] = None) -> Optional[np.ndarray]:
    """Convert a SMILES string to a Morgan fingerprint (ECFP).

    Args:
        smiles: SMILES string.
        radius: Morgan radius (default from config; 2 = ECFP4).
        n_bits: Fingerprint bit-vector length (default from config).

    Returns:
        Numpy array of shape (n_bits,) with 0/1 entries, or None if SMILES is invalid.
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit required. Install via: mamba install -c conda-forge rdkit")

    radius = radius or CONFIG["featurization"]["fingerprint_radius"]
    n_bits = n_bits or CONFIG["featurization"]["fingerprint_bits"]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(fp, arr)
    return arr


def pair_features(smiles_a: str, smiles_b: str) -> Optional[np.ndarray]:
    """Build a feature vector for a drug pair.

    Concatenation is a defensible baseline. More sophisticated options:
    elementwise OR (set union), elementwise AND (shared substructures),
    or pair-symmetric representations. We use sum (symmetric, order-invariant)
    to avoid encoding A,B vs B,A as different inputs.
    """
    fp_a = smiles_to_fingerprint(smiles_a)
    fp_b = smiles_to_fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return None
    # Symmetric combination: sum (clipped) so f(A,B) == f(B,A)
    return np.clip(fp_a.astype(np.int16) + fp_b.astype(np.int16), 0, 2).astype(np.int8)


if __name__ == "__main__":
    aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
    ibuprofen = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
    fp = pair_features(aspirin, ibuprofen)
    logger.info(f"Pair fingerprint shape: {fp.shape}, sum: {fp.sum()}")