"""Fetch SMILES strings from PubChem with on-disk caching.

PubChem PUG REST docs: https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest
Rate limit: 5 requests/second, 400 requests/minute. We sleep accordingly.
"""
import json
import time
from pathlib import Path
from typing import Optional
import requests
from loguru import logger
from tqdm import tqdm

from src.utils.config import CONFIG

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
RATE_LIMIT_DELAY = 0.25  # seconds between requests (~4 req/s, under the 5/s limit)


class PubChemClient:
    """Fetches canonical SMILES strings for drug names, with persistent caching."""

    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = Path(cache_path or CONFIG["paths"]["pubchem_cache"])
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = self._load_cache()

    def _load_cache(self) -> dict:
        if self.cache_path.exists():
            with open(self.cache_path, "r") as f:
                return json.load(f)
        return {}

    def _save_cache(self) -> None:
        with open(self.cache_path, "w") as f:
            json.dump(self.cache, f, indent=2)

    def get_smiles(self, drug_name: str) -> Optional[str]:
        """Look up canonical SMILES for a drug. Returns None if not found."""
        key = drug_name.strip().lower()
        if key in self.cache:
            return self.cache[key]

        url = f"{PUBCHEM_BASE}/compound/name/{drug_name}/property/SMILES/JSON"
        try:
            resp = requests.get(url, timeout=10)
            time.sleep(RATE_LIMIT_DELAY)
            if resp.status_code == 404:
                self.cache[key] = None
                return None
            resp.raise_for_status()
            data = resp.json()
            smiles = data["PropertyTable"]["Properties"][0]["SMILES"]
            self.cache[key] = smiles
            return smiles
        except (requests.RequestException, KeyError, IndexError) as e:
            logger.warning(f"Failed to fetch SMILES for {drug_name}: {e}")
            self.cache[key] = None
            return None

    def fetch_many(self, drug_names: list[str], save_every: int = 50) -> dict[str, Optional[str]]:
        """Fetch SMILES for many drugs, saving cache periodically."""
        results = {}
        for i, name in enumerate(tqdm(drug_names, desc="Fetching SMILES")):
            results[name] = self.get_smiles(name)
            if (i + 1) % save_every == 0:
                self._save_cache()
        self._save_cache()
        return results


if __name__ == "__main__":
    client = PubChemClient()
    test_drugs = ["Aspirin", "Ibuprofen", "Metformin", "NotARealDrug123"]
    for drug in test_drugs:
        smiles = client.get_smiles(drug)
        logger.info(f"{drug}: {smiles}")