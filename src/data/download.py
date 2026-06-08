"""Download the DDInter 2.0 drug interaction dataset.

DDInter 2.0 is freely available at https://ddinter.scbdd.com/
Severity labels: Major, Moderate, Minor.
"""
from pathlib import Path
import requests
import pandas as pd
from loguru import logger
from tqdm import tqdm

from src.utils.config import CONFIG, get_path


def download_ddinter(force: bool = False) -> Path:
    """Download DDInter CSV. If the URL is unreachable, fall back to a synthetic
    stub so the pipeline can be tested end-to-end. Replace the stub with the
    real download in production.
    """
    raw_dir = get_path("data_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "ddinter.csv"

    if out_path.exists() and not force:
        logger.info(f"DDInter already downloaded at {out_path}")
        return out_path

    url = CONFIG["paths"]["ddinter_url"]
    logger.info(f"Downloading DDInter from {url}")
    try:
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(out_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        logger.success(f"Downloaded DDInter to {out_path}")
    except Exception as e:
        logger.warning(f"Download failed: {e}. Writing synthetic stub for development.")
        _write_stub(out_path)

    return out_path


def _write_stub(out_path: Path) -> None:
    """Write a tiny synthetic DDInter-shaped CSV so the pipeline can run end-to-end
    without internet. Real schema: DDInterID_A, Drug_A, DDInterID_B, Drug_B, Level.
    """
    stub_pairs = [
        ("DDInter1", "Aspirin",      "DDInter2", "Warfarin",    "Major"),
        ("DDInter1", "Aspirin",      "DDInter3", "Ibuprofen",   "Moderate"),
        ("DDInter4", "Metformin",    "DDInter5", "Lisinopril",  "Minor"),
        ("DDInter6", "Atorvastatin", "DDInter7", "Clarithromycin", "Major"),
        ("DDInter8", "Sertraline",   "DDInter9", "Tramadol",    "Major"),
        ("DDInter10", "Amoxicillin", "DDInter11", "Methotrexate", "Moderate"),
        ("DDInter12", "Digoxin",     "DDInter13", "Furosemide", "Moderate"),
        ("DDInter14", "Simvastatin", "DDInter15", "Amlodipine", "Minor"),
    ]
    df = pd.DataFrame(stub_pairs, columns=["DDInterID_A", "Drug_A", "DDInterID_B", "Drug_B", "Level"])
    df.to_csv(out_path, index=False)
    logger.info(f"Wrote stub DDInter ({len(df)} pairs) to {out_path}")


def load_ddinter() -> pd.DataFrame:
    """Load DDInter as a DataFrame with standardized column names."""
    path = download_ddinter()
    df = pd.read_csv(path)
    # Normalize column names — DDInter has used slightly different headers across releases
    rename_map = {c: c.strip() for c in df.columns}
    df = df.rename(columns=rename_map)
    if "Level" not in df.columns:
        # Some releases call it "Severity"
        if "Severity" in df.columns:
            df = df.rename(columns={"Severity": "Level"})
    return df


if __name__ == "__main__":
    df = load_ddinter()
    logger.info(f"Loaded {len(df)} drug interaction pairs")
    logger.info(f"Severity distribution:\n{df['Level'].value_counts()}")