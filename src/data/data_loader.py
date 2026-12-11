"""Raw data loading. The raw file is read-only: it is never modified or overwritten."""
import hashlib
from pathlib import Path
import pandas as pd
from src.logging_utils import get_logger

log = get_logger(__name__)


def sha256_file(path) -> str:
    """SHA-256 of a file (used to prove the raw data is unchanged)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_data(path, header_row: int = 1, expected_sha256: str | None = None) -> pd.DataFrame:
    """Load the raw .xls/.xlsx/.csv file. Raises on a missing file or checksum mismatch."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError("Raw file checksum does not match the expected SHA-256.")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, header=header_row)
    else:
        df = pd.read_excel(path, header=header_row)
    log.info("Loaded %s rows x %s columns from %s", *df.shape, path.name)
    return df


def save_processed(df: pd.DataFrame, path) -> None:
    """Write a processed file. Refuses to write inside a 'raw' directory."""
    path = Path(path)
    if "raw" in path.parts:
        raise ValueError("Refusing to write into a raw data directory.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
