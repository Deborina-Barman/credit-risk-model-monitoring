"""Leakage-critical partitioning: development (A) / reference (B) / monitoring (C)."""
import pandas as pd
from sklearn.model_selection import train_test_split


def assign_partitions(df, id_col, target_col, fractions, seed) -> pd.DataFrame:
    """Stratified random split on the target. Returns DataFrame[id_col, partition]."""
    dev, ref, mon = fractions["development"], fractions["reference"], fractions["monitoring"]
    if abs(dev + ref + mon - 1) > 1e-9:
        raise ValueError("Split fractions must sum to 1.")
    y = df[target_col]
    idx_dev, idx_rest = train_test_split(df.index, test_size=1 - dev, stratify=y, random_state=seed)
    idx_ref, idx_mon = train_test_split(
        idx_rest, test_size=mon / (ref + mon), stratify=y.loc[idx_rest], random_state=seed)
    part = pd.Series(index=df.index, dtype="object")
    part.loc[idx_dev], part.loc[idx_ref], part.loc[idx_mon] = "development", "reference", "monitoring"
    return pd.DataFrame({id_col: df[id_col], "partition": part})


def load_partition(cfg, partition: str):
    """Return the cleaned rows belonging to ONE named partition (development / reference / monitoring)."""
    from src.config import resolve_path
    proc = resolve_path(cfg, cfg["paths"]["processed_dir"])
    clean = pd.read_csv(proc / "clean_dataset.csv")
    parts = pd.read_csv(proc / "split_assignments.csv")
    ids = parts.loc[parts["partition"] == partition, cfg["columns"]["id"]]
    return clean[clean[cfg["columns"]["id"]].isin(ids)].reset_index(drop=True)
