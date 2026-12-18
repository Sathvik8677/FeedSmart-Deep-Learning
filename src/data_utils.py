import pandas as pd
import numpy as np
from pathlib import Path

REQUIRED = ["date", "food_item", "customers", "prepared_qty", "sold_qty", "leftover_qty"]


def load_operations(path):
    """Load and validate operational CSV data."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to read CSV: {e}")
    
    if df.empty:
        raise ValueError("CSV file is empty.")
    
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    
    df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Invalid date values found in CSV.")
    
    for c in ["customers", "prepared_qty", "sold_qty", "leftover_qty"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().any():
            raise ValueError(f"Column '{c}' contains non-numeric values.")
        if (df[c] < 0).any():
            raise ValueError(f"Column '{c}' contains negative values.")
    
    if (df["sold_qty"] > df["prepared_qty"]).any():
        raise ValueError("Sold quantity cannot exceed prepared quantity.")
    if (df["leftover_qty"] > df["prepared_qty"]).any():
        raise ValueError("Leftover quantity cannot exceed prepared quantity.")
    
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 4).astype(int)
    df["waste_pct"] = np.where(df.prepared_qty > 0, 100 * df.leftover_qty / df.prepared_qty, 0)
    return df
