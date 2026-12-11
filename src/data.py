"""French motor third-party liability claims (freMTPL2freq, OpenML 41214):
678,013 policies with exposure in years and the number of claims."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/freMTPL2freq.csv")
CAT = ["Area", "VehBrand", "VehGas", "Region"]
NUM = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]


def load(path: Path = RAW) -> pd.DataFrame:
    if not path.exists():
        from sklearn.datasets import fetch_openml

        path.parent.mkdir(parents=True, exist_ok=True)
        fetch_openml(data_id=41214, as_frame=True, parser="auto").frame.to_csv(path, index=False)
    df = pd.read_csv(path)
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Standard caps used in the actuarial literature on this dataset."""
    df = df.copy()
    for c in CAT:
        df[c] = df[c].astype(str).str.strip("'")
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1.0)
    df["Freq"] = df["ClaimNb"] / df["Exposure"]
    return df


def split(df, test=0.2, seed=42):
    r = np.random.default_rng(seed)
    m = r.random(len(df)) < test
    return df[~m].reset_index(drop=True), df[m].reset_index(drop=True)
