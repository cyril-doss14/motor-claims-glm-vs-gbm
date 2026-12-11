import numpy as np
import pandas as pd

from src.data import clean
from src.metrics import gini, lift_table


def synth(n=6000, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"IDpol": range(n), "Exposure": r.uniform(0.1, 1.2, n), "Area": r.choice(list("ABCDEF"), n),
                       "VehPower": r.integers(4, 15, n), "VehAge": r.integers(0, 20, n), "DrivAge": r.integers(18, 85, n),
                       "BonusMalus": r.integers(50, 150, n), "VehBrand": r.choice(["B1", "B2", "B12"], n),
                       "VehGas": r.choice(["Diesel", "Regular"], n), "Density": r.integers(10, 20000, n), "Region": r.choice(["R11", "R24"], n)})
    lam = 0.05 * np.exp(0.01 * (df.BonusMalus - 50) - 0.01 * (df.DrivAge - 18) * (df.DrivAge > 30))
    df["ClaimNb"] = r.poisson(lam * df.Exposure.clip(upper=1))
    return clean(df)


def test_clean_caps():
    d = synth()
    assert d.Exposure.max() <= 1 and d.ClaimNb.max() <= 4


def test_gini_perfect_vs_random():
    r = np.random.default_rng(1)
    y = r.poisson(0.1, 5000).astype(float)
    w = np.ones(5000)
    assert abs(gini(y, y, w) - 1) < 1e-9
    assert abs(gini(y, r.random(5000), w)) < 0.1


def test_lift_has_deciles():
    r = np.random.default_rng(2)
    t = lift_table(r.poisson(0.1, 1000), r.random(1000), np.ones(1000))
    assert len(t) == 10


def test_run_end_to_end(tmp_path, monkeypatch):
    from src import run

    monkeypatch.chdir(tmp_path)
    res = run.main(synth(), write_readme=False)
    assert res.set_index("model").loc["GLM (Poisson)", "gini"] > 0.05
