import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance


def deviance(y_freq, pred_freq, exposure) -> float:
    return float(mean_poisson_deviance(y_freq, np.clip(pred_freq, 1e-9, None), sample_weight=exposure))


def gini(y_freq, pred_freq, exposure) -> float:
    """Normalised Gini from the ordered Lorenz curve: how well the model ranks risk."""
    def g(score):
        o = np.argsort(score)
        e = np.asarray(exposure)[o]
        c = (np.asarray(y_freq) * np.asarray(exposure))[o]
        x = np.concatenate([[0], np.cumsum(e) / e.sum()])
        y = np.concatenate([[0], np.cumsum(c) / c.sum()])
        return 1 - 2 * np.trapezoid(y, x) if hasattr(np, "trapezoid") else 1 - 2 * np.trapz(y, x)
    return float(g(pred_freq) / g(y_freq))


def lift_table(y_freq, pred_freq, exposure, bins=10) -> pd.DataFrame:
    d = pd.DataFrame({"y": y_freq, "p": pred_freq, "w": exposure})
    d["decile"] = pd.qcut(d.p.rank(method="first"), bins, labels=range(1, bins + 1))
    t = d.groupby("decile", observed=True).apply(lambda g: pd.Series({
        "exposure": g.w.sum(), "observed": np.average(g.y, weights=g.w), "predicted": np.average(g.p, weights=g.w)}))
    return t.reset_index()
