"""Poisson GLM (the actuarial standard) and a Poisson gradient-boosted model."""
import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder

from .data import CAT, NUM


def glm():
    """GLM with the usual feature engineering: binned ages and power, log density."""
    pre = ColumnTransformer([
        ("bins", KBinsDiscretizer(n_bins=10, encode="onehot", strategy="quantile", subsample=None), ["VehAge", "DrivAge", "VehPower"]),
        ("logdens", FunctionTransformer(np.log), ["Density"]),
        ("bm", FunctionTransformer(lambda x: np.log(x)), ["BonusMalus"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return make_pipeline(pre, PoissonRegressor(alpha=1e-4, max_iter=1000))


def gbm():
    return lgb.LGBMRegressor(objective="poisson", n_estimators=600, learning_rate=0.03, num_leaves=31,
                             min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             reg_lambda=1.0, random_state=42, verbose=-1)


def gbm_frame(df):
    X = df[NUM + CAT].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    return X
