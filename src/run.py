import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import CAT, NUM, load, split
from .metrics import deviance, gini, lift_table
from .models import gbm, gbm_frame, glm
from .readme import put_results

OUT = Path("results")


def main(df=None, write_readme=True):
    OUT.mkdir(exist_ok=True)
    df = load() if df is None else df
    tr, te = split(df)
    g = glm().fit(tr, tr.Freq, poissonregressor__sample_weight=tr.Exposure)
    b = gbm().fit(gbm_frame(tr), tr.Freq, sample_weight=tr.Exposure)
    preds = {"GLM (Poisson)": g.predict(te), "LightGBM (Poisson)": b.predict(gbm_frame(te))}
    mean_rate = (tr.ClaimNb.sum() / tr.Exposure.sum())
    if write_readme:
        demo = Path("app/data")
        demo.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "glm": g, "lightgbm": b, "mean_rate": float(mean_rate),
            "categories": {c: sorted(tr[c].unique().tolist()) for c in CAT},
            "ranges": {c: (float(tr[c].min()), float(tr[c].median()), float(tr[c].max())) for c in NUM},
        }, demo / "models.joblib", compress=3)
    rows = [{"model": "Mean rate only", "deviance": deviance(te.Freq, [mean_rate] * len(te), te.Exposure), "gini": 0.0,
             "pred_claims": mean_rate * te.Exposure.sum()}]
    for n, p in preds.items():
        rows.append({"model": n, "deviance": deviance(te.Freq, p, te.Exposure), "gini": gini(te.Freq, p, te.Exposure),
                     "pred_claims": float((p * te.Exposure).sum())})
    res = pd.DataFrame(rows)
    res["actual_claims"] = int(te.ClaimNb.sum())
    res.to_csv(OUT / "scores.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, (n, p) in zip(ax, preds.items()):
        lt = lift_table(te.Freq, p, te.Exposure)
        a.plot(lt.decile.astype(int), lt.observed, "o-", label="Observed")
        a.plot(lt.decile.astype(int), lt.predicted, "s--", label="Predicted")
        a.set(title=n, xlabel="Predicted risk decile", ylabel="Claim frequency")
        a.legend()
        lt.to_csv(OUT / f"lift_{n.split()[0].lower()}.csv", index=False)
    fig.tight_layout()
    fig.savefig(OUT / "lift.png", dpi=150)
    (OUT / "metrics.json").write_text(json.dumps({"test_policies": len(te), "scores": rows}, indent=2))
    rep = f"""### Results

Test set: {len(te):,} policies, {int(te.Exposure.sum()):,} exposure-years, {int(te.ClaimNb.sum()):,} claims.

{res.to_markdown(index=False, floatfmt='.4f')}

Lower Poisson deviance is better; a higher Gini means the model separates low- and high-risk drivers better. Predicted claims close to actual claims means the model is balanced overall.

![lift](results/lift.png)
"""
    (OUT / "REPORT.md").write_text(rep)
    if write_readme:
        put_results(rep)
    return res


if __name__ == "__main__":
    print(main())
