# Motor Claims Frequency: GLM vs LightGBM

A held-out comparison of a Poisson GLM and boosted trees for motor claims frequency.

## Key results

<!-- KEY:START -->
| Metric | Value |
|---|---:|
| Held-out policies | 135,633 |
| Poisson GLM deviance | 0.593 |
| LightGBM deviance | 0.572 |
| LightGBM Gini | 0.361 |
<!-- KEY:END -->

![Motor claims model lift and calibration plots](results/lift.png)

[![GitHub Actions](https://github.com/cyril-doss14/motor-claims-glm-vs-gbm/actions/workflows/ci.yml/badge.svg)](https://github.com/cyril-doss14/motor-claims-glm-vs-gbm/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) [![MIT licence](https://img.shields.io/badge/Licence-MIT-28704A)](LICENSE)

### Demo preview

![Streamlit demo comparing two annual claim-frequency predictions](docs/demo.png)

Install with `python -m pip install -r app/requirements.txt` and run `streamlit run app/streamlit_app.py`. The app loads the committed offline model bundle. `make run` regenerates it.

## Problem

Compare a transparent actuarial baseline with a more flexible predictive model.

## Data

[freMTPL2 frequency data](https://www.openml.org/d/41214) contains motor policy exposures and claim counts.

## Approach

Fit a mean-rate baseline, Poisson GLM and Poisson LightGBM model with exposure weights. Compare deviance, ranking and predicted-to-observed claim totals.

## Results

<!-- RESULTS:START -->
Test set: 135,633 policies, 71,600 exposure-years, 7,224 claims.

| model              |   deviance |   gini |   pred_claims |   actual_claims |
|:-------------------|-----------:|-------:|--------------:|----------------:|
| Mean rate only     |     0.6269 | 0.0000 |     7199.0260 |            7224 |
| GLM (Poisson)      |     0.5931 | 0.3065 |     7186.9771 |            7224 |
| LightGBM (Poisson) |     0.5718 | 0.3605 |     7208.8967 |            7224 |

Lower Poisson deviance is better; a higher Gini means the model separates low- and high-risk drivers better. Predicted claims close to actual claims means the model is balanced overall.
<!-- RESULTS:END -->

## What I'd do next

Test ranking and calibration on a separate portfolio and inspect stability across risk segments.

## How to run

The run fetches freMTPL2 on first use.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make setup
make run
make test
```

Metrics and charts go to `results/`. Runs update the results in this README.

## What I learned

- I account for policy exposure when comparing claim frequency.
- I check totals as well as ranking metrics.
- I keep the GLM baseline so the value of added complexity is visible.
