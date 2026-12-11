# Claims pricing: Poisson GLM against gradient boosting

Motor insurers price risk by modelling **claim frequency**. The industry standard is a Poisson GLM; gradient boosting often ranks risk better but is harder to explain and file. This project fits both on 678,013 real French motor policies and compares them the way a pricing team would.

## Data

`freMTPL2freq` from the R package *CASdatasets*, on OpenML (id 41214), downloaded automatically. One row per policy: exposure (years insured), number of claims, driver age, vehicle age, power, brand and fuel, bonus-malus, area, region and population density. As is standard for this dataset, exposure is capped at 1 year and claims at 4.

## Models

- **Poisson GLM** with frequency = claims / exposure, weighted by exposure. Ages and power are binned into deciles, density and bonus-malus are logged, and categoricals are one-hot encoded.
- **LightGBM** with a Poisson objective, the same target and weights, and native categoricals.
- **Mean rate**: a no-model baseline.

## How they're compared

- **Mean Poisson deviance** (exposure-weighted) on a 20% hold-out: overall fit.
- **Gini** from the ordered Lorenz curve: how well each model ranks good and bad risks.
- **Balance**: total predicted claims against actual claims.
- **Lift charts**: observed against predicted frequency by predicted-risk decile.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make setup
make run    # downloads the data, fits both models, writes results/ and updates this README
make test
```

## Results

<!-- RESULTS:START -->
### Results

Test set: 135,633 policies, 71,600 exposure-years, 7,224 claims.

| model              |   deviance |   gini |   pred_claims |   actual_claims |
|:-------------------|-----------:|-------:|--------------:|----------------:|
| Mean rate only     |     0.6269 | 0.0000 |     7199.0260 |            7224 |
| GLM (Poisson)      |     0.5931 | 0.3065 |     7186.9771 |            7224 |
| LightGBM (Poisson) |     0.5718 | 0.3605 |     7208.8967 |            7224 |

Lower Poisson deviance is better; a higher Gini means the model separates low- and high-risk drivers better. Predicted claims close to actual claims means the model is balanced overall.

![lift](results/lift.png)
<!-- RESULTS:END -->

## The trade-off

If boosting wins on Gini but the GLM is close on deviance, a common path is to keep the GLM as the filed tariff and use the GBM to find interactions worth adding to it, for example driver age × vehicle power.
