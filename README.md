# Machine Learning (Deep) Application to Portfolio Allocation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abrar2030/WQU-Capstone-Project/blob/main/Capstone_Project.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Notebook](https://img.shields.io/badge/format-Jupyter%20notebook-F37626)
![License](https://img.shields.io/badge/license-see%20LICENSE-lightgrey)
[![Report](https://img.shields.io/badge/report-PDF-B31B1B)](Capstone_Report.pdf)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-publication-00CCBB?logo=researchgate&logoColor=white)](https://www.researchgate.net/publication/419098138_Machine_Learning_Deep_Application_to_Portfolio_Allocation_Do_One-Day-Ahead_Forecasts_Survive_Transaction_Costs_in_a_Multi-Asset_Portfolio)
[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.18044.58240-blue)](https://doi.org/10.13140/RG.2.2.18044.58240)

### Do one-day-ahead forecasts survive transaction costs in a multi-asset portfolio?

MScFE 690 Capstone Project, WorldQuant University | Group 17852 | November 2026

---

## Contents

- [At a glance](#at-a-glance)
- [Key results](#key-results)
- [Report](#report)
- [Repository contents](#repository-contents)
- [Notebook structure](#notebook-structure)
- [Method in brief](#method-in-brief)
- [Getting started](#getting-started)
- [Outputs and runtime](#outputs-and-runtime)
- [Configuration](#configuration)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [Authors, license and disclaimer](#authors-license-and-disclaimer)

---

## At a glance

This project tests whether a one-day-ahead machine learning forecast can improve a long-only, weekly rebalanced, multi-asset portfolio once the portfolio has to pay for its own trades.

| Item                     | Detail                                                                                                                  |
| :----------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| **Universe**             | SPY, QQQ (equities), TLT (long bonds), GLD (gold), DBC (commodities), BTC-USD, ETH-USD (crypto)                         |
| **Data**                 | Free daily OHLCV from Yahoo Finance, 3 January 2007 to 23 September 2026 (4,962 NYSE trading days)                      |
| **Forecasting models**   | XGBoost, Random Forest, two-layer LSTM (64 units, 60-day sequences)                                                     |
| **Features**             | 20 causal features: returns, momentum, volatility, moving-average ratios, RSI, volume z-score and cross-sectional ranks |
| **Classical benchmarks** | Equal weight, inverse volatility, Ledoit-Wolf maximum-Sharpe mean-variance                                              |
| **Common rules**         | Long-only, 40% position cap, same calendar and cash accounting for every strategy                                       |
| **Trading costs**        | 10 bps per unit traded for ETFs, 25 bps for crypto                                                                      |
| **Evaluation**           | Walk-forward, quarterly refits on an expanding window, 942 weekly rebalances (2008 to 2026)                             |
| **Inference**            | Null-centred circular block bootstrap on Sharpe differences, stationary bootstrap as a check                            |
| **Robustness**           | Cost levels, monthly rebalancing, rank-only weights, cash-aware overlay, risk-free rate, three stress regimes           |

---

## Key results

All figures are net of transaction costs, weekly rebalancing, risk-free rate 0%, from 3 January 2008 to 17 September 2026. Table numbers refer to the report.

### Performance (Table 5)

| Strategy                                | Net Sharpe | Net Sortino | Annual return | Annual volatility | Max drawdown | Turnover (per year) |
| :-------------------------------------- | ---------: | ----------: | ------------: | ----------------: | -----------: | ------------------: |
| **Mean-variance (Ledoit-Wolf, capped)** |  **1.234** |   **1.789** |        17.58% |            13.91% |      -26.70% |                5.87 |
| Inverse volatility                      |      0.977 |       1.384 |        10.98% |            11.32% |      -25.70% |                4.64 |
| Equal weight                            |      0.948 |       1.365 |        17.42% |            18.81% |      -41.22% |                1.41 |
| Random Forest                           |      0.660 |       0.934 |         9.23% |            15.11% |      -33.14% |               26.02 |
| XGBoost                                 |      0.504 |       0.706 |         7.21% |            16.53% |      -39.13% |               36.89 |
| LSTM                                    |      0.414 |       0.557 |         5.93% |            17.98% |      -43.00% |               31.70 |

### Where the shortfall comes from (Table 7)

| Strategy           | Gross Sharpe | Net Sharpe | Cost drag | Turnover (per year) |
| :----------------- | -----------: | ---------: | --------: | ------------------: |
| Mean-variance      |        1.284 |      1.234 |     0.049 |                5.87 |
| Inverse volatility |        1.024 |      0.977 |     0.047 |                4.64 |
| Equal weight       |        0.960 |      0.948 |     0.011 |                1.41 |
| Random Forest      |        0.856 |      0.660 |     0.196 |               26.02 |
| XGBoost            |        0.762 |      0.504 |     0.258 |               36.89 |
| LSTM               |        0.624 |      0.414 |     0.209 |               31.70 |

### Do the forecasts show skill? (Table 4)

| Model         | Hit rate | Share of up days (base rate) | Out-of-sample R-squared vs zero forecast | Mean rank IC |
| :------------ | -------: | ---------------------------: | ---------------------------------------: | -----------: |
| XGBoost       |   50.42% |                       53.05% |                                   -0.119 |       0.0028 |
| Random Forest |   52.02% |                       53.05% |                                   -0.026 |       0.0102 |
| LSTM          |   49.62% |                       53.07% |                                   -1.604 |      -0.0088 |

### Effect of slower rebalancing, net Sharpe (Table 11)

| Strategy           | Weekly | Monthly | Change |
| :----------------- | -----: | ------: | -----: |
| Mean-variance      |  1.234 |   1.224 | -0.011 |
| Inverse volatility |  0.977 |   1.036 | +0.059 |
| Equal weight       |  0.948 |   0.997 | +0.049 |
| Random Forest      |  0.660 |   0.991 | +0.330 |
| XGBoost            |  0.504 |   0.975 | +0.471 |
| LSTM               |  0.414 |   0.718 | +0.304 |

### Findings

|  #  | Finding                                                                                         | Evidence                                                                                                                                      |
| :-: | :---------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | At the pre-specified weekly frequency, the classical rules beat every ML portfolio after costs. | Net Sharpe 0.95 to 1.23 against 0.41 to 0.66                                                                                                  |
|  2  | ML portfolios trade far more and pay for it.                                                    | 26 to 37 turns a year, 0.20 to 0.26 Sharpe points lost to costs, against 0.01 to 0.05 for the classical rules                                 |
|  3  | Costs widen the gap but do not explain all of it.                                               | ML rules also trail the classical rules before costs, and forecasts do not beat the base rate of up days                                      |
|  4  | ML becomes competitive only when it trades rarely and cheaply.                                  | With monthly rebalancing and halved costs, XGBoost and Random Forest edge past equal weight, but not past inverse volatility or mean-variance |
|  5  | A forecast-breadth cash overlay helps the tree models.                                          | Random Forest net Sharpe rises from 0.660 to 0.724 at weekly rebalancing                                                                      |
|  6  | The 40% cap is respected at every rebalance.                                                    | Zero breaches across 942 rebalances, maximum weight exactly 40.0%                                                                             |
|  7  | The ranking is not stable across stress regimes.                                                | Mean-variance is least damaged in 2008 and 2022; Random Forest is best in the COVID window and worst in 2022                                  |
|  8  | The ML shortfall is statistically meaningful against every benchmark.                           | All nine ML-versus-classical Sharpe differences are negative; 7 of 9 pass the Bonferroni threshold, Random Forest versus equal weight is borderline (Table 10) |

---

## Report

[`Capstone_Report.pdf`](Capstone_Report.pdf) (34 pages, November 2026) is the written report for this project: *Machine Learning (Deep) Application to Portfolio Allocation: Do One-Day-Ahead Forecasts Survive Transaction Costs in a Multi-Asset Portfolio?* It is also published on [ResearchGate](https://www.researchgate.net/publication/419098138_Machine_Learning_Deep_Application_to_Portfolio_Allocation_Do_One-Day-Ahead_Forecasts_Survive_Transaction_Costs_in_a_Multi-Asset_Portfolio) with DOI [10.13140/RG.2.2.18044.58240](https://doi.org/10.13140/RG.2.2.18044.58240). Every number in it comes from the executed run saved in the notebook.

| Section                          | Page | What it covers                                                                                                      |
| :------------------------------- | ---: | :------------------------------------------------------------------------------------------------------------------ |
| **Abstract**                     |    2 | Question, design and headline answer                                                                                |
| **1. Introduction**              |    2 | Motivation, problem statement, research questions RQ1 to RQ3 and contributions                                      |
| **2. Theoretical Framework**     |    4 | Classical allocation and its critics, ML in asset pricing, deep learning on daily data, crypto as an asset class    |
| **3. Methodology**               |    6 | Data, features, models, walk-forward protocol, weight rules, backtest accounting, metrics, bootstrap inference       |
| **4. Implementation**            |   12 | Code availability, the backtest, cap and audit routines shown as listings, and how to run the notebook              |
| **5. Results**                   |   15 | Forecast diagnostics, performance, cost drag, regimes, inference, sensitivity, cash-aware variant, risk-free rate   |
| **6. Discussion**                |   27 | Interpretation, relation to the literature, 14 threats to validity and what would change the verdict                |
| **7. Conclusion and Future Work** |   31 | Answer to the research question and the planned next steps                                                          |
| **References**                   |   32 | 41 sources in MLA format                                                                                            |

### Answers to the research questions

| Question                                                                       | Answer                                                                                                                                                                                       |
| :----------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **RQ1** Does any ML portfolio beat all three classical benchmarks after costs? | No. At weekly rebalancing all nine pairwise net Sharpe differences are negative. At monthly rebalancing with halved costs, XGBoost and Random Forest edge past equal weight only             |
| **RQ2** Which model generalises best under walk-forward evaluation?           | Random Forest (net Sharpe 0.660), then XGBoost (0.504) and the LSTM (0.414)                                                                                                                  |
| **RQ3** Is the ranking stable across market regimes?                           | No. Mean-variance is least damaged in 2008 and 2022, Random Forest is best in the COVID window and worst in 2022, and all six strategies lose in both 2008 and 2022                           |

---

## Repository contents

| File                                               | Description                                                       |
| :------------------------------------------------- | :---------------------------------------------------------------- |
| [`Capstone_Project.ipynb`](Capstone_Project.ipynb) | Complete pipeline with the outputs of the executed run (36 cells) |
| [`Capstone_Report.pdf`](Capstone_Report.pdf)       | Written report with the full method, results and discussion       |
| [`LICENSE`](LICENSE)                               | License for the code in this repository                           |
| [`README.md`](README.md)                           | This file                                                         |

---

## Notebook structure

The notebook first defines the pipeline and then runs it step by step.

| Part                                | Content                                                                                                                     |
| :---------------------------------- | :-------------------------------------------------------------------------------------------------------------------------- |
| **Setup and configuration**         | Imports, seeds, package check and the `CONFIG` dictionary                                                                   |
| **Data**                            | Yahoo Finance download with retry and caching, SHA-256 hashing of the cached files, NYSE calendar alignment, coverage table |
| **Features**                        | Twenty causal features, next-day return target, warm-up report and an end-to-end no-look-ahead check                        |
| **Models**                          | XGBoost, Random Forest and LSTM factories, walk-forward harness with per-refit seeding, checkpoints and a progress ledger   |
| **Portfolio, backtest and metrics** | Weight rules with the cap routine, drift-aware net-of-cost backtest, performance statistics, regime tables, block bootstrap |
| **Step 1**                          | Data and features                                                                                                           |
| **Step 2**                          | Walk-forward forecasts (the longest step)                                                                                   |
| **Step 3**                          | Weights, backtests and the cap and cash audit                                                                               |
| **Step 4**                          | Summary of results, Sortino and gross-to-net checks                                                                         |
| **Step 5**                          | Equity curves and drawdowns                                                                                                 |
| **Step 6**                          | Regime analysis (2008, COVID shock, 2022)                                                                                   |
| **Step 7**                          | Bootstrap inference on the net Sharpe difference versus equal weight                                                        |
| **Steps 8a and 8b**                 | Sensitivity to costs, rebalancing frequency, weight construction and the risk-free rate                                     |

---

## Method in brief

| Weight rule             | Definition                                                                                     |
| :---------------------- | :--------------------------------------------------------------------------------------------- |
| **Equal weight**        | $w_i = 1/N$ over the live assets                                                               |
| **Inverse volatility**  | $w_i = \dfrac{1/\sigma_i}{\sum_j 1/\sigma_j}$ with $\sigma_i$ the 21-day annualised volatility |
| **Mean-variance**       | Maximum-Sharpe long-only portfolio with a Ledoit-Wolf covariance and 252-day mean returns      |
| **ML forecast weights** | $w_i \propto \mathrm{rank}(\hat f_i)/\sigma_i$ over assets with a positive forecast            |
| **Cash-aware variant**  | The same sleeve scaled by $n_{\text{positive}}/n_{\text{live}}$, the remainder held in cash    |

| Backtest convention | Definition                                                                                                             |
| :------------------ | :--------------------------------------------------------------------------------------------------------------------- |
| **Drift**           | $w_{i,t} = \dfrac{w_{i,t-1}\,(1 + r_{i,t})}{1 + g_t}$ between rebalances                                               |
| **Trading cost**    | $`C_t = \sum_i \left\lvert w_{i,t}^{\text{new}} - w_{i,t}^{\text{drift}} \right\rvert c_i`$ charged on rebalance dates |
| **Cash**            | Uninvested weight earns the risk-free rate, so weights plus cash sum to one every day                                  |
| **Cap**             | Excess above 40% is redistributed to assets with room, and any unplaceable remainder is held in cash                   |

---

## Getting started

| Option            | Steps                                                                                                                    |
| :---------------- | :----------------------------------------------------------------------------------------------------------------------- |
| **Google Colab**  | Click the **Open in Colab** badge, optionally choose **Runtime > Change runtime type > GPU**, then **Runtime > Run all** |
| **Local Jupyter** | Clone the repository, install the requirements below, then open the notebook and run all cells                           |

```bash
git clone https://github.com/abrar2030/WQU-Capstone-Project.git
cd WQU-Capstone-Project
jupyter notebook Capstone_Project.ipynb
```

The Colab badge assumes the default branch is called `main`. If your branch has a different name, change it in the badge link.

### Requirements

| Package              | Used for                                                                            |  Needed  |
| :------------------- | :---------------------------------------------------------------------------------- | :------: |
| Python 3.10 or newer | Runtime                                                                             |   Yes    |
| `numpy`, `pandas`    | Data handling                                                                       |   Yes    |
| `scipy`              | SLSQP optimiser for the mean-variance rule                                          |   Yes    |
| `matplotlib`         | Figures                                                                             |   Yes    |
| `scikit-learn`       | Random Forest, Ledoit-Wolf covariance, scaling (installed automatically if missing) |   Yes    |
| `xgboost`            | Gradient boosting (installed automatically if missing)                              |   Yes    |
| `yfinance`           | Price data (installed automatically if missing)                                     |   Yes    |
| `tensorflow`         | LSTM arm                                                                            | Optional |

Without TensorFlow the notebook runs the tree models and skips the LSTM.

---

## Outputs and runtime

The notebook creates an `outputs/` folder next to itself. The tables and figures of the executed run are also embedded in the notebook.

| Output                     | Content                                                                         |
| :------------------------- | :------------------------------------------------------------------------------ |
| Cached prices and volumes  | Downloaded data, with SHA-256 hashes recorded as the data vintage               |
| Forecast checkpoints       | One file per model, plus a `.progress` ledger that records each completed refit |
| Mean-variance weight cache | Weights for the weekly rebalance schedule, reused by the sensitivity step       |
| Figures                    | PNG files for each figure, all at one common size                               |

| Scenario                                                  | Approximate time                                                     |
| :-------------------------------------------------------- | :------------------------------------------------------------------- |
| First full run on a GPU (download, all models, all steps) | 20 to 60 minutes                                                     |
| Rerun with the forecast checkpoints kept in `outputs/`    | A few minutes (Step 2 reloads the checkpoints instead of retraining) |
| Resume after an interrupted session                       | Continues from the last completed refit                              |

---

## Configuration

All settings live in the `CONFIG` dictionary near the top of the notebook.

| Setting               | Default                                   | Meaning                                            |
| :-------------------- | :---------------------------------------- | :------------------------------------------------- |
| `universe`            | SPY, QQQ, TLT, GLD, DBC, BTC-USD, ETH-USD | Assets in the portfolio                            |
| `start`, `end`        | 2007-01-01, 2026-09-23                    | Sample window (the end date is pinned)             |
| `initial_window_days` | 252                                       | Trading days before the first refit and rebalance  |
| `refit_interval_days` | 63                                        | Quarterly refits                                   |
| `rebalance_days`      | 5                                         | Weekly rebalancing                                 |
| `cost_bps`            | 10 (ETFs), 25 (crypto)                    | Trading cost per unit of notional traded           |
| `cap`                 | 0.40                                      | Maximum weight per asset (long-only)               |
| `risk_free`           | 0.0                                       | Annual risk-free rate paid on the cash leg         |
| `rf_scenarios`        | 0%, 2%, 4%                                | Rates reported in Step 8b                          |
| `feature_warmup`      | `"full"`                                  | Each rolling feature needs its full nominal window |
| `mv_lookback`         | 252                                       | Estimation window of the mean-variance rule        |
| `seed`                | 42                                        | Base random seed                                   |
| `lstm`                | 2 x 64 units, 60-day sequences            | Batch 512, up to 50 epochs, early stopping         |
| `bootstrap`           | 1000 draws, block 10, seed 7              | Block bootstrap settings                           |
| `fast_mode`           | `True`                                    | Smaller tree ensembles, no initial grid search     |

---

## Reproducibility

| Topic               | What the notebook does                                                                                                                                               | Note                                                                                                                                               |
| :------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Data vintage**    | Fixed end date, cached price files hashed with SHA-256                                                                                                               | Yahoo Finance can revise historical data                                                                                                           |
| **Random seeds**    | Base seed 42, and each LSTM refit uses the base seed plus the refit index through `tf.keras.utils.set_random_seed`                                                   | The reported results were produced when only TensorFlow was seeded, so a rerun of the LSTM arm can differ slightly. The tree models are unaffected |
| **Feature warm-up** | `feature_warmup="full"` requires each rolling feature's full window                                                                                                  | The saved forecast checkpoints were generated under an earlier `min_periods=1` convention, which affects only the warm-up rows of each asset       |
| **No look-ahead**   | Features at day _t_ use information up to the close of _t_, the scaler is fitted on the training window only, and a check recomputes features from truncated history | The check is run in the data section of the notebook                                                                                               |
| **Resumability**    | Forecasts are checkpointed after every refit                                                                                                                         | Rerunning continues from the last completed refit                                                                                                  |

---

## Citation

If you use this work, please cite the report:

```bibtex
@misc{ahmed2026mlportfolio,
  title        = {Machine Learning (Deep) Application to Portfolio Allocation: Do One-Day-Ahead Forecasts Survive Transaction Costs in a Multi-Asset Portfolio?},
  author       = {Ahmed, Abrar and Fallah, Timothy Franklin and Adekoya, Adebowale Solomon},
  year         = {2026},
  month        = nov,
  howpublished = {MSc Financial Engineering thesis (MScFE 690 Capstone Project), WorldQuant University},
  doi          = {10.13140/RG.2.2.18044.58240},
  url          = {https://www.researchgate.net/publication/419098138_Machine_Learning_Deep_Application_to_Portfolio_Allocation_Do_One-Day-Ahead_Forecasts_Survive_Transaction_Costs_in_a_Multi-Asset_Portfolio}
}
```

---

## Authors, license and disclaimer

| Authors                   |             |
| :------------------------ | :---------- |
| Abrar Ahmed               | Group 17852 |
| Timothy Franklin Fallah   | Group 17852 |
| Adebowale Solomon Adekoya | Group 17852 |

**Advisor:** Ritabrata Bhattacharyya

**License:** see the [LICENSE](LICENSE) file.

**Disclaimer:** this repository is an academic project. It is not investment advice, and the results are historical simulations that do not guarantee future performance.
