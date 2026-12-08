# Machine Learning (Deep) Application to Portfolio Allocation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abrar2030/Capstone-Project/blob/main/Capstone_Project.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Type](https://img.shields.io/badge/type-academic%20project-lightgrey)

**Do one-day-ahead forecasts survive transaction costs in a multi-asset portfolio?**

| Item              | Details                                                                   |
| ----------------- | ------------------------------------------------------------------------- |
| Course            | MScFE 690 Capstone Project                                                |
| Institution       | WorldQuant University                                                     |
| Notebook          | `Capstone_Project.ipynb` (36 cells, outputs of the executed run included) |
| Evaluation sample | 3 January 2008 to 17 September 2026 (942 weekly rebalances)               |

---

## Contents

- [Overview](#overview)
- [Key results](#key-results)
- [Repository contents](#repository-contents)
- [Notebook structure](#notebook-structure)
- [Getting started](#getting-started)
- [Outputs and runtime](#outputs-and-runtime)
- [Configuration](#configuration)
- [Reproducibility notes](#reproducibility-notes)
- [Troubleshooting](#troubleshooting)
- [Authors](#authors)
- [License](#license)
- [Disclaimer](#disclaimer)

---

## Overview

This project tests whether a one-day-ahead machine learning forecast can improve a long-only, weekly rebalanced, multi-asset portfolio once the portfolio has to pay for its own trades.

| Aspect             | Details                                                                                   |
| ------------------ | ----------------------------------------------------------------------------------------- |
| Question           | Does a one-day-ahead ML forecast still add value after transaction costs?                 |
| Portfolio type     | Long-only, weekly rebalanced, multi-asset                                                 |
| Data               | Free daily data from Yahoo Finance                                                        |
| Forecasting models | XGBoost, Random Forest and a compact two-layer LSTM                                       |
| Features           | Twenty causal features per asset                                                          |
| Training scheme    | Refitted every quarter on an expanding window (strict walk-forward evaluation)            |
| Benchmarks         | Equal weight, inverse volatility, Ledoit-Wolf maximum-Sharpe mean-variance                |
| Common rules       | Same data, calendar, 40% position cap and cash accounting for every strategy              |
| Evaluation         | 942 weekly rebalances, regime windows, null-centred block bootstrap, sensitivity analysis |

### Investment universe

| Asset class      | Tickers          | Trading cost per trade |
| ---------------- | ---------------- | ---------------------- |
| Equities         | SPY, QQQ         | 10 bps                 |
| Long bonds       | TLT              | 10 bps                 |
| Gold             | GLD              | 10 bps                 |
| Commodities      | DBC              | 10 bps                 |
| Cryptocurrencies | BTC-USD, ETH-USD | 25 bps                 |

### Strategies compared

| Strategy           | Family           | How weights are set                                        |
| ------------------ | ---------------- | ---------------------------------------------------------- |
| XGBoost            | Machine learning | Forecast-driven weights from gradient boosted trees        |
| Random Forest      | Machine learning | Forecast-driven weights from a tree ensemble               |
| LSTM               | Machine learning | Forecast-driven weights from a two-layer recurrent network |
| Equal weight       | Classical        | Equal allocation across the universe                       |
| Inverse volatility | Classical        | Weights inversely proportional to asset volatility         |
| Mean-variance      | Classical        | Ledoit-Wolf covariance, maximum-Sharpe, capped             |

### Evaluation design

| Component                   | What it covers                                          |
| --------------------------- | ------------------------------------------------------- |
| Regime windows              | 2008, the COVID shock (February to April 2020) and 2022 |
| Statistical inference       | Null-centred block bootstrap on Sharpe differences      |
| Sensitivity: costs          | Alternative transaction cost levels                     |
| Sensitivity: frequency      | Alternative rebalancing frequencies                     |
| Sensitivity: weights        | Alternative weight construction methods                 |
| Sensitivity: risk-free rate | 0%, 2% and 4% scenarios                                 |

---

## Key results

Net of transaction costs, weekly rebalancing, risk-free rate 0%, 3 January 2008 to 17 September 2026.

| Rank | Strategy                            | Net Sharpe | Annual return | Annual volatility | Max drawdown | Annual turnover |
| ---: | ----------------------------------- | ---------: | ------------: | ----------------: | -----------: | --------------: |
|    1 | Mean-variance (Ledoit-Wolf, capped) |      1.234 |        17.58% |            13.91% |      -26.70% |            5.87 |
|    2 | Inverse volatility                  |      0.977 |        10.98% |            11.32% |      -25.70% |            4.64 |
|    3 | Equal weight                        |      0.948 |        17.42% |            18.81% |      -41.22% |            1.41 |
|    4 | Random Forest                       |      0.660 |         9.23% |            15.11% |      -33.14% |           26.02 |
|    5 | XGBoost                             |      0.504 |         7.21% |            16.53% |      -39.13% |           36.89 |
|    6 | LSTM                                |      0.414 |         5.93% |            17.98% |      -43.00% |           31.70 |

### Headline findings

| Finding                                                 | Evidence                                                                                                                                                             |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Classical rules win at the pre-specified frequency      | At weekly rebalancing, the classical rules beat all three ML portfolios after costs.                                                                                 |
| ML portfolios trade far more                            | ML portfolios trade 26 to 37 times a year, against 1.4 to 5.9 times for the classical rules.                                                                         |
| Costs hurt ML much more                                 | ML portfolios lose 0.20 to 0.26 Sharpe points to costs, while the classical rules lose at most 0.05.                                                                 |
| Costs are not the whole story                           | The ML portfolios also trail the classical rules before costs.                                                                                                       |
| No demonstrated forecasting skill                       | Hit rates sit below the share of up days, and out-of-sample R-squared against a zero forecast is negative.                                                           |
| Lower frequency and cheaper trading help ML only partly | At monthly rebalancing with halved costs, XGBoost and Random Forest edge past equal weight, but not past inverse volatility or mean-variance.                        |
| The cap is respected                                    | No strategy breaches the 40% cap at any of the 942 rebalances.                                                                                                       |
| ML rules hold some cash                                 | The base ML rules hold between 1.7% and 8.7% of the portfolio in cash on average, because the cap and the positive-forecast rule leave part of the book unallocated. |

The full analysis is in the project report.

---

## Repository contents

| File                     | Description                                                           |
| ------------------------ | --------------------------------------------------------------------- |
| `Capstone_Project.ipynb` | The complete pipeline and the outputs of the executed run (36 cells). |
| `LICENSE`                | License for the code in this repository.                              |
| `README.md`              | This file.                                                            |

---

## Notebook structure

The notebook first defines the pipeline (Modules 1 to 6) and then runs it step by step.

### Pipeline definition

| Part                    | What it does                                                                                                                        |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Setup and configuration | Imports, seeds, package check and the `CONFIG` dictionary.                                                                          |
| Module 1: data          | Yahoo Finance download with retry and caching, SHA-256 hashing of the cached files, NYSE calendar alignment and the coverage table. |
| Module 2: features      | Twenty causal features, the next-day return target, a warm-up report and an end-to-end no-look-ahead check.                         |
| Module 3: models        | XGBoost, Random Forest and LSTM factories, plus the walk-forward harness with per-refit seeding, checkpoints and a progress ledger. |
| Modules 4 to 6          | Weight rules with the cap routine, the drift-aware net-of-cost backtest, performance statistics, regime tables and block bootstrap. |

### Execution steps

| Step           | What it does                                                                                    | Relative cost |
| -------------- | ----------------------------------------------------------------------------------------------- | ------------- |
| Step 1         | Data and features.                                                                              | Light         |
| Step 2         | Walk-forward forecasts.                                                                         | Heaviest step |
| Step 3         | Weights, backtests and the cap and cash audit.                                                  | Light         |
| Step 4         | Summary of results, Sortino and gross-to-net checks.                                            | Light         |
| Step 5         | Equity curves and drawdowns.                                                                    | Light         |
| Step 6         | Regime analysis.                                                                                | Light         |
| Step 7         | Bootstrap inference on the net Sharpe difference versus equal weight.                           | Light         |
| Step 8a and 8b | Sensitivity to costs, rebalancing frequency and weight construction, and to the risk-free rate. | Moderate      |

---

## Getting started

### Option A: Google Colab

| Step | Action                                                                                                                                              | Notes                                                                                                       |
| ---: | --------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
|    1 | Click the **Open in Colab** badge at the top of this page, or upload `Capstone_Project.ipynb` to [Google Colab](https://colab.research.google.com). | The badge assumes the default branch is called `main`. If yours differs, edit the branch in the badge link. |
|    2 | Optional: choose **Runtime**, then **Change runtime type**, then **Hardware accelerator**, then **GPU**.                                            | The LSTM arm is much faster on a GPU, although a CPU also works.                                            |
|    3 | Choose **Runtime**, then **Run all**.                                                                                                               | The first run trains every model (see runtime below).                                                       |

### Option B: Local Jupyter

```bash
git clone https://github.com/abrar2030/Capstone-Project.git
cd Capstone-Project
jupyter notebook Capstone_Project.ipynb
```

### Requirements

| Requirement                              | Status   | Notes                                                                                           |
| ---------------------------------------- | -------- | ----------------------------------------------------------------------------------------------- |
| Python 3.10 or newer                     | Required |                                                                                                 |
| `numpy`, `pandas`, `scipy`, `matplotlib` | Required | Core numerical and plotting stack.                                                              |
| `scikit-learn`, `xgboost`, `yfinance`    | Required | Installed automatically by the first cell if missing.                                           |
| `tensorflow`                             | Optional | Needed only for the LSTM arm. Without it, the notebook runs the tree models and skips the LSTM. |

---

## Outputs and runtime

The notebook creates an `outputs/` folder next to itself. The tables and figures of the executed run are also embedded in the notebook.

| Output                     | Description                                                 |
| -------------------------- | ----------------------------------------------------------- |
| Cached prices and volumes  | Downloaded Yahoo Finance data, hashed with SHA-256.         |
| Forecast checkpoints       | One set per model, with a `.progress` ledger.               |
| Mean-variance weight cache | Cached weights for the mean-variance rule.                  |
| Figures                    | PNG files for the equity curves, drawdowns and other plots. |

| Scenario                       | What happens                                                                                                           | Expected time                     |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| First run                      | Downloads the data and trains every model.                                                                             | Roughly 20 to 60 minutes on a GPU |
| Interrupted session            | Rerunning resumes from the last completed refit, since forecasts are checkpointed after every refit.                   | Remaining refits only             |
| Checkpoints kept in `outputs/` | Step 2 reloads the forecasts instead of retraining. Portfolios, backtests, tables, bootstrap and sensitivity then run. | A few minutes                     |

---

## Configuration

All settings live in the `CONFIG` dictionary near the top of the notebook.

| Setting               | Default                                   | Meaning                                                                     |
| --------------------- | ----------------------------------------- | --------------------------------------------------------------------------- |
| `universe`            | SPY, QQQ, TLT, GLD, DBC, BTC-USD, ETH-USD | Assets in the portfolio.                                                    |
| `start`, `end`        | 2007-01-01, 2026-09-23                    | Sample window. The end date is pinned so that a rerun sees the same sample. |
| `initial_window_days` | 252                                       | Trading days before the first refit and rebalance.                          |
| `refit_interval_days` | 63                                        | Quarterly refits.                                                           |
| `rebalance_days`      | 5                                         | Weekly rebalancing.                                                         |
| `cost_bps`            | 10 (ETFs), 25 (crypto)                    | Trading cost per unit of notional traded.                                   |
| `cap`                 | 0.40                                      | Maximum weight per asset (long-only).                                       |
| `risk_free`           | 0.0                                       | Annual risk-free rate paid on the cash leg in the headline results.         |
| `rf_scenarios`        | 0%, 2%, 4%                                | Risk-free rates reported in Step 8b.                                        |
| `feature_warmup`      | `"full"`                                  | Each rolling feature requires its full nominal window.                      |
| `mv_lookback`         | 252                                       | Estimation window of the mean-variance rule.                                |
| `seed`                | 42                                        | Base random seed.                                                           |
| `lstm`                | 2 x 64 units, 60-day sequences            | LSTM settings (batch 512, up to 50 epochs, early stopping).                 |
| `bootstrap`           | 1000 draws, block 10, seed 7              | Block bootstrap settings.                                                   |
| `fast_mode`           | `True`                                    | Smaller tree ensembles and no initial grid search.                          |

---

## Reproducibility notes

| Topic           | Details                                                                                                                                                                                                                                                                                                                                                                |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data vintage    | Prices come from Yahoo Finance, which can revise historical data. The data end date is fixed in `CONFIG`, and the cached price files are hashed with SHA-256 when they are written, which records the data vintage.                                                                                                                                                    |
| Seeds           | The base seed is 42. Each LSTM refit is seeded with the base seed plus the refit index through `tf.keras.utils.set_random_seed`, which seeds Python, NumPy and TensorFlow.                                                                                                                                                                                             |
| LSTM reruns     | The reported results were produced before this change, when only TensorFlow was seeded, so rerunning the LSTM arm can give slightly different LSTM numbers. The tree models are unaffected.                                                                                                                                                                            |
| Feature warm-up | The notebook default (`feature_warmup="full"`) requires each rolling feature's full window. The forecast checkpoints behind the reported results were generated earlier under the legacy `min_periods=1` convention, which only affects the warm-up rows of each asset. Regenerating the forecasts with the current definition is listed as future work in the report. |
| No look-ahead   | Features at day _t_ use only information up to the close of day _t_, the scaler is fitted on the training window only, and an end-to-end check recomputes features from truncated history and compares them with the full-sample values.                                                                                                                               |

---

## Troubleshooting

| Problem                                    | What to do                                                                                                                                  |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| TensorFlow is not installed                | The notebook runs the tree models and skips the LSTM. Install `tensorflow` to include it.                                                   |
| The LSTM arm is slow                       | Enable a GPU runtime in Colab. A CPU also works, but takes longer.                                                                          |
| The session was interrupted                | Run the notebook again. It resumes from the last completed refit.                                                                           |
| Step 2 retrains everything                 | Keep the forecast checkpoints in `outputs/` so that Step 2 reloads them.                                                                    |
| Numbers differ slightly from the report    | Yahoo Finance can revise history, and LSTM seeding changed after the reported run. Tree model results are unaffected by the seeding change. |
| The Colab badge does not open the notebook | Edit the branch name in the badge link if your default branch is not `main`.                                                                |

---

## Authors

MScFE 690 Capstone Project, WorldQuant University.

| Name                      |
| ------------------------- |
| Abrar Ahmed               |
| Timothy Franklin Fallah   |
| Adebowale Solomon Adekoya |

---

## License

See the [LICENSE](LICENSE) file.

---

## Disclaimer

This repository is an academic project. It is not investment advice, and the results are historical simulations that do not guarantee future performance.
