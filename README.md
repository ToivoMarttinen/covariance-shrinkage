# Covariance Shrinkage and Minimum Variance Portfolios

Toivo Marttinen · Bachelor's thesis in Finance · Aalto University School of Business, 2026

Does covariance shrinkage reduce realized volatility more as the number of eligible stocks grows? I compare sample covariance with [Ledoit–Wolf constant-correlation shrinkage](https://doi.org/10.3905/jpm.2004.110) in global minimum variance portfolios. The monthly backtest covers 50, 100, 150 and 200 U.S. stocks from 2015 to 2025.

## Key files

- [estimators.py](thesis_analysis/estimators.py) computes covariance estimates and portfolio weights.
- [backtest.py](thesis_analysis/backtest.py) tracks daily returns, positions and turnover.
- [reporting.py](thesis_analysis/reporting.py) calculates performance measures and bootstrap intervals.

## Demo

Run the example with simulated returns using Python 3.13.

```sh
python -m pip install -r requirements.txt
python run_study.py
```

The empirical study uses CRSP and Fama–French data, which are excluded from this repository. See the [required CRSP columns](scripts/prepare_crsp.py) and [input paths](run_study.py).

ChatGPT assisted with code development and testing.
