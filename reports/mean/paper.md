# Conditional mean reversion in USD exchange rates

## Abstract

On five currency series in 2021–25, a one-week position opposing a large published price deviation had a mean sign-adjusted return of **-0.15 bp** (95% time-block interval -9.45 to 9.40 bp). The multiplicity-adjusted test does not establish the prespecified directional reversal claim. The paired forecast comparison does not establish incremental squared-error improvement from volatility conditioning. A sixth currency tests transfer of the frozen model.

## Motivation and data

Temporary currency demand could pull a spot rate away from a recent reference. A shift in fundamentals can move the reference itself, while a shared USD exposure links currencies. Meese and Rogoff's out-of-sample comparisons motivate a zero-change benchmark. Engel and West give conditions under which present-value exchange rates behave like near-random walks. This experiment studies deviations from a local historical statistic. An equilibrium exchange rate would require a separate model. [Meese and Rogoff (1983)](https://rogoff.scholars.harvard.edu/sites/g/files/omnuum5901/files/rogoff/files/51_jie1983.pdf) · [Engel and West (2005)](https://www.ssc.wisc.edu/~cengel/PublishedPapers/EngelWestJPE.pdf)

The dated input contains 37,596 valid noon buying rates (six named currencies, 2001-01-02 to 2025-12-31). All rates use USD per foreign unit. The continuing-history currency panel conditions inference on this selection. Dates are H.10 reference observations. Information enters features via the source contract's availability timestamp. This is a latest-vintage archive using conservative release assumptions. Historical revisions and irregular publication delays remain sources of uncertainty. [Federal Reserve H.10](https://www.federalreserve.gov/releases/h10/)

Before 2012, the development currencies showed the following daily log-return behavior. Excess kurtosis and dependence in absolute returns motivate time-block inference and a volatility interaction.

| Currency | Daily returns | Lag-1 return corr. | Lag-1 absolute-return corr. | Excess kurtosis |
|---|---|---|---|---|
| CAD | 2765 | 0.002 | 0.148 | 5.33 |
| JPY | 2765 | -0.037 | 0.084 | 4.22 |
| AUD | 2765 | -0.049 | 0.205 | 11.85 |
| EUR | 2765 | 0.004 | 0.021 | 2.23 |
| GBP | 2765 | 0.005 | 0.124 | 5.37 |

## Design and inference

Decisions are dated Friday 23:59 UTC. At each decision take the latest eligible observation, discarding a source rate older than 21 days. The predictor z equals the current log rate minus its rolling 20-observation mean, divided by the sample standard deviation of the same window. Alternative references use a 60-observation mean or a 20-observation median. High volatility means the 20-observation standard deviation of daily log changes exceeds its trailing 252-observation median. Momentum is the five-observation log change. Every lookback is one-sided.

The target is the simple return between first common development-currency fixings in successive calendar weeks (or four weeks apart). The independently held-back CHF series uses its own fixing calendar. Model fitting excludes labels whose release falls on or after the fold start. Evaluation excludes labels ending outside the fold. Expanding fits are frozen for three validation periods and again for the final 2021–25 period. CHF enters only the final scoring pipeline. Pooled univariate OLS, OLS with regime, and shallow gradient boosting use identical rows. The OLS interaction adds a high-volatility intercept and slope difference. Boosting uses 60 fixed rounds, seven leaves and 60 observations per leaf without internal validation.

The confirmatory reversal statistic averages sign-adjusted returns across developed currencies with |z| ≥ 1 on each decision week, then across weeks with any qualifying currency. The second statistic averages paired squared-error improvements over currencies, then time. Circular eight-week blocks preserve common time shocks and repeated information within the chosen block length. Two prespecified one-sided tests use centered bootstrap p-values and Holm adjustment. Ordinary percentile intervals below are marginal 95% intervals, conditional on frozen fits and the observed period. The four-week outcome overlaps, so descriptive row counts give no measure of precision.

## Held-out findings

| One-week fitted-currency estimand | Effect | 95% interval | Weeks | Holm p |
|---|---|---|---|---|
| Signed reversal (bp) | -0.15 | [-9.45, 9.40] | 241 | 1.0000 |
| Regime improvement (bp²) | -44.62 | [-98.69, 6.17] | 260 | 1.0000 |

Forecast RMSE in basis points. A lower value means smaller errors. The transfer column uses CHF with parameters estimated entirely on the other currencies.

| Model | Five currencies 1w | Five currencies 4w | CHF 1w | CHF 4w |
|---|---|---|---|---|
| Zero change | 115.23 | 226.05 | 116.93 | 221.21 |
| Training mean | 115.40 | 227.46 | 116.84 | 220.47 |
| 20-day deviation | 115.44 | 227.50 | 116.88 | 220.28 |
| 60-day deviation | 115.38 | 227.71 | 116.82 | 221.05 |
| 20-day median | 115.47 | 227.51 | 116.91 | 220.32 |
| 20-day regime interaction | 115.63 | 227.92 | 116.75 | 220.35 |
| Gradient boosting | 115.43 | 226.37 | 116.08 | 219.61 |

On the one-week final panel, boosting minus 20-day OLS RMSE was -0.01 bp. This comparison captures the combined effects of extra features and nonlinear fitting. Extreme-deviation outcomes averaged 6.18 bp in low-volatility observations (n=372) and -9.23 bp in high-volatility observations (n=344). These subgroup means pool observations and can reflect currency composition.

![Held-out forecast errors and hypothetical wealth](results.png)

### Parameter and time stability

| Fit | Latest eligible label release | Low-vol slope (bp/z) | High-vol slope (bp/z) |
|---|---|---|---|
| validation-1 | 2011-12-28 | -0.71 | -1.81 |
| validation-2 | 2014-12-30 | 0.09 | -0.63 |
| validation-3 | 2017-12-27 | -0.44 | -1.38 |
| final | 2020-12-29 | 0.93 | -2.63 |

Development one-week RMSE (bp), with full model and horizon records in the trial registry.

| Period | Zero | Linear 20d | Regime | Boosting |
|---|---|---|---|---|
| validation-1 | 105.68 | 107.08 | 107.18 | 108.85 |
| validation-2 | 134.53 | 134.68 | 134.75 | 135.79 |
| validation-3 | 123.18 | 123.20 | 123.23 | 124.24 |

Regime-model one-week out-of-sample R² versus a zero return, reported as percentages. Negative values indicate a larger squared error than the benchmark.

| Currency | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| CAD | -0.14% | -0.20% | -1.44% | -5.49% | 0.48% |
| JPY | -2.70% | -1.20% | -1.13% | -0.75% | 0.54% |
| AUD | -1.15% | -0.55% | -0.58% | -2.32% | 0.78% |
| EUR | -3.87% | -0.91% | -1.40% | -1.16% | 0.23% |
| GBP | -0.50% | -0.45% | -0.10% | -0.67% | 0.14% |

In the prespecified EUR/GBP ratio, 134 of 260 eligible weeks had |60-day z| ≥ 1. The signed next-week ratio return was 6.01 bp (marginal block interval -6.37 to 17.51). The outcome measures the euro's return in pounds, calculated as (1 + r_EUR)/(1 + r_GBP) − 1, where both currency returns are measured in USD. A USD investor taking equal opposing dollar positions would earn the difference between the two USD returns per dollar of each leg before costs. This exploratory comparison evaluates the cross-rate signal.

## Portfolio translation

The one-week regime forecasts enter a long-only allocation with a USD cash balance. Maximize expected simple return minus ten times weekly variance. Estimate covariance from the latest 52 fully released weekly returns, compare 0% and 50% shrinkage to the diagonal, cap each currency at 35%, and cap total invested wealth at 100%. Equal weighting provides a broad USD-basket benchmark. A fixed fee on dollar turnover is paid on entry, rebalancing, and final liquidation. Solve for post-cost wealth before sizing each trade. Turnover below is cumulative one-way turnover over the whole holdout. Beta is measured against a weekly equal-currency basket. Cost break-even is the one-way fee exhausting cumulative gross profit.

| Allocation | Gross | Net 2 bp | Net 10 bp | Turnover | Invested | Basket β | Break-even bp |
|---|---|---|---|---|---|---|---|
| equal | -11.84% | -11.90% | -12.13% | 3.34 | 100.0% | 1.00 | none |
| shrink50 | -11.05% | -12.33% | -17.28% | 72.67 | 48.9% | 0.36 | none |
| shrink0 | -8.58% | -9.89% | -14.96% | 72.32 | 39.7% | 0.28 | none |

Asset gains on the 50%-shrinkage portfolio at 2 bp per traded dollar, expressed as percentages of initial capital. Gains reconcile to net return after subtracting total fees.

| EUR | GBP | AUD | CAD | JPY | Fees | Net |
|---|---|---|---|---|---|---|
| -2.288% | -0.931% | 0.204% | -3.199% | -4.780% | 1.336% | -12.330% |

The mean largest allocation was 24.0%. The simulation sets portfolio weights on Friday and sizes units at the subsequent common fixing. This assumes simultaneous fills at indicative H.10 noon buying rates and exact target-weight rebalancing. USD cash earns zero, and foreign holdings accrue only spot price changes. The data cannot identify a traded spread or distinguish bid–ask bounce from temporary economic pressure. Scenario fees summarize hypothetical implementation costs. Depth, market impact, stochastic fills and executable capacity are unobserved.

## Reproduction and interpretation

From a prepared checkout run `python -m qlab.mean`. The experiment writes deterministic tables, fit records, date-block test results, attribution and a figure. Input and protocol hashes are recorded in `study.json`. Every prespecified comparator, including models that increased final errors, appears in the table. Conclusions concern these currencies, source delays, horizons and years. Dependence can persist beyond the selected block length. Structural changes and selected survivors limit extrapolation. No position in this study was traded.

## Archived-release sensitivity

A post-registration audit compares dated Board issues with the later snapshot. The number of revised currency/date rates is 1. Publication timing changes for 84 observations. The largest absolute rate revision is 0.7390 bp. The first sensitivity holds all fitted predictors fixed and changes the evaluation observations, labels and historically eligible covariance inputs. The second reruns the same fixed specification with earlier audited training information. Neither analysis changes model or portfolio selection. [Source audit](../../data/manifests/daily-vintage-audit.json)

| Vintage calculation | Signed reversal (bp) | Regime improvement (bp²) | Holm p, reversal / regime | Shrinkage net 2 bp |
|---|---|---|---|---|
| Primary archive | -0.1490 | -44.6154 | 1.0000 / 1.0000 | -12.3301% |
| Original fits, audited observations | -0.1490 | -44.6116 | 1.0000 / 1.0000 | -12.3290% |
| Audited training and evaluation | -0.1490 | -43.6495 | 1.0000 / 1.0000 | -12.4149% |

Both prespecified decisions at 5% are stable across the audited alternatives. The archive coverage and residual vintage uncertainty are documented with the source data. Full final scores for both horizons and the CHF transfer are in [the sensitivity artifact](vintage.json).
