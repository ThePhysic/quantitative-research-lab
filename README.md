# Quantitative Research Lab

Empirical studies of return predictability, trading frictions, and market risk. The lab uses historical exchange rates and limit order books, with publication-aware features, chronological holdouts, and auditable research artifacts.

[![Research checks](https://github.com/ThePhysic/quantitative-research-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ThePhysic/quantitative-research-lab/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/ThePhysic/quantitative-research-lab/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/ThePhysic/quantitative-research-lab/actions/workflows/pages.yml)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776ab)](pyproject.toml)
[![Environment locked with uv](https://img.shields.io/badge/environment-uv-5C3E90)](uv.lock)

**[Open the interactive research explorer](https://thephysic.github.io/quantitative-research-lab/)** · [Versioned releases](https://github.com/ThePhysic/quantitative-research-lab/releases) · [Reproduction guide](docs/reproduction.md)

## Research studies

### Do large FX price deviations reverse?

The Federal Reserve Board H.10 panel contains **37,596 noon buying rates** across six currencies in 2001–25. The study tests one-sided price deviations and volatility interactions in 2021–25 across five fitted currencies. CHF is held back for a transfer test. The one-week forecast panel contains 1,300 fitted-currency observations across 260 weeks.

- **Registered tests.** Reversal averaged **−0.15 bp** across 241 qualifying weeks, with a marginal 95% circular eight-week block interval of **[−9.45, +9.40] bp**. The regime model’s paired squared-error improvement was **−44.62 bp²** across 260 weeks, with a 95% interval of **[−98.69, +6.17] bp²**. Both Holm-adjusted p-values were 1.00.
- **Scope.** The bootstrap groups same-week currencies before resampling. The selected major currencies share USD exposure. The portfolio experiment uses hypothetical rebalances at benchmark fixings, charges turnover, and omits executable spreads and carry.

![Held-out FX forecast errors and hypothetical portfolio paths](reports/mean/results.png)

[FX paper](reports/mean/paper.md) · [Registered design](configs/mean-protocol.md) · [Trial results](reports/mean/trials.csv) · [Federal Reserve source manifest](configs/daily.json) · [Implementation](qlab/mean.py)

### Do book and trade-flow features improve short-horizon forecasts?

The Bitstamp source files cover **7,174,232 five-level book rows** and **972,403 unique trades** via Tardis.dev. The fixed intraday windows contribute 598,841 valid quote states and 80,691 trades. BTC/USD supplies training observations. BTC/USD and the ETH/USD transfer each use twelve held-out first-of-month dates in 2025.

- **Registered test.** Book and executed-flow features reduced five-second BTC/USD Brier loss by **0.0320** versus history and spread. Whole-date paired resampling gives a 95% interval of **[0.0017, 0.0654]**. The exact two-sided date sign-flip test gives **p = 0.0864** under its sign-symmetry assumption.
- **Post-registration and execution.** Gains concentrated in the second half of 2025. Grouping by quarter gives exploratory **p = 0.50** on each asset. All seven hypothetical execution scenarios lost money on both assets, including the zero-fee touch case. At one basis point per side, marked losses were **2.07 bp per dollar bought on BTC** and **2.69 bp on ETH**. Twelve dates, a shared market calendar and observed displayed depth limit the strength of inference.

![Brier loss reduction by held-out date for BTC and ETH](reports/micro/brier.png)

[Microstructure paper](reports/micro/paper.md) · [Registered dates and models](configs/micro.json) · [Coverage](reports/micro/coverage.csv) · [Forecast trials](reports/micro/trials.csv) · [Execution scenarios](reports/micro/execution.csv) · [Source checksums](configs/micro-sources.json) · [Implementation](qlab/micro.py)

### Does adaptive variance forecasting improve risk estimates?

The study compares EWMA variance against a fixed baseline on six FX series. A separate Bitstamp BTC/USD sample contains **1,116,569** displayed-book updates over eight dates and measures quoted liquidity under a hypothetical sale.

- **Registered test.** Adaptive-minus-static QLIKE was **−0.1397** across **1,499** joint FX dates in 2020–25. The 95% paired interval was **[−0.2169, −0.0520]** using contiguous 20-date blocks. Scores are averaged across currencies before resampling.
- **Tail and stress diagnostics.** The filtered 500-interval 97.5% basket VaR had **42** exceptions, compared with **24** for the fixed estimator. Adaptive variance improved the registered loss measure. Tail calibration, stress returns and bid capacity are separate descriptive results. Sparse tails and the limited venue sample constrain generalization.

![FX basket losses, predicted loss thresholds and rolling exception frequencies](reports/risk/basket.png)

[Risk paper](reports/risk/paper.md) · [Registered risk design](docs/risk-protocol.md) · [Calibration scores](reports/risk/scores.json) · [Quote sources](configs/risk-quotes.json) · [Risk export contract](docs/risk-exports.md) · [Implementation](qlab/risk.py)

## Reproduce the evidence

Use Git, [uv](https://docs.astral.sh/uv/) and CPython 3.13. Dependency installation needs network access or a populated uv cache. Run the following in a full clone to include Git protocol history.

```sh
uv sync --frozen --extra test
uv run --offline --frozen --extra test python -m qlab.registry verify
uv run --offline --frozen --extra test python -m qlab.registry history
uv run --offline --frozen --extra test python -m qlab.registry run mean-reversion work/fx
```

The checks report **58 registered inputs and artifacts** and **three frozen Git registrations**. The final command compares the regenerated FX paper, figure, trial table, study JSON and archive sensitivity, then writes `work/fx/reproduction.json`. Use a new output path on each run. Measured clean-checkout workflows took roughly **8–28 seconds** each offline and **about one minute** for microstructure with a warm data cache. The initial microstructure run needs network access to retrieve 68 pinned objects and roughly **263 MB** of compressed cache space. [All commands, timings and data requirements](docs/reproduction.md)

## Research integrity

- **Protocol history.** The three research designs were committed before final evaluation. The registry checks their ancestry and Git contents. The [frozen evidence revision](https://github.com/ThePhysic/quantitative-research-lab/tree/research-evidence-v1) reproduces the original release catalogue.
- **Publication and vintage.** Features use information available at the decision boundary, with training-only fitted transformations and purged labels where needed. Checking 324 dated H.10 releases found one revised JPY quote and three January 2020 issues with timing ambiguity. The archived-release sensitivity preserved the primary FX conclusions and changed the filtered basket VaR exception count from 42 to 41. [Data contract](docs/daily-data.md) · [Archive evidence](data/manifests/daily-vintage-audit.json)
- **Complete trials and provenance.** The checksummed registry includes stored protocols, source manifests, analysis modules and report artifacts. The papers label exploratory comparisons, adverse outcomes and checks that reuse the final sample. [Experiment registry](configs/experiments.json) · [Data attribution and rights](docs/data-rights.md)

## Research engineering

```mermaid
flowchart LR
    A["H.10 releases<br/>Bitstamp books and trades"] --> B["Validated observations<br/>Publication and receipt clocks"]
    B --> C["Causal features and targets"]
    C --> D["Chronological fit and evaluation"]
    D --> E["Predictive evidence<br/>Uncertainty and trial records"]
    D --> F["Execution and portfolios<br/>Empirical risk exports"]
```

| Capability | Where to start |
|---|---|
| Point-in-time storage | [Indexed SQLite snapshots and as-of queries](qlab/store.py) with named, transactional batches and versioned release history |
| Execution and accounting | [Separate vectorized and event-driven paths](qlab/backtest.py), reconciled under shared assumptions for inventory, FIFO gains, cash, fees and marks |
| Numerical performance | [Recorded benchmark](reports/benchmark.json) across 37,596 FX observations and four lookbacks. Bounded batches reduced median runtime from **2.685 s to 0.034 s**, about **78×** on the measured host. The 149,124 finite outputs matched the direct reference. Peak traced allocation rose from 2.41 MB to 3.52 MB |
| Research interfaces | [Full architecture diagram and Python entry points](docs/architecture.md) · [Verifiable research tasks](docs/research-tasks.md) · [Risk engine data contract](docs/risk-exports.md) |
