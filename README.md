# Quantitative Research & Systematic Alpha Modeling Lab

Three empirical studies investigate when prices, order books and market conditions help forecast returns or risk. Each paper starts with a falsifiable question, records the information available at decision time, and reports what happened on held-out observations. The repository includes the data contracts, source manifests, experiment history and code needed to reproduce the findings.

| Study | Held-out evidence | Research paper |
|---|---|---|
| **Conditional FX mean reversion** | Over 241 active weeks in 2021–25, opposing a large published deviation returned **−0.15 bp** on average across qualifying currencies. The 95% time-block interval was **−9.45 to +9.40 bp**. Neither preregistered test established reversal or an improvement from volatility conditioning. | [FX forecasts, transfer to CHF, and constrained portfolios](reports/mean/paper.md) |
| **Order books and short-horizon returns** | Book and trade-flow features reduced five-second BTC/USD Brier loss by **0.0320** across twelve held-out 2025 dates (paired bootstrap interval **0.0017 to 0.0654**, exact sign-flip **p = 0.0864**). Gains concentrated in the second half of the year. A post-registration comparison grouping dates by quarter gave **p = 0.50**. All seven registered execution scenarios lost money on both BTC and ETH. | [Market microstructure, feature ablations and execution](reports/micro/paper.md) |
| **Volatility, tail losses and liquidity** | On 1,499 final FX dates, adaptive variance forecasts reduced average QLIKE loss by **0.140** relative to the fixed baseline (95% block interval for the reduction **0.052 to 0.217**). The 500-observation filtered basket VaR still breached on **42 dates**. | [Empirical risk, tail calibration and displayed-liquidity stress](reports/risk/paper.md) |

## Reproduce a result

From the repository root, use uv and the locked Python 3.13 environment. The FX and risk studies run offline after dependency installation. Their inputs include a public Federal Reserve snapshot and aggregate liquidity profiles.

```sh
uv sync --frozen --extra test
uv run --offline --frozen --extra test python -m pytest -q
uv run --offline --frozen --extra test python -m qlab.registry verify
uv run --offline --frozen --extra test python -m qlab.registry run mean-reversion work/reproduction/mean
```

The last command regenerates the FX paper, figure, trial table and numerical results in a fresh directory and compares them with the released evidence. To reproduce the book study, run the corresponding `microstructure` recipe. Its first execution downloads 68 checksummed Bitstamp research archives, about 263 MB compressed. Raw trades and books stay in local storage. [All study and benchmark commands](docs/reproduction.md)

## What was measured

- **FX** — 37,596 observed noon buying rates in six currencies from 2001 through 2025. Publication timing, currency quotation direction, missing days and archive vintages matter for both prediction and risk calibration. [Source and availability assumptions](docs/daily-data.md) · [Dated-release cross-check](data/manifests/daily-vintage-audit.json)
- **Microstructure** — 7,174,232 vendor-reconstructed five-level book rows and 972,403 unique trades across the full input files. The fixed intraday windows contributed 598,841 valid quote states and 80,691 trades. BTC supplied the training data. ETH tested transfer on the same final calendar dates. [Coverage by session](reports/micro/coverage.csv) · [Registered comparison](configs/micro.json)
- **Execution** — The FX experiment applied constrained covariance-based allocation, measured turnover and market exposure, and charged portfolio costs. The book experiment simulated later marketable orders, partial fills, latency and liquidity limits. At one basis point per side, the latter lost **2.07 bp per dollar bought on BTC** and **2.69 bp on ETH**. All executions are hypothetical. [Portfolio attribution](reports/mean/study.json) · [Execution scenarios](reports/micro/execution.csv)

## Reuse the laboratory

| Deliverable | Start here |
|---|---|
| Point-in-time data, feature computation, statistical models, experiment tracking and two independently reconciled accounting paths | [Architecture and Python interfaces](docs/architecture.md) |
| Executable mean-reversion benchmark, training-only observation tool, reference solutions and P1 trajectory replay | [Research tasks and verifiers](docs/research-tasks.md) |
| P6-compatible asset risk profiles, correlation matrices, historical shocks and liquidity summaries | [Risk export contract](docs/risk-exports.md) · [Versioned calibration](reports/risk/p6-v1.json) |
| Profiled numerical optimization, output equivalence, allocation measurements and reproduction | [Measured performance](reports/benchmark.json) |
| Registered hypotheses, full trial tables and reproduction commands | [Experiment registry](configs/experiments.json) |

The research concerns selected historical periods, instruments and measurement conventions. FX fixings omit executable spreads and carry. Bitstamp observations cover selected windows on the first of each month and expose displayed depth. The papers report uncertainty, failed hypotheses and how strongly the data support each interpretation.

An independent check of 324 dated Federal Reserve releases found one revised JPY quotation and three January 2020 issues with timing ambiguity. Repeating the fixed designs with the archived quote and conservative release dates preserved both primary FX conclusions. The filtered basket VaR breach count changed from 42 to 41. [Vintage audit and source evidence](data/manifests/daily-vintage-audit.json)
