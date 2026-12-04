# Research architecture

```mermaid
flowchart TD
    F[Board H.10 archive and dated releases] --> D[FX snapshot and release clock]
    T[Bitstamp book snapshots and trades] --> Q[Validated receipt-time market data]
    D --> A[Causal FX features and future fixing labels]
    D --> R[Variance and tail forecasts]
    D --> P[Training packet and withheld evaluator]
    D --> S[Indexed as-of queries]
    Q --> B[Book depth, executed flow and future midpoints]
    Q --> L[Displayed liquidity stress]
    A --> V[Walk-forward FX fits and CHF transfer]
    B --> M[BTC walk-forward fits and ETH transfer]
    V --> E[Constrained portfolios and costs]
    M --> X[Depth and latency replay]
    R --> Z[Risk calibration and historical scenarios]
    L --> Z
    E --> H[Research papers and trial tables]
    X --> H
    Z --> H
    P --> I[Numerical, temporal and reporting verifiers]
```

## Researcher interfaces

| Capability | Python entry point | Input and output |
|---|---|---|
| FX data access | `qlab.daily.load_daily`, `as_of` | Verified USD-per-currency observations with event dates and modeled release times |
| Versioned mark queries | `qlab.store.ingest`, `history` | Named transactional batches and an indexed instrument/date-range query at an information cutoff |
| FX hypotheses | `qlab.mean.run` | Dated panel to frozen forecasts, attribution, uncertainty and standalone paper |
| Book and trade analysis | `qlab.micro.run` | Hash-verified date/asset files to causal decisions on clock and event grids, ablations and hypothetical executions |
| Independent accounting | `qlab.backtest.vectorized`, `replay` | Next-observation target units or timestamped marketable orders to dated cash, positions, FIFO gains, fees and equity |
| Risk calibration | `qlab.risk.run`, `qlab.risk_exports.validate_export` | Released observations and session summaries to risk scores, joint shocks and schema-validated risk engine JSON |
| Experiment management | `python -m qlab.registry` | Study ID to protocol, source fingerprints, trial evidence, execution recipe and regeneration comparisons |
| Agent benchmark | `qlab.tasks.prepare`, `observe`, `grade`, `verify_report` | Isolated training observations and a frozen submission to methodology checks and a held-out result |

The FX studies share a data contract. The microstructure study uses its own quote and trade schemas because a vendor-reconstructed price level exposes different information than a daily reference rate. Each experiment chooses a clock, statistical unit and portfolio model appropriate to its question. Dated raw-file partitions keep acquisition incremental. The research registry binds these inputs to independently rerunnable study commands. [Data lineage](daily-data.md) · [Experiment recipes](reproduction.md)

## Inspect observations at a historical cutoff

```sh
python -m qlab.store build work/fx.sqlite
python -m qlab.store query work/fx.sqlite DEXUSEU 2024-12-30 2025-01-03 2025-01-08T13:00:00Z --snapshot frb-h10-fx-2001-2025-v1
```

The compact public FX snapshot is sufficient for the published studies. The SQLite interface supports research that needs many indexed as-of queries or additional releases. Each imported batch records its source identifier and a canonical content hash. A repeated identical import returns the existing snapshot. A revision is a separate row carrying its own information-availability timestamp. Queries return only the latest eligible value per observation. A snapshot name also fixes the ingestion boundary, so a later historical backfill cannot alter an earlier snapshot query. Conflicts at the same asset, event date and release abort the entire batch. The FX archive's original-vintage audit documents the limits of any historical availability assumption. [Vintage evidence](../data/manifests/daily-vintage-audit.json)

## Execution and computational cost

The generic vectorized backtester consumes target units on the previous timestamp. The event ledger consumes ordered quotes and only fills eligible marketable orders. Displayed depth is shared across competing orders at each quote. The tests reconcile cash, cumulative fees, inventory, realized FIFO P&L and unrealized marks between both methods under common assumptions, including transitions through zero. Study-specific execution assumptions are documented in the papers. FX buying rates are benchmark fixings and the crypto replay can observe only the historical book.

The numerical benchmark evaluates four lookbacks across 37,596 FX observations and produces 149,124 valid standardized deviations. Independent, two-pass calculations on each history avoid variance errors when a volatile period gives way to a nearly constant price. Processing bounded batches of windows took 0.034 s at the median, compared with 2.685 s for the direct loop on the recorded host. The two implementations agreed on every measured result. Peak traced allocation was 3.52 MB for the batched calculation and 2.41 MB for the loop. These measurements exclude input loading and model fitting. [Raw timings, profiles and host metadata](../reports/benchmark.json)

## Portfolio boundaries

The C++ High-Performance Trading Simulator is a separate project for exchange mechanics and deterministic matching. This lab runs its empirical experiments with Python accounting and replay. The earlier Market Microstructure ML project motivated receipt-time validation and informed the choice to reserve 2025 for the final book-and-trade study. The Verifiable AI Post-Training platform consumes benchmark JSON or imports the standard-library episode adapter. The Perpetual Futures & Portfolio Risk Engine consumes the validated research calibration. [Research task contract](research-tasks.md) · [Risk engine contract](risk-exports.md)
