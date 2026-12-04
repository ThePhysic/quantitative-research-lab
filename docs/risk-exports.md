# Consuming the empirical risk exports

Run `python -m qlab.risk` from a checkout to reproduce the FX and liquidity study offline. The CLI verifies the bundled daily panel and the [eight-session liquidity summary](../data/snapshots/risk-btcusd-liquidity-v1.json). Each row aggregates an entire UTC day for one condition on Bitstamp BTC/USD. The [profile manifest](../configs/risk-profiles.json) pins these summaries. The snapshot contains event counts and distribution summaries. Tardis permits appropriately aggregated derived data under clauses 9.3 and 9.5. Raw files stay in local storage. The Bitstamp material is restricted to its permitted research use and is excluded from foundation-model training exports. [Tardis terms](https://docs.tardis.dev/legal/terms-of-service)

To independently acquire all eight source archives and reconstruct the profile table and reports:

```sh
python -m qlab.risk_data --cache data/raw/risk --profiles-out artifacts/risk-profile-check.json
python -m qlab.risk --quote-cache data/raw/risk --out artifacts/risk-from-raw
```

The first command verifies the source checksums and confirms the reconstructed summaries match the pinned profile digest. The second regenerates the paper, figure, score table, and version 1.0.0 calibration. The CLI accepts `--config`, `--out`, and `--profiles` for a copy of the frozen summary. For a separate experiment, `--quotes PATH` accepts alternate top-of-book rows in a CSV with columns `date, asset, bid, ask, bid_size`. Supply a separate output directory when using different inputs.

## Portfolio risk engine interface

Load the research calibration with ordinary JSON and run the validator before applying an independent risk policy.

```python
import json
from pathlib import Path
from qlab.risk_exports import validate_export

calibration = json.loads(Path("reports/risk/p6-v1.json").read_text(encoding="utf-8"))
validate_export(calibration)
asset = calibration["asset_order"][0]
daily_tail_loss = calibration["profiles"][asset]["es_loss_fraction"]
```

| Field | Meaning |
|---|---|
| `asset_order` | Asset identifiers along both axes of every matrix |
| `forecast_origin_utc`, `last_publication_used_utc` | Decision boundary and latest modeled availability included in calibration |
| `forecast_mark_date` | End date of the forecast interval |
| `profiles` | Conditional standard deviation and upper-tail VaR and ES in fractions of long USD exposure; block-bootstrap held-out exception-rate interval |
| `dependence` | Sample covariance (squared simple-return units) and Pearson correlation of the 250 most recent joint returns available at the origin |
| `stress_scenarios` | Historical windows, compounded returns, signed peak-to-trough drawdowns, dependence, rolling background correlations over matched lengths, and simultaneous worst-basket-day simple returns |
| `liquidity` | Instrument/date/condition profiles with relative spread in basis points, bid capacity in native quantity, and an unpriced fraction on a specified hypothetical sale |
| `provenance` | SHA-256 fingerprints of the normalized FX observations, session liquidity summaries and frozen study configuration |

The validator checks the forecast chronology, held-out exception counts, matrix symmetry and positive semidefiniteness. It reconciles the correlation matrix with the sample covariance, the equal-weight shock with its component returns, and each liquidity summary with the underlying session counts and equal-date averages. Descriptive background windows end by the configured evaluation cutoff. Alternate configurations or panels are identified as exploratory in the generated report.

The v1 contract requires a study identifier, USD denomination, one joint observed mark interval, a signed long-spot loss convention, and the stated basket and funding assumptions. Liquidity measurements use each instrument’s native displayed bid quantity and crossing costs in basis points versus midpoint. Each session’s hypothetical sale equals its all-quotes median bid quantity. When a caller reuses the registered identifier with different inputs, the export appends an exploratory suffix derived from the input fingerprints. A custom panel comparison reports its own fingerprint and requires matching held-out intervals.

A risk engine can multiply a historical joint return vector by signed USD positions to obtain an unlevered one-interval spot shock in USD. For a sustained episode use the documented rebalancing assumptions. Positive VaR and ES here denote loss; a negative stress shock denotes a price decline. Input quantities that refer to an exchange contract retain the original contract units. FX estimates have a single sampled-mark horizon; maturity, leverage, funding, concentration and collateral liquidation policy require downstream choices. Held-out calibration intervals summarize later forecast errors and are ex-post diagnostics. Never use these diagnostics or later stress realizations as information for the dated forecast.
