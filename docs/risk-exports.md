# Consuming the empirical risk exports

Run `python -m qlab.risk` from the checkout after acquiring the frozen daily inputs and running `python -m qlab.risk_data` to acquire the eight SHA-256-pinned Bitstamp samples. Both commands accept a cache override (`--cache` for acquisition and `--quote-cache` for analysis). Historical quote files are local-only. The vendor permits own internal research and qualifying non-reconstructible aggregates under clauses 9.1–9.5. [Tardis terms](https://docs.tardis.dev/legal/terms-of-service) The CLI accepts `--config` and `--out`. Its default output contains the generated paper, figure, full score table and a self-describing JSON artifact with schema version 1.0.0. An optional `--quotes PATH` accepts alternate top-of-book rows in a CSV with columns `date, asset, bid, ask, bid_size`. Supply a separate output directory for alternate experiments.

## P6 interface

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

A risk engine can multiply a historical joint return vector by signed USD positions to obtain an unlevered one-interval spot shock in USD. For a sustained episode use the documented rebalancing assumptions. Positive VaR and ES here denote loss; a negative stress shock denotes a price decline. Input quantities that refer to an exchange contract retain the original contract units. FX estimates have a single sampled-mark horizon; maturity, leverage, funding, concentration and collateral liquidation policy require downstream choices. Held-out calibration intervals summarize later forecast errors and are ex-post diagnostics. Never use these diagnostics or later stress realizations as information for the dated forecast.
