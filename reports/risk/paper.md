# Empirical market risk under changing volatility and liquidity

## Abstract

We tested whether a fixed-decay variance forecast tracks the next observed USD spot return of six currencies more closely than a pre-2015 unconditional estimate. Across 1,499 held-out joint dates, the adaptive-minus-static QLIKE difference was -0.1397, with a 95% block-bootstrap interval of [-0.2169, -0.0520]. The preregistered comparison supports a reduction in average variance forecast loss. The test evaluates forecast accuracy in this sample. Tail calibration, correlated losses and the separately observed liquidity sample address different risk questions.

## Observations and hypotheses

The six Federal Reserve H.10 reference series cover EUR, GBP, AUD, CAD, JPY and CHF against USD. Each price measures USD per foreign unit. We retained joint mark dates, inverted USD-base quotes, and computed simple returns between consecutive common endpoints. Returns span variable wall-clock intervals across weekends and market closures. These are current-vintage reference observations with modeled publication times. Revisions and intraday dissemination are unresolved. [Federal Reserve H.10 methodology](https://www.federalreserve.gov/releases/h10/about.htm)

The equal-weight basket assumes constant beginning weights on each interval and ignores financing and trading costs.

An unconditional variance assigns the same estimate to histories with very different recent shocks. Our directional hypothesis was that the specified EWMA forecast would reduce subsequent squared-return QLIKE relative to a static baseline. The research contribution is a reproducible test with explicit publication delays, paired date-level inference, separately scored risk estimates, and reusable scenarios. EWMA and filtered historical simulation are established estimators.

## Forecast and scoring methods

For an interval beginning on a joint mark date, use only observations released strictly before 00:00 UTC that day. Build six individual forecasts and a seventh for the basket. The fixed baseline estimates its second moment and empirical tail from returns available through 2014-12-31. Adaptive second moments use a 60-observation average for initialization, then update as h = 0.94 × previous h + 0.06 × latest squared return. Assume negligible conditional mean. The fixed design was evaluated from 2015-01-01 until the frozen evaluation beginning 2020-01-01 and ending 2025-12-31. Adaptive estimators roll forward using subsequently published observations.

For a variance forecast h and subsequently observed return r, loss equals log(h) + r²/h. Squared returns are noisy proxies for conditional second moments. The reported paired difference is invariant to the additive constant in this score. We first average across the six currency series per date, then resample contiguous blocks of 20 joint dates. This preserves contemporaneous dependence in a shared USD numeraire. The interval assumes that the historical distribution of these blocks approximates the uncertainty of interest. A permanent structural break could invalidate that approximation. The validation-period mean difference was -0.1443. Sensitivity intervals for blocks of 10 and 40 on the final period are [-0.2079, -0.0556] and [-0.2256, -0.0477]. [Patton (2011)](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)

Define loss as the negative simple return. Filter historical losses by their own ex-ante standard deviations, estimate the 97.5% empirical quantile and the mean worst 2.5% probability mass, and rescale both by the current forecast volatility. Tail integration allocates fractional mass at the quantile when necessary. Compare the fixed baseline and two fixed filtered-history lengths. The shorter history supplies 6.25 observations of tail probability mass. The longer one supplies 12.50. 

## Original release sensitivity

An independent check covered 9,396 weekday/currency cells in 2020–2025. The archived releases and current-vintage panel agreed on 8,993 observed rates and 402 missing cells. The August 5, 2022 JPY quote was 135.3200 in the dated release and 135.3300 in the current vintage. Three January 2020 pages carry a January 30 revision date for separate dollar indexes. Our post-evaluation sensitivity delays their entire observation batches until January 31 at noon UTC and substitutes the archived JPY quote. The fixed estimators and split give an adaptive-minus-static QLIKE of -0.14020 [-0.21755, -0.05268], compared with -0.13968 [-0.21689, -0.05205] in the registered run. Basket filtered-500 exceptions were 41 versus 42. The comparison reuses the final data and brackets a timing ambiguity. Unsampled development history retains its current vintage and modeled availability. [Dated release audit](../../docs/daily-data.md#dated-release-audit)

## Held-out basket risk

| Model | Exceptions / intervals | Rate | Rate after an exception | Observed loss on exceptions | Forecast ES on exceptions | Mean quantile loss (bp) |
|---|---:|---:|---:|---:|---:|---:|
| Filtered 250 | 44/1499 | 2.94% | 11.36% | 0.97% | 0.92% | 3.003 |
| Filtered 500 | 42/1499 | 2.80% | 11.90% | 1.00% | 0.98% | 2.965 |
| Fixed | 24/1499 | 1.60% | 8.33% | 1.29% | 1.30% | 2.936 |

The nominal exception rate is 2.5%. The 500-interval filtered model breached on 42 dates and the static model breached on 24. Their average quantile losses were 2.965 and 2.936 bp, respectively. The variance comparison and the tail scores answer distinct questions. The conditional rate uses consecutive basket observations within the held-out period and asks whether breaches cluster. Quantile loss penalizes magnitude and direction of quantile errors. Differences between the average exception loss and ES on those dates are diagnostics conditional on each model's exception set; they cannot by themselves establish joint calibration of VaR and ES. All cross-model and asset-specific tail comparisons are descriptive. [Christoffersen (1998)](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf) · [Fissler and Ziegel (2016)](https://doi.org/10.1214/16-AOS1439)

![Basket losses, forecast quantiles, and rolling exception rates](basket.png)

## Dependence and preselected stress windows

| Window | Intervals | Basket cumulative change | Basket max drawdown | Mean pairwise correlation | Ordinary-window median [10th, 90th pct.] | Worst basket interval end |
|---|---:|---:|---:|---:|---:|---|
| global financial crisis | 61 | -10.50% | -13.77% | 0.25 | 0.46 [0.28, 0.63] | 2008-10-06 |
| pandemic dislocation | 44 | -0.61% | -8.67% | 0.62 | 0.47 [0.28, 0.64] | 2020-03-12 |
| uk fiscal event | 18 | -3.81% | -3.81% | 0.53 | 0.46 [0.24, 0.68] | 2022-09-26 |

Scenarios retain the joint six-asset return vector on each window's worst basket date. Window boundaries apply to interval end dates, so the first included return begins at the preceding mark. Daily-rebalanced compounding differs from buy-and-hold cumulative change. Short windows give noisy correlations. Their selection reflects known historical events and provides a retrospective stress comparison. For context, we compute mean pairwise correlation for rolling windows of the same length that touch none of the three named episodes. Their median and 10th and 90th percentiles describe the distribution across overlapping windows. These background windows may include other historically stressed dates. The correlation and covariance matrices at the terminal forecast origin accompany the scenarios.

## Displayed liquidity under an immediate sale

The separate liquidity sample covers all 1,116,569 vendor-reconstructed book updates on Bitstamp BTC/USD on January 1 and July 1 of 2021 through 2024. The top-level validity checks excluded 0 rows. The archive groups rows by UTC receipt date. Price is USD per BTC and bid quantity is BTC. Sessions sample eight dates with sparse seasonal coverage. [Source metadata and checksums](../../configs/risk-quotes.json) · [Provider schema](https://docs.tardis.dev/downloadable-csv-files/data-types)

For each instrument/date, set a hypothetical sale to that session's median displayed best-bid quantity. At each snapshot, permit at most the observed top-level bid quantity and leave the residual unpriced. Conditional on a fully or partly eligible sale, the quoted cost per eligible unit is half the relative spread in basis points. Compare all snapshots with the bottom decile of bid capacity, including ties. Quiet and active states split at the session median of the prior five completed one-minute squared midpoint log returns summed together. Empty minutes invalidate the five-return measure. Average metrics within each date first and then weight dates equally.

| Instrument | Condition | Dates | Quote states | Bid crossing (bp) | Unpriced fraction of order |
|---|---|---:|---:|---:|---:|
| bitstamp:BTCUSD | active | 8 | 594,680 | 1.693 | 31.0% |
| bitstamp:BTCUSD | all | 8 | 1,116,569 | 1.574 | 29.9% |
| bitstamp:BTCUSD | quiet | 8 | 516,691 | 1.437 | 28.7% |
| bitstamp:BTCUSD | shallow | 8 | 115,156 | 1.390 | 97.2% |

The unpriced fraction measures a capacity shortfall at the best bid. The hypothetical shock and decile are retrospective. A larger unpriced share under the shallow-depth definition is mechanical. Quiet versus active profiles quantify the extent to which even recently calm prices can coincide with limited displayed liquidity. Spread changes across those same states provide a separate empirical observation. Public displayed quotes omit hidden liquidity, cancellations after observation, queue interactions and the impact of an actual order. The quote profiles apply only to the sampled venue and instrument; applying these costs to the FX basket would require a separate dataset and calibration.

## Dated risk calibration

At forecast origin 2025-12-30T00:00:00Z, the latest modeled publication used was 2025-12-23T12:00:00Z. The table reports estimated spot risk for the mark interval ending 2025-12-31.

| Instrument | Conditional sigma | 97.5% VaR loss | 97.5% ES loss |
|---|---:|---:|---:|
| DEXUSEU | 0.303% | 0.685% | 0.936% |
| DEXUSUK | 0.376% | 0.821% | 1.096% |
| DEXUSAL | 0.368% | 0.722% | 1.101% |
| DEXCAUS | 0.254% | 0.491% | 0.656% |
| DEXJPUS | 0.529% | 1.217% | 1.429% |
| DEXSZUS | 0.406% | 0.746% | 0.993% |

The [P6 calibration](p6-v1.json) includes these estimates, risk-unit definitions, calibration uncertainty, liquidity profiles and dependence matrices. P6 can use the stress vectors and evaluate parameter changes under its own policy. Tail estimates leave positive probability of losses beyond VaR, and exceptionally sparse tails or structural changes can defeat even a well-calibrated historical model.

## Reproduction and scope

Run `python -m qlab.risk` to reproduce the analysis offline. To independently reconstruct the liquidity summaries from raw quote archives, run `python -m qlab.risk_data` followed by `python -m qlab.risk --quote-cache data/raw/risk --out artifacts/risk-from-raw`. The [frozen design](../../docs/risk-protocol.md), [full score table](scores.json) and [P6 contract](../../docs/risk-exports.md) describe the inputs, signed-loss convention and full set of trials. Results depend on common market dates, selected major currencies, reference marks and availability assumptions. The quoted risk excludes interest differentials, counterparty risk and derivatives basis.
