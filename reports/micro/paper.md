# Predictive information in Bitstamp order book dynamics

## Abstract

Does recent order book and trade information improve a forecast that already observes the spread and recent midpoint return? We fit models on seven BTC/USD development dates, walk forward across three further dates, then freeze the model for twelve first-of-month dates in 2025. The full logistic model had lower five-second multiclass Brier loss on BTC/USD, with a date-mean reduction of **0.03201** (95% paired date-bootstrap interval [0.00174, 0.06535]). The paired interval lies above zero. The two-sided sign-flip test gave p=0.086, leaving the inference sensitive to how uncertainty is estimated. The same fitted model produced a reduction of **0.02723** on previously unseen ETH/USD (interval [-0.00547, 0.06712]). A long-only replay crossing the observed spread at one basis point per side earned -2.07 bp per dollar bought for BTC/USD and -2.69 bp for ETH/USD. Both instruments had negative net marked P&L.

## Question and prior work

Depth at the bid relative to the ask can indicate short-lived pressure. Executed buy/sell imbalance might contribute additional information after observing that depth, or the spread and recent price change may already contain it. Gould and Bonart investigated queue imbalance and the direction of the next midpoint move in Nasdaq stocks. Cont, Kukanov and Stoikov studied contemporaneous equity price impact of best-quote order-flow imbalance. Our design tests prospective three-way returns on two crypto spot instruments and uses signed *executed* flow. The results are an independent extension across market, horizon and target. [Gould and Bonart](https://arxiv.org/abs/1512.03492) · [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402)

## Observations and design

Tardis.dev provides vendor-reconstructed five-price-level snapshots and separate trades from Bitstamp. Each order book row is a complete displayed state; individual orders, cancellations and queue ranks cannot be identified. Quote and trade events become visible on the collector receipt clock. The clocks represent the historical collector location. Within each feed we check receipt ordering, identity and UTC-day membership. For tied quote timestamps we retain the last state and for repeated trade IDs the first receipt. We require five finite positive, ordered levels and bid strictly below ask. Invalid final states and intervals over 30 seconds start a new segment. Tardis CSV lacks disconnect events, so shorter interruptions may remain. [Bitstamp archive](https://docs.tardis.dev/historical-data-details/bitstamp) · [CSV schemas](https://docs.tardis.dev/downloadable-csv-files/data-types)

All first days of January, April, July and October 2023 and January, March and May 2024 provide BTC training. BTC July, September and November 2024 form expanding validation folds. Development BTC dates overlap earlier published portfolio research. January–December 2025 provide the independently reserved calendar sample at both instruments. Each date contributes four half-hours starting at 00, 06, 12 and 18 UTC. These samples cover two hours of selected days. Venue, day-of-month and intraday selection limit generalization. Session-level provenance, full raw SHA-256 hashes and trial records accompany the study. Aggregate source and usable-window counts follow.

| Asset | Full book rows | Full trades¹ | Window states | Window trades | Invalid book rows² | Receipt ties | Segments |
|---|---|---|---|---|---|---|---|
| BTCUSD | 4236210 | 700567 | 354577 | 57451 | 0 | 160 | 89 |
| ETHUSD | 2938022 | 271836 | 244264 | 23240 | 0 | 16 | 48 |

¹ Unique trade IDs after deduplication. ² Counts from the full daily files, after resolving ties. Coverage records separately list duplicate trades and unknown sides.

At a decision time $t$, the midpoint is $(a+b)/2$, and the relative spread is $10^4(a-b)/m$ bp. The baseline sees this spread and the trailing ten-second log midpoint return in bp. The book family adds top-level and five-level size imbalances $(B-A)/(B+A)$, the quantity-weighted microprice displacement in bp (half the relative spread times top imbalance), and log one plus five-level USD depth. The flow family includes log one plus trailing ten-second USD trade notional and signed taker notional divided by total notional. Unknown aggressors contribute zero signed notional; an empty window has flow zero. Equal-time trades are excluded to avoid ambiguous cross-feed ordering. The three outcome classes are down, unchanged and up. Clock targets compare the latest valid midpoint as of the decision with that as of the horizon. Event targets advance distinct quote receipt timestamps. Every feature has a complete trailing window; every scored label stays within one segment.

Logistic regressions use training-only standardization, L2 regularization (C=1) and at most 300 iterations. The histogram gradient booster uses 60 iterations, learning rate 0.08, 15 leaves and at least 50 training observations per leaf. Baselines assign the training prior, predict no change, or assign directional probabilities from signed microprice displacement (top imbalance outside ±0.30). No model or threshold selection uses the final dates. Entire training, validation and test dates are disjoint, eliminating overlapping label intervals across folds. Overlapping examples remain dependent within dates.

## Predictive evidence

The primary statistic averages the baseline's Brier loss minus full logistic loss over the twelve BTC dates with equal date weights. Three-class Brier is the sum of squared probability errors over classes; lower is better. The 95% percentile interval uses 4,999 resamples of whole paired dates, seed 751. The exact sign-flip comparison under symmetric exchangeable date differences gives two-sided p=0.08643; 8 of 12 BTC dates favor the full model. With twelve first-of-month clusters, persistent cross-month regimes can impair both calculations. Asset transfer is evaluated separately on the same calendar, so the two results share market exposures. A single registered BTC comparison is confirmatory. All other horizons, models, assets, ablations, calibration and execution comparisons are descriptive and receive no discovery claims.

![Date-level held-out improvement in Brier score](brier.png)

**Post-registration dependence check.** Adjacent monthly observations may share market conditions. The table averages the same paired date differences within each calendar quarter. Both instruments improved chiefly in the second half of 2025. Flipping entire quarters together within each instrument gives a two-sided p of 0.500 on BTC and 0.500 on ETH. Each calculation has only four blocks and assumes independently reversible quarter differences under the null. It has low resolution and leaves dependence across quarters unresolved.

| Calendar quarter | BTC Brier reduction | ETH Brier reduction |
|---|---|---|
| 2025Q1 | -0.0032 | -0.0101 |
| 2025Q2 | -0.0006 | -0.0179 |
| 2025Q3 | 0.0518 | 0.0464 |
| 2025Q4 | 0.0800 | 0.0905 |

Forecast scores condition on an observed segment covering the entire label horizon. A gap can therefore remove examples near its start. Execution uses all eligible signal rows, including rows without a scoreable label, and stops each segment at its final observed snapshot.

**BTC walk-forward validation, five-second clock horizon**

| Validation date | boost_full | linear_full | linear_history_spread |
|---|---|---|---|
| 2024-07-01 | 0.6438 | 0.8299 | 0.8059 |
| 2024-09-01 | 0.5296 | 0.4976 | 0.5173 |
| 2024-11-01 | 0.5890 | 0.5311 | 0.5512 |

**Held-out model and feature comparisons, five-second clock horizon**

| Asset | Model | Brier | Balanced accuracy | Mean P(up) | Observed up rate |
|---|---|---|---|---|---|
| BTCUSD | boost_full | 0.5935 | 0.4216 | 0.1918 | 0.2570 |
| BTCUSD | fixed_no_change | 1.0266 | 0.3333 | 0.0000 | 0.2570 |
| BTCUSD | imbalance_microprice_rule | 0.6930 | 0.4250 | 0.3107 | 0.2570 |
| BTCUSD | linear_full | 0.6082 | 0.3757 | 0.2068 | 0.2570 |
| BTCUSD | linear_history_book | 0.6367 | 0.3522 | 0.1861 | 0.2570 |
| BTCUSD | linear_history_flow | 0.6119 | 0.3676 | 0.2119 | 0.2570 |
| BTCUSD | linear_history_spread | 0.6402 | 0.3496 | 0.1886 | 0.2570 |
| BTCUSD | training_class_prior | 0.6330 | 0.3333 | 0.2855 | 0.2570 |
| ETHUSD | boost_full | 0.6837 | 0.3986 | 0.3556 | 0.3673 |
| ETHUSD | fixed_no_change | 1.4986 | 0.3333 | 0.0000 | 0.3673 |
| ETHUSD | imbalance_microprice_rule | 0.7033 | 0.3819 | 0.3467 | 0.3673 |
| ETHUSD | linear_full | 0.7269 | 0.3960 | 0.2937 | 0.3673 |
| ETHUSD | linear_history_book | 0.7346 | 0.3948 | 0.2921 | 0.3673 |
| ETHUSD | linear_history_flow | 0.7480 | 0.3906 | 0.2648 | 0.3673 |
| ETHUSD | linear_history_spread | 0.7542 | 0.3877 | 0.2647 | 0.3673 |
| ETHUSD | training_class_prior | 0.7223 | 0.3333 | 0.2855 | 0.3673 |

BTC's five-second Brier reduction from adding flow to history and spread was 0.0283; adding only book features gave 0.0035. The relative contributions reversed on ETH. The BTC-trained full linear model on ETH still had higher loss than the unconditional BTC training prior. These comparisons qualify the apparent transfer gain over the selected baseline.

Each date receives equal weight. Balanced accuracy averages recalls of classes observed on the date. The up probabilities and outcomes show aggregate marginal calibration, which does not establish conditional calibration. The no-change baseline makes hard predictions. Its clipped log losses and all date-level results are in the trial registry. The model pairs isolate the incremental value of book and executed-flow families conditional on history and spread. These observational comparisons do not identify a causal supply or demand shock.

**Horizon and sampling sensitivity**

| Asset | Clock | Horizon | boost_full | linear_full | linear_history_spread |
|---|---|---|---|---|---|
| BTCUSD | clock | 5 | 0.5935 | 0.6082 | 0.6402 |
| BTCUSD | clock | 20 | 0.6444 | 0.6535 | 0.6784 |
| BTCUSD | event | 5 | 0.4594 | 0.4845 | 0.4956 |
| BTCUSD | event | 20 | 0.6493 | 0.6191 | 0.6405 |
| ETHUSD | clock | 5 | 0.6837 | 0.7269 | 0.7542 |
| ETHUSD | clock | 20 | 0.5994 | 0.6403 | 0.6508 |
| ETHUSD | event | 5 | 0.6480 | 0.6212 | 0.6346 |
| ETHUSD | event | 20 | 0.6936 | 0.6494 | 0.6587 |

Clock decisions are every five seconds aligned to UTC; event decisions are every fifth distinct snapshot within each segment. Horizons are seconds or quote updates accordingly. A fixed event horizon can elapse faster in a busy market. Boosting scored better than the full linear model for both instruments at both clock horizons, yet scored worse for both at twenty quote updates. The observed advantage of nonlinear modeling depended on how the target was defined.

**Spread conditioning**

| Asset | Spread vs BTC training median | linear_full | linear_history_spread |
|---|---|---|---|
| BTCUSD | narrow | 0.6073 | 0.6393 |
| BTCUSD | wide | 0.6343 | 0.6772 |
| ETHUSD | narrow | 0.7791 | 0.8111 |
| ETHUSD | wide | 0.6215 | 0.6371 |

## From predictions to executions

The fixed BTC-trained logistic model opens one long spot position at a time when P(up) minus P(down) exceeds 0.10. At the first observed quote strictly after decision plus latency it crosses the ask. It attempts to exit after five seconds plus latency on later bid observations. Filled amounts are capped at displayed touch depth at each event. Remaining exit quantity attempts successive bids. The order budget includes entry fees. P&L sums marked dollar gains less both sides' fees. Terminal unresolved inventory is marked to the final observed bid; this is an estimate and an actual liquidation could cost more. Segments reset exposure. The table counts such open marks separately. Slippage adds one adverse bp to each side in its named scenario. Fees are sensitivities and do not certify historical account tiers. The replay uses hypothetical fills against recorded liquidity, without a counterfactual market response. Reappearing displayed size may include persistent orders. It is particularly optimistic for large clips. This experiment assumes separately funded orders within segments and reports net bp per dollar bought, without annualization.

| Asset | Scenario | Entries | Partial entries | Open marks | Fees ($) | Marked net ($) | Net bp / bought |
|---|---|---|---|---|---|---|---|
| BTCUSD | extra_slippage | 2880 | 801 | 5 | 469.05 | -953.33 | -4.06 |
| BTCUSD | five_bp | 2880 | 837 | 5 | 2322.39 | -2339.54 | -10.06 |
| BTCUSD | large_depth_limited | 2879 | 2814 | 5 | 9286.46 | -10109.20 | -2.18 |
| BTCUSD | latency_1s | 2874 | 734 | 5 | 477.85 | -505.78 | -2.11 |
| BTCUSD | latency_250ms | 2880 | 801 | 5 | 469.09 | -484.32 | -2.06 |
| BTCUSD | one_bp | 2880 | 837 | 5 | 464.64 | -481.80 | -2.07 |
| BTCUSD | touch_zero_fee | 2880 | 837 | 5 | 0.00 | -17.16 | -0.07 |
| ETHUSD | extra_slippage | 4014 | 1060 | 14 | 632.54 | -1489.10 | -4.70 |
| ETHUSD | five_bp | 4015 | 1114 | 14 | 3125.19 | -3341.78 | -10.68 |
| ETHUSD | large_depth_limited | 4012 | 4008 | 14 | 6149.30 | -8850.49 | -2.88 |
| ETHUSD | latency_1s | 4010 | 925 | 14 | 655.71 | -902.49 | -2.75 |
| ETHUSD | latency_250ms | 4014 | 1060 | 14 | 632.59 | -856.64 | -2.70 |
| ETHUSD | one_bp | 4015 | 1115 | 14 | 625.27 | -841.94 | -2.69 |
| ETHUSD | touch_zero_fee | 4015 | 1115 | 14 | 0.00 | -216.69 | -0.69 |

The touch control uses no fee, nominal $1,000 and zero extra delay. The one- and five-bp scenarios vary fees only. The 250 ms and one-second variants use one bp per side, the $100,000 variant uses 250 ms and one bp, and extra slippage uses the $1,000, 250 ms case. Even the zero-fee scenario lost money for both instruments. At the larger size almost every requested entry was depth-limited. These outcomes give no sampled evidence of an implementable edge under the registered decision rule. A financing, inventory and queue-level execution model would need participant-specific data. Fitted models remain in process memory; raw market files remain local. This study's trading outcome is hypothetical.

As a post-registration timing sensitivity, we repeated the $1,000 one-bp case requiring each fill's snapshot to have both a receipt time and a source time strictly later than the order's eligibility cutoff. A quote can arrive after a decision even when the exchange generated it earlier. The recorded source time is an exchange timestamp where available, with receipt time as the vendor fallback. Comparing these clocks assumes a common UTC reference and does not measure participant latency or actual exchange arrival. With this filter the marked outcomes were -2.06 bp per dollar bought on BTC and -2.68 bp on ETH, versus -2.07 and -2.69 bp on the registered receipt clock. Per-date totals are in [the study summary](summary.json). [Vendor timestamp definitions](https://docs.tardis.dev/downloadable-csv-files/data-types)

## Reproduction

From the repository root, run `python -m qlab.micro fetch` and `python -m qlab.micro run`. The first command verifies 68 source objects against [the source lock](../../configs/micro-sources.json). The second writes this paper, its figure, coverage, per-date trial scores, spread strata and execution aggregates. The fixed [protocol](../../configs/micro.json) precedes final evaluation in Git. Full market data, event-level predictions and fitted model weights stay outside the repository. The source provider's terms govern downloads and reuse. [Tardis terms](https://docs.tardis.dev/legal/terms-of-service)
