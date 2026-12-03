"""Generate the research paper from aggregate statistical and economic outputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def table(frame, names, digits=4):
    rows = ["| " + " | ".join(names) + " |", "|" + "|".join(["---"]*len(names))+"|"]
    for row in frame.itertuples(index=False,name=None):
        vals = [f"{v:.{digits}f}" if isinstance(v,(float,np.floating)) else str(v) for v in row]
        rows.append("| "+" | ".join(vals)+" |")
    return "\n".join(rows)


def paper(output, results, trades, quality, regimes, summary):
    comparisons = summary["comparisons"]
    primary = comparisons["BTCUSD"]
    transfer = comparisons["ETHUSD"]
    test = results.query("phase == 'test'")
    clock = test.loc[(test["mode"] == "clock") & (test.horizon == 5)]
    means = clock.groupby(["asset","model"])[["brier","balanced_accuracy","up_probability","up_frequency"]].mean()
    label = "lower" if primary["effect"] > 0 else "higher"
    inference = ("The paired interval lies above zero." if primary["ci"][0] > 0 else
                 "The paired interval lies below zero." if primary["ci"][1] < 0 else
                 "The paired interval includes zero.")
    agg = trades.groupby(["asset","scenario"])[["pnl_usd","bought_usd","fees_usd","entries","depth_limited_entries",
                                                "terminal_positions"]].sum().reset_index()
    agg["net_bp"] = 10000 * agg.pnl_usd / agg.bought_usd.replace(0,np.nan)
    q = quality.groupby("asset")[["full_book_rows","full_trades","sampled_states","sampled_trades",
                                  "invalid_states","tied_receipts","segments"]].sum().reset_index()
    val = results.query("phase == 'validation' and horizon == 5 and model in ['linear_history_spread','linear_full','boost_full']")
    val = val.loc[val["mode"] == "clock"].pivot(index="date",columns="model",values="brier").reset_index()
    grid = test[test.model.isin(["linear_full","linear_history_spread","boost_full"])].pivot_table(
        index=["asset","mode","horizon"],columns="model",values="brier",aggfunc="mean").reset_index()
    regime = regimes.query("phase == 'test'").pivot_table(index=["asset","regime"],
        columns="model",values="brier",aggfunc="mean").reset_index()
    by_day = clock.pivot(index="date",columns=["asset","model"],values="brier")
    fig,ax = plt.subplots(figsize=(8.4,3.5),layout="constrained")
    for asset in comparisons:
        delta = by_day[(asset,"linear_history_spread")] - by_day[(asset,"linear_full")]
        ax.plot(range(len(delta)),delta,label=asset,marker="o",ms=3)
    ax.axhline(0,color="0.35",lw=.8)
    ax.set_xticks(range(len(by_day)),[d[5:7] for d in by_day.index])
    ax.set_xlabel("First UTC date of month, 2025")
    ax.set_ylabel("Brier reduction")
    ax.legend()
    ax.set_title("Does the book and trade-flow model improve the five-second forecast?")
    fig.savefig(output/"brier.png",dpi=150,metadata={"Software":"Quantitative Research Lab"})
    plt.close(fig)
    baseline = agg[agg.scenario == "one_bp"].set_index("asset")
    quarter_note = ""
    if all("exploratory_quarter_means" in item for item in comparisons.values()):
        quarters = pd.DataFrame({asset: item["exploratory_quarter_means"]
                                 for asset, item in comparisons.items()})
        quarter_note = f"""**Post-registration dependence check.** Adjacent monthly observations may share market conditions. The table averages the same paired date differences within each calendar quarter. Both instruments improved chiefly in the second half of 2025. Flipping entire quarters together within each instrument gives a two-sided p of {primary['exploratory_quarter_sign_flip_p']:.3f} on BTC and {transfer['exploratory_quarter_sign_flip_p']:.3f} on ETH. Each calculation has only four blocks and assumes independently reversible quarter differences under the null. It has low resolution and leaves dependence across quarters unresolved.

{table(quarters.reset_index(),["Calendar quarter", "BTC Brier reduction", "ETH Brier reduction"])}

"""
    timing_note = ""
    if "exploratory_both_clock_one_bp" in summary:
        both = pd.DataFrame(summary["exploratory_both_clock_one_bp"]).groupby("asset").sum(numeric_only=True)
        both_bp = 10000 * both.pnl_usd / both.bought_usd.replace(0, np.nan)
        timing_note = f"""As a post-registration timing sensitivity, we repeated the $1,000 one-bp case requiring each fill's snapshot to have both a receipt time and a source time strictly later than the order's eligibility cutoff. A quote can arrive after a decision even when the exchange generated it earlier. The recorded source time is an exchange timestamp where available, with receipt time as the vendor fallback. Comparing these clocks assumes a common UTC reference and does not measure participant latency or actual exchange arrival. With this filter the marked outcomes were {both_bp['BTCUSD']:.2f} bp per dollar bought on BTC and {both_bp['ETHUSD']:.2f} bp on ETH, versus {baseline.loc['BTCUSD','net_bp']:.2f} and {baseline.loc['ETHUSD','net_bp']:.2f} bp on the registered receipt clock. Per-date totals are in [the study summary](summary.json). [Vendor timestamp definitions](https://docs.tardis.dev/downloadable-csv-files/data-types)

"""
    note = ("Both instruments had negative net marked P&L." if (baseline.pnl_usd < 0).all() else
            "Outcomes differ by instrument; the table shows each realized scenario.")
    text = f"""# Predictive information in Bitstamp order book dynamics

## Abstract

Does recent order book and trade information improve a forecast that already observes the spread and recent midpoint return? We fit models on seven BTC/USD development dates, walk forward across three further dates, then freeze the model for twelve first-of-month dates in 2025. The full logistic model had {label} five-second multiclass Brier loss on BTC/USD, with a date-mean reduction of **{primary['effect']:.5f}** (95% paired date-bootstrap interval [{primary['ci'][0]:.5f}, {primary['ci'][1]:.5f}]). {inference} The two-sided sign-flip test gave p={primary['sign_flip_p']:.3f}, leaving the inference sensitive to how uncertainty is estimated. The same fitted model produced a reduction of **{transfer['effect']:.5f}** on previously unseen ETH/USD (interval [{transfer['ci'][0]:.5f}, {transfer['ci'][1]:.5f}]). A long-only replay crossing the observed spread at one basis point per side earned {baseline.loc['BTCUSD','net_bp']:.2f} bp per dollar bought for BTC/USD and {baseline.loc['ETHUSD','net_bp']:.2f} bp for ETH/USD. {note}

## Question and prior work

Depth at the bid relative to the ask can indicate short-lived pressure. Executed buy/sell imbalance might contribute additional information after observing that depth, or the spread and recent price change may already contain it. Gould and Bonart investigated queue imbalance and the direction of the next midpoint move in Nasdaq stocks. Cont, Kukanov and Stoikov studied contemporaneous equity price impact of best-quote order-flow imbalance. Our design tests prospective three-way returns on two crypto spot instruments and uses signed *executed* flow. The results are an independent extension across market, horizon and target. [Gould and Bonart](https://arxiv.org/abs/1512.03492) · [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402)

## Observations and design

Tardis.dev provides vendor-reconstructed five-price-level snapshots and separate trades from Bitstamp. Each order book row is a complete displayed state; individual orders, cancellations and queue ranks cannot be identified. Quote and trade events become visible on the collector receipt clock. The clocks represent the historical collector location. Within each feed we check receipt ordering, identity and UTC-day membership. For tied quote timestamps we retain the last state and for repeated trade IDs the first receipt. We require five finite positive, ordered levels and bid strictly below ask. Invalid final states and intervals over 30 seconds start a new segment. Tardis CSV lacks disconnect events, so shorter interruptions may remain. [Bitstamp archive](https://docs.tardis.dev/historical-data-details/bitstamp) · [CSV schemas](https://docs.tardis.dev/downloadable-csv-files/data-types)

All first days of January, April, July and October 2023 and January, March and May 2024 provide BTC training. BTC July, September and November 2024 form expanding validation folds. Development BTC dates overlap earlier published portfolio research. January–December 2025 provide the independently reserved calendar sample at both instruments. Each date contributes four half-hours starting at 00, 06, 12 and 18 UTC. These samples cover two hours of selected days. Venue, day-of-month and intraday selection limit generalization. Session-level provenance, full raw SHA-256 hashes and trial records accompany the study. Aggregate source and usable-window counts follow.

{table(q,["Asset","Full book rows","Full trades¹","Window states","Window trades","Invalid book rows²","Receipt ties","Segments"])}

¹ Unique trade IDs after deduplication. ² Counts from the full daily files, after resolving ties. Coverage records separately list duplicate trades and unknown sides.

At a decision time $t$, the midpoint is $(a+b)/2$, and the relative spread is $10^4(a-b)/m$ bp. The baseline sees this spread and the trailing ten-second log midpoint return in bp. The book family adds top-level and five-level size imbalances $(B-A)/(B+A)$, the quantity-weighted microprice displacement in bp (half the relative spread times top imbalance), and log one plus five-level USD depth. The flow family includes log one plus trailing ten-second USD trade notional and signed taker notional divided by total notional. Unknown aggressors contribute zero signed notional; an empty window has flow zero. Equal-time trades are excluded to avoid ambiguous cross-feed ordering. The three outcome classes are down, unchanged and up. Clock targets compare the latest valid midpoint as of the decision with that as of the horizon. Event targets advance distinct quote receipt timestamps. Every feature has a complete trailing window; every scored label stays within one segment.

Logistic regressions use training-only standardization, L2 regularization (C=1) and at most 300 iterations. The histogram gradient booster uses 60 iterations, learning rate 0.08, 15 leaves and at least 50 training observations per leaf. Baselines assign the training prior, predict no change, or assign directional probabilities from signed microprice displacement (top imbalance outside ±0.30). No model or threshold selection uses the final dates. Entire training, validation and test dates are disjoint, eliminating overlapping label intervals across folds. Overlapping examples remain dependent within dates.

## Predictive evidence

The primary statistic averages the baseline's Brier loss minus full logistic loss over the twelve BTC dates with equal date weights. Three-class Brier is the sum of squared probability errors over classes; lower is better. The 95% percentile interval uses 4,999 resamples of whole paired dates, seed 751. The exact sign-flip comparison under symmetric exchangeable date differences gives two-sided p={primary['sign_flip_p']:.5f}; {primary['positive_dates']} of {primary['dates']} BTC dates favor the full model. With twelve first-of-month clusters, persistent cross-month regimes can impair both calculations. Asset transfer is evaluated separately on the same calendar, so the two results share market exposures. A single registered BTC comparison is confirmatory. All other horizons, models, assets, ablations, calibration and execution comparisons are descriptive and receive no discovery claims.

![Date-level held-out improvement in Brier score](brier.png)

{quarter_note}Forecast scores condition on an observed segment covering the entire label horizon. A gap can therefore remove examples near its start. Execution uses all eligible signal rows, including rows without a scoreable label, and stops each segment at its final observed snapshot.

**BTC walk-forward validation, five-second clock horizon**

{table(val,["Validation date"]+list(val.columns[1:]))}

**Held-out model and feature comparisons, five-second clock horizon**

{table(means.reset_index(),["Asset","Model","Brier","Balanced accuracy","Mean P(up)","Observed up rate"])}

BTC's five-second Brier reduction from adding flow to history and spread was {means.loc[('BTCUSD','linear_history_spread'),'brier'] - means.loc[('BTCUSD','linear_history_flow'),'brier']:.4f}; adding only book features gave {means.loc[('BTCUSD','linear_history_spread'),'brier'] - means.loc[('BTCUSD','linear_history_book'),'brier']:.4f}. The relative contributions reversed on ETH. The BTC-trained full linear model on ETH still had higher loss than the unconditional BTC training prior. These comparisons qualify the apparent transfer gain over the selected baseline.

Each date receives equal weight. Balanced accuracy averages recalls of classes observed on the date. The up probabilities and outcomes show aggregate marginal calibration, which does not establish conditional calibration. The no-change baseline makes hard predictions. Its clipped log losses and all date-level results are in the trial registry. The model pairs isolate the incremental value of book and executed-flow families conditional on history and spread. These observational comparisons do not identify a causal supply or demand shock.

**Horizon and sampling sensitivity**

{table(grid,["Asset","Clock","Horizon"]+list(grid.columns[3:]))}

Clock decisions are every five seconds aligned to UTC; event decisions are every fifth distinct snapshot within each segment. Horizons are seconds or quote updates accordingly. A fixed event horizon can elapse faster in a busy market. Boosting scored better than the full linear model for both instruments at both clock horizons, yet scored worse for both at twenty quote updates. The observed advantage of nonlinear modeling depended on how the target was defined.

**Spread conditioning**

{table(regime,["Asset","Spread vs BTC training median"]+list(regime.columns[2:]))}

## From predictions to executions

The fixed BTC-trained logistic model opens one long spot position at a time when P(up) minus P(down) exceeds 0.10. At the first observed quote strictly after decision plus latency it crosses the ask. It attempts to exit after five seconds plus latency on later bid observations. Filled amounts are capped at displayed touch depth at each event. Remaining exit quantity attempts successive bids. The order budget includes entry fees. P&L sums marked dollar gains less both sides' fees. Terminal unresolved inventory is marked to the final observed bid; this is an estimate and an actual liquidation could cost more. Segments reset exposure. The table counts such open marks separately. Slippage adds one adverse bp to each side in its named scenario. Fees are sensitivities and do not certify historical account tiers. The replay uses hypothetical fills against recorded liquidity, without a counterfactual market response. Reappearing displayed size may include persistent orders. It is particularly optimistic for large clips. This experiment assumes separately funded orders within segments and reports net bp per dollar bought, without annualization.

{table(agg[["asset","scenario","entries","depth_limited_entries","terminal_positions","fees_usd","pnl_usd","net_bp"]],["Asset","Scenario","Entries","Partial entries","Open marks","Fees ($)","Marked net ($)","Net bp / bought"],2)}

The touch control uses no fee, nominal $1,000 and zero extra delay. The one- and five-bp scenarios vary fees only. The 250 ms and one-second variants use one bp per side, the $100,000 variant uses 250 ms and one bp, and extra slippage uses the $1,000, 250 ms case. Even the zero-fee scenario lost money for both instruments. At the larger size almost every requested entry was depth-limited. These outcomes give no sampled evidence of an implementable edge under the registered decision rule. A financing, inventory and queue-level execution model would need participant-specific data. Fitted models remain in process memory; raw market files remain local. This study's trading outcome is hypothetical.

{timing_note}## Reproduction

From the repository root, run `python -m qlab.micro fetch` and `python -m qlab.micro run`. The first command verifies 68 source objects against [the source lock](../../configs/micro-sources.json). The second writes this paper, its figure, coverage, per-date trial scores, spread strata and execution aggregates. The fixed [protocol](../../configs/micro.json) precedes final evaluation in Git. Full market data, event-level predictions and fitted model weights stay outside the repository. The source provider's terms govern downloads and reuse. [Tardis terms](https://docs.tardis.dev/legal/terms-of-service)
"""
    (output/"paper.md").write_text(text,encoding="utf8")
