"""Render a standalone working paper from the scored forecasts and exports."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .daily import SERIES
from .risk_exports import registered_bundle, registered_fx


def write_paper(out, outputs, scores, primary, export, cfg, sensitivity=None):
    source = export["provenance"]
    registered = registered_fx(source)
    count = len(cfg["assets"])
    currencies = [SERIES[a][1] if a in SERIES else a for a in cfg["assets"]]
    names_text = ", ".join(currencies[:-1]) + " and " + currencies[-1]
    comparison = "preregistered" if registered else "exploratory"
    histories = ", ".join(f"{w} intervals ({w*(1-cfg['confidence']):.2f} observations of tail mass)"
                          for w in cfg["tail_windows"])
    source_note = (f"The {count} Federal Reserve H.10 reference series cover {names_text} against USD. "
                   "Each price measures USD per foreign unit. We retained joint mark dates, inverted USD-base "
                   "quotes, and computed simple returns between consecutive common endpoints." if registered else
                   f"The supplied USD spot series cover {names_text}. We retained common mark dates and computed "
                   "simple returns between consecutive common endpoints.")
    vintage_note = ("These are current-vintage reference observations with modeled publication times. "
                   "Revisions and intraday dissemination are unresolved." if registered else
                   "Timing and vintage assumptions follow the supplied data.")
    reproduction = ("Run `python -m qlab.risk` to reproduce the analysis offline." if registered_bundle(source) else
                    "Reproduction requires the same configuration, daily panel and quote sample. The P6 export "
                    "records their fingerprints. The default CLI reproduces the registered sample.")
    models = ["static"] + [f"filtered_{window}" for window in cfg["tail_windows"]]
    test = outputs.loc[outputs.date >= cfg["test_start"]]
    basket = test[test.asset == "equal_weight"]
    adaptive = basket[basket.model == models[1]]
    basket_scores = {r["model"]: r for r in scores if r["split"] == "test" and r["asset"] == "equal_weight"}
    names = {"static": "Fixed", **{f"filtered_{w}": f"Filtered {w}" for w in cfg["tail_windows"]}}
    probability = 100 * cfg["confidence"]
    tails = 100 * (1 - cfg["confidence"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, constrained_layout=True)
    axes[0].plot(adaptive.date, 100 * adaptive.loss, color="#526d7a", lw=.55, label="Observed spot loss")
    for m, color in zip(models[:2], ["#912c1f", "#db7819"]):
        s = basket[basket.model == m]
        axes[0].plot(s.date, 100*s["var"], color=color, lw=1, label=f"{names[m]} VaR")
    axes[0].set_ylabel("Basket loss (%)")
    axes[0].legend(ncol=3, fontsize=8, frameon=False)
    for m, color in zip(models[:2], ["#912c1f", "#db7819"]):
        s = basket[basket.model == m]
        axes[1].plot(s.date, 100*s.exception.rolling(126).mean(), color=color, lw=1, label=names[m])
    axes[1].axhline(100*(1-cfg["confidence"]), color="#555555", lw=.8, linestyle="--", label="Nominal rate")
    axes[1].legend(ncol=3, fontsize=8, frameon=False)
    axes[1].set_ylabel("126-interval breach rate (%)")
    axes[1].set_xlabel("Held-out mark date")
    axes[0].set_title("Equal-weight USD spot basket")
    fig.savefig(out / "basket.png", dpi=150, metadata={"Software": "qlab"})
    plt.close(fig)
    p = primary["test"]
    lo, hi = p["intervals"][str(cfg["block_length"])]
    verdict = "supports" if hi < 0 else "does not support"
    fixed_tail = basket_scores["static"]
    filtered_tail = basket_scores[models[1]]
    summary = []
    for m, score in basket_scores.items():
        fmt = lambda v: "—" if v is None else f"{100*v:.2f}%"
        summary.append(f"| {names[m]} | {score['exceptions']}/{score['n']} | {fmt(score['exception_rate'])} "
                       f"| {fmt(score['conditional_after_exception'])} | {fmt(score['mean_exception_loss'])} "
                       f"| {fmt(score['mean_es_on_exceptions'])} | {score['mean_quantile_score']*1e4:.3f} |")
    scenarios = []
    for s in export["stress_scenarios"]:
        corr = np.asarray(s["daily_correlation"])
        reference = s["ordinary_correlation"]
        scenarios.append(f"| {s['name'].replace('_', ' ')} | {s['n_intervals']} | "
                         f"{100*s['compounded_change']['equal_weight']:.2f}% | "
                         f"{100*s['max_drawdown']['equal_weight']:.2f}% | "
                         f"{corr[np.triu_indices(len(corr), 1)].mean():.2f} | "
                         f"{reference['median']:.2f} [{reference['p10']:.2f}, {reference['p90']:.2f}] | "
                         f"{s['worst_basket_interval']['end']} |")
    profiles = []
    for asset in cfg["assets"]:
        a = export["profiles"][asset]
        profiles.append(f"| {asset} | {100*a['sigma_per_interval']:.3f}% | "
                        f"{100*a['var_loss_fraction']:.3f}% | {100*a['es_loss_fraction']:.3f}% |")
    liq = export["liquidity"]
    liquidity_rows = [f"| {v['asset']} | {v['condition']} | {v['dates']} | {v['quotes']:,} | "
                      f"{v['mean_bid_crossing_bps']:.3f} | {100*v['mean_unpriced_fraction']:.1f}% |"
                      for v in liq["profiles"]]
    archival_text = ""
    if sensitivity and "archive_checks" in sensitivity:
        alternate = sensitivity["audited_primary"]
        alo, ahi = alternate["intervals"][str(cfg["block_length"])]
        b = sensitivity["equal_weight_basket"][models[1]]
        audit = sensitivity["archive_checks"]
        archival_text = (
            "## Original release sensitivity\n\n"
            f"An independent check covered {audit['expected_cells']-audit['unavailable_cells']:,} "
            "weekday/currency cells in 2020–2025. The archived releases and current-vintage panel agreed "
            f"on {audit['matched_observed']:,} observed rates and {audit['matched_no_data']} missing cells. "
            "The August 5, 2022 JPY quote was 135.3200 in the dated release and 135.3300 "
            "in the current vintage. Three January 2020 pages carry a January 30 revision date for separate "
            "dollar indexes. Our post-evaluation sensitivity delays their entire observation batches until "
            "January 31 at noon UTC and substitutes the archived JPY quote. The fixed estimators and split "
            "give an adaptive-minus-static QLIKE of "
            f"{alternate['mean']:.5f} [{alo:.5f}, {ahi:.5f}], compared with {p['mean']:.5f} "
            f"[{lo:.5f}, {hi:.5f}] in the {'registered' if registered else 'baseline'} run. Basket filtered-{cfg['tail_windows'][0]} "
            f"exceptions were {b['audited_exceptions']} versus {b['current_exceptions']}. "
            "The comparison reuses the final data and brackets a timing ambiguity. Unsampled "
            "development history retains its current vintage and modeled availability. "
            "[Dated release audit](../../docs/daily-data.md#dated-release-audit)\n\n")
    elif sensitivity:
        alternate = sensitivity["audited_primary"]
        low, high = alternate["intervals"][str(cfg["block_length"])]
        archival_text = ("## Alternative panel sensitivity\n\n"
                         f"On the same held-out intervals, the supplied alternative panel gives a paired QLIKE "
                         f"difference of {alternate['mean']:.5f} [{low:.5f}, {high:.5f}]. The study's score file "
                         "records the panel fingerprint and basket tail comparisons.\n\n")
    text = f"""# Empirical market risk under changing volatility and liquidity

## Abstract

We tested whether a fixed-decay variance forecast tracks the next observed USD spot return of {count} currencies more closely than an unconditional estimate fitted through {cfg['static_end']}. Across {p['n_dates']:,} held-out joint dates, the adaptive-minus-static QLIKE difference was {p['mean']:.4f}, with a 95% block-bootstrap interval of [{lo:.4f}, {hi:.4f}]. The {comparison} comparison {verdict} a reduction in average variance forecast loss. The test evaluates forecast accuracy in this sample. Tail calibration, correlated losses and the separately observed liquidity sample address different risk questions.

## Observations and hypotheses

{source_note} Returns span variable wall-clock intervals across weekends and market closures. {vintage_note} [Federal Reserve H.10 methodology](https://www.federalreserve.gov/releases/h10/about.htm)

The equal-weight basket assumes constant beginning weights on each interval and ignores financing and trading costs.

An unconditional variance assigns the same estimate to histories with very different recent shocks. Our directional hypothesis was that the specified EWMA forecast would reduce subsequent squared-return QLIKE relative to a static baseline. The research contribution is a reproducible test with explicit publication delays, paired date-level inference, separately scored risk estimates, and reusable scenarios. EWMA and filtered historical simulation are established estimators.

## Forecast and scoring methods

For an interval beginning on a joint mark date, use only observations released strictly before 00:00 UTC that day. Build {count} individual forecasts and one for the basket. The fixed baseline estimates its second moment and empirical tail from returns available through {cfg['static_end']}. Adaptive second moments use a {cfg["burn_in"]}-observation average for initialization, then update as h = {cfg["ewma_lambda"]:.2f} × previous h + {1-cfg["ewma_lambda"]:.2f} × latest squared return. Assume negligible conditional mean. Validation starts on {cfg["validation_start"]}. The evaluation covers mark dates from {cfg["test_start"]} through {cfg["test_end"]}. Adaptive estimators roll forward using subsequently published observations.

For a variance forecast h and subsequently observed return r, loss equals log(h) + r²/h. Squared returns are noisy proxies for conditional second moments. The reported paired difference is invariant to the additive constant in this score. We first average across the {count} currency series per date, then resample contiguous blocks of {cfg["block_length"]} joint dates. This preserves contemporaneous dependence in a shared USD numeraire. The interval assumes that the historical distribution of these blocks approximates the uncertainty of interest. A permanent structural break could invalidate that approximation. The validation-period mean difference was {primary['validation']['mean']:.4f}. Sensitivity intervals for blocks of 10 and 40 on the final period are [{p['intervals']['10'][0]:.4f}, {p['intervals']['10'][1]:.4f}] and [{p['intervals']['40'][0]:.4f}, {p['intervals']['40'][1]:.4f}]. [Patton (2011)](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)

Define loss as the negative simple return. Filter historical losses by their own ex-ante standard deviations, estimate the {probability:g}% empirical quantile and the mean worst {tails:g}% probability mass, and rescale both by the current forecast volatility. Tail integration allocates fractional mass at the quantile when necessary. The filtered histories use {histories}.

{archival_text}## Held-out basket risk

| Model | Exceptions / intervals | Rate | Rate after an exception | Observed loss on exceptions | Forecast ES on exceptions | Mean quantile loss (bp) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

The nominal exception rate is {tails:g}%. The {cfg['tail_windows'][0]}-interval filtered model breached on {filtered_tail['exceptions']} dates and the static model breached on {fixed_tail['exceptions']}. Their average quantile losses were {filtered_tail['mean_quantile_score']*1e4:.3f} and {fixed_tail['mean_quantile_score']*1e4:.3f} bp, respectively. The variance comparison and the tail scores answer distinct questions. The conditional rate uses consecutive basket observations within the held-out period and asks whether breaches cluster. Quantile loss penalizes magnitude and direction of quantile errors. Differences between the average exception loss and ES on those dates are diagnostics conditional on each model's exception set; they cannot by themselves establish joint calibration of VaR and ES. All cross-model and asset-specific tail comparisons are descriptive. [Christoffersen (1998)](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf) · [Fissler and Ziegel (2016)](https://doi.org/10.1214/16-AOS1439)

![Basket losses, forecast quantiles, and rolling exception rates](basket.png)

## Dependence and preselected stress windows

| Window | Intervals | Basket cumulative change | Basket max drawdown | Mean pairwise correlation | Ordinary-window median [10th, 90th pct.] | Worst basket interval end |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(scenarios)}

Scenarios retain the joint {count}-asset return vector on each window's worst basket date. Window boundaries apply to interval end dates, so the first included return begins at the preceding mark. Daily-rebalanced compounding differs from buy-and-hold cumulative change. Short windows give noisy correlations. Their selection reflects known historical events and provides a retrospective stress comparison. For context, we compute mean pairwise correlation for rolling windows of the same length that touch none of the named episodes. Their median and 10th and 90th percentiles describe the distribution across overlapping windows. These background windows may include other historically stressed dates. The correlation and covariance matrices at the terminal forecast origin accompany the scenarios.

## Displayed liquidity under an immediate sale

{liq["source_description"]}

For each instrument/date, set a hypothetical sale to that session's median displayed best-bid quantity. At each snapshot, permit at most the observed top-level bid quantity and leave the residual unpriced. Conditional on a fully or partly eligible sale, the quoted cost per eligible unit is half the relative spread in basis points. Compare all snapshots with the bottom decile of bid capacity, including ties. Quiet and active states split at the session median of the prior five completed one-minute squared midpoint log returns summed together. Empty minutes invalidate the five-return measure. Average metrics within each date first and then weight dates equally.

| Instrument | Condition | Dates | Quote states | Bid crossing (bp) | Unpriced fraction of order |
|---|---|---:|---:|---:|---:|
{chr(10).join(liquidity_rows)}

The unpriced fraction measures a capacity shortfall at the best bid. The hypothetical shock and decile are retrospective. A larger unpriced share under the shallow-depth definition is mechanical. Quiet versus active profiles quantify the extent to which even recently calm prices can coincide with limited displayed liquidity. Spread changes across those same states provide a separate empirical observation. Public displayed quotes omit hidden liquidity, cancellations after observation, queue interactions and the impact of an actual order. The quote profiles apply only to the sampled venue and instrument; applying these costs to the FX basket would require a separate dataset and calibration.

## Dated risk calibration

At forecast origin {export["forecast_origin_utc"]}, the latest modeled publication used was {export["last_publication_used_utc"]}. The table reports estimated spot risk for the mark interval ending {export["forecast_mark_date"]}.

| Instrument | Conditional sigma | {probability:g}% VaR loss | {probability:g}% ES loss |
|---|---:|---:|---:|
{chr(10).join(profiles)}

The [P6 calibration](p6-v1.json) includes these estimates, risk-unit definitions, calibration uncertainty, liquidity profiles and dependence matrices. P6 can use the stress vectors and evaluate parameter changes under its own policy. Tail estimates leave positive probability of losses beyond VaR, and exceptionally sparse tails or structural changes can defeat even a well-calibrated historical model.

## Reproduction and scope

{reproduction} To independently reconstruct the liquidity summaries from raw quote archives, run `python -m qlab.risk_data` followed by `python -m qlab.risk --quote-cache data/raw/risk --out artifacts/risk-from-raw`. The [frozen design](../../docs/risk-protocol.md), [full score table](scores.json) and [P6 contract](../../docs/risk-exports.md) describe the inputs, signed-loss convention and full set of trials. Results depend on common market dates, selected major currencies, reference marks and availability assumptions. The quoted risk excludes interest differentials, counterparty risk and derivatives basis.
"""
    (out / "paper.md").write_text(text, encoding="utf-8", newline="\n")
