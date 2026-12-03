"""Render the frozen FX experiment from numerical artifacts."""
from __future__ import annotations

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .mean_core import DEV
from .mean_stats import MODELS

LABEL = {"DEXUSEU":"EUR", "DEXUSUK":"GBP", "DEXUSAL":"AUD", "DEXCAUS":"CAD", "DEXJPUS":"JPY", "DEXSZUS":"CHF"}
TITLES = {"zero":"Zero change", "mean":"Training mean", "linear20":"20-day deviation",
          "linear60":"60-day deviation", "median20":"20-day median", "regime":"20-day regime interaction",
          "boost":"Gradient boosting"}


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|"+"---|"*len(header),
                      *("| "+" | ".join(map(str, row))+" |" for row in rows)])


def render(directory, result, dated):
    scores = pd.DataFrame(result["errors"])
    final = scores[scores.fold.eq("final")]
    pivot = final.pivot(index="model", columns=["sample","horizon"], values="rmse_bps")
    tests = result["tests"]
    reversal, gain = tests["signed_reversal"], tests["mse_gain"]
    cond = result["conditions"]
    pair = result["pair"]
    portfolios = result["portfolios"]
    risk = portfolios["shrink50"]
    fits = result["fits"]
    slopes = [x for x in fits if x["horizon"] == 1 and x["model"] == "regime"]
    p1 = "supports" if reversal["holm_p"] < .05 else "does not establish"
    p2 = "supports" if gain["holm_p"] < .05 else "does not establish"
    fig, axes = plt.subplots(1, 2, figsize=(11., 3.7), layout="constrained")
    shown = final[final["sample"].eq("fitted currencies") & final.horizon.eq(1)].set_index("model")
    axes[0].barh([TITLES[x] for x in MODELS], [100*shown.loc[x, "r2_vs_zero"] for x in MODELS], color="#255f7d")
    axes[0].axvline(0, color="black", lw=.8)
    axes[0].set_xlabel("Out-of-sample R² vs zero change (%)")
    for name, label in (("equal","Equal allocation"),("shrink50","50% shrinkage"),("shrink0","Sample covariance")):
        axes[1].plot(dated, portfolios[name]["scenarios"]["2"]["path"], label=label, lw=1.15)
    axes[1].set_ylabel("Hypothetical USD wealth per initial dollar")
    axes[1].set_xlabel("Week of realized return")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.savefig(directory/"results.png", dpi=150, metadata={"Software":"Quantitative Research Lab"})
    plt.close(fig)
    artifact = []
    for name, port in portfolios.items():
        b = port["break_even_bps"]
        scenarios = port["scenarios"]
        gross = scenarios["0"]["total_return"]
        breakeven = f"{b:.2f}" if b is not None else ("none" if gross <= 0 else ">1000")
        artifact.append([name, *(f"{100*scenarios[x]['total_return']:.2f}%" for x in ("0", "2", "10")),
                         f"{scenarios['2']['turnover']:.2f}", f"{100*port['mean_invested']:.1f}%",
                         f"{port['beta_to_equal_fx']:.2f}",breakeven])
    yearly = pd.DataFrame(result["asset_year_errors"])
    detail = yearly.pivot(index="asset", columns="year", values="r2_vs_zero")
    development = scores[scores.fold.ne("final") & scores.horizon.eq(1)].pivot(
        index="fold", columns="model", values="rmse_bps")
    eda = result["development_diagnostics"]
    one = final[final["sample"].eq("fitted currencies") & final.horizon.eq(1)].set_index("model")
    forecast_change = one.loc["boost","rmse_bps"] - one.loc["linear20","rmse_bps"]
    sectors = risk["scenarios"]["2"]
    lines = [
        "# Conditional mean reversion in USD exchange rates",
        "## Abstract",
        f"On five currency series in 2021–25, a one-week position opposing a large published price deviation had a mean sign-adjusted return of **{1e4*reversal['mean']:.2f} bp** (95% time-block interval {1e4*reversal['low']:.2f} to {1e4*reversal['high']:.2f} bp). The multiplicity-adjusted test {p1} the prespecified directional reversal claim. The paired forecast comparison {p2} incremental squared-error improvement from volatility conditioning. A sixth currency tests transfer of the frozen model.",
        "## Motivation and data",
        "Temporary currency demand could pull a spot rate away from a recent reference. A shift in fundamentals can move the reference itself, while a shared USD exposure links currencies. Meese and Rogoff's out-of-sample comparisons motivate a zero-change benchmark. Engel and West give conditions under which present-value exchange rates behave like near-random walks. This experiment studies deviations from a local historical statistic. An equilibrium exchange rate would require a separate model. [Meese and Rogoff (1983)](https://rogoff.scholars.harvard.edu/sites/g/files/omnuum5901/files/rogoff/files/51_jie1983.pdf) · [Engel and West (2005)](https://www.ssc.wisc.edu/~cengel/PublishedPapers/EngelWestJPE.pdf)",
        f"The dated input contains {result['input_rows']:,} valid noon buying rates (six named currencies, {result['first_date']} to {result['last_date']}). All rates use USD per foreign unit. The continuing-history currency panel conditions inference on this selection. Dates are H.10 reference observations. Information enters features via the source contract's availability timestamp. This is a latest-vintage archive using conservative release assumptions. Historical revisions and irregular publication delays remain sources of uncertainty. [Federal Reserve H.10](https://www.federalreserve.gov/releases/h10/)",
        "Before 2012, the development currencies showed the following daily log-return behavior. Excess kurtosis and dependence in absolute returns motivate time-block inference and a volatility interaction.",
        table(["Currency","Daily returns","Lag-1 return corr.","Lag-1 absolute-return corr.","Excess kurtosis"],
              [[LABEL[r["asset"]],r["return_observations"],f"{r['lag1']:.3f}",f"{r['abs_lag1']:.3f}",f"{r['excess_kurtosis']:.2f}"] for r in eda]),
        "## Design and inference",
        "Decisions are dated Friday 23:59 UTC. At each decision take the latest eligible observation, discarding a source rate older than 21 days. The predictor z equals the current log rate minus its rolling 20-observation mean, divided by the sample standard deviation of the same window. Alternative references use a 60-observation mean or a 20-observation median. High volatility means the 20-observation standard deviation of daily log changes exceeds its trailing 252-observation median. Momentum is the five-observation log change. Every lookback is one-sided.",
        "The target is the simple return between first common development-currency fixings in successive calendar weeks (or four weeks apart). The independently held-back CHF series uses its own fixing calendar. Model fitting excludes labels whose release falls on or after the fold start. Evaluation excludes labels ending outside the fold. Expanding fits are frozen for three validation periods and again for the final 2021–25 period. CHF enters only the final scoring pipeline. Pooled univariate OLS, OLS with regime, and shallow gradient boosting use identical rows. The OLS interaction adds a high-volatility intercept and slope difference. Boosting uses 60 fixed rounds, seven leaves and 60 observations per leaf without internal validation.",
        "The confirmatory reversal statistic averages sign-adjusted returns across developed currencies with |z| ≥ 1 on each decision week, then across weeks with any qualifying currency. The second statistic averages paired squared-error improvements over currencies, then time. Circular eight-week blocks preserve common time shocks and repeated information within the chosen block length. Two prespecified one-sided tests use centered bootstrap p-values and Holm adjustment. Ordinary percentile intervals below are marginal 95% intervals, conditional on frozen fits and the observed period. The four-week outcome overlaps, so descriptive row counts give no measure of precision.",
        "## Held-out findings",
        table(["One-week fitted-currency estimand","Effect","95% interval","Weeks","Holm p"],
              [["Signed reversal (bp)", f"{1e4*reversal['mean']:.2f}", f"[{1e4*reversal['low']:.2f}, {1e4*reversal['high']:.2f}]", reversal["weeks"],f"{reversal['holm_p']:.4f}"],
               ["Regime improvement (bp²)", f"{1e8*gain['mean']:.2f}", f"[{1e8*gain['low']:.2f}, {1e8*gain['high']:.2f}]", gain["weeks"],f"{gain['holm_p']:.4f}"]]),
        "Forecast RMSE in basis points. A lower value means smaller errors. The transfer column uses CHF with parameters estimated entirely on the other currencies.",
        table(["Model","Five currencies 1w","Five currencies 4w","CHF 1w","CHF 4w"],
              [[TITLES[m],*(f"{pivot.loc[m,(s,h)]:.2f}" for s,h in (("fitted currencies",1),("fitted currencies",4),("CHF transfer",1),("CHF transfer",4)))] for m in MODELS]),
        f"On the one-week final panel, boosting minus 20-day OLS RMSE was {forecast_change:+.2f} bp. This comparison captures the combined effects of extra features and nonlinear fitting. Extreme-deviation outcomes averaged " + " and ".join(f"{c['reversal_bps']:.2f} bp in {c['regime']}-volatility observations (n={c['extreme_observations']})" for c in cond) + ". These subgroup means pool observations and can reflect currency composition.",
        "![Held-out forecast errors and hypothetical wealth](results.png)",
        "### Parameter and time stability",
        table(["Fit","Latest eligible label release","Low-vol slope (bp/z)","High-vol slope (bp/z)"],
              [[x["fold"],x["latest_label_available"][:10], f"{1e4*x['coefficients']['z20']:.2f}",
                f"{1e4*(x['coefficients']['z20']+x['coefficients']['z_interaction']):.2f}"] for x in slopes]),
        "Development one-week RMSE (bp), with full model and horizon records in the trial registry.",
        table(["Period","Zero","Linear 20d","Regime","Boosting"],
              [[k,*(f"{r[x]:.2f}" for x in ("zero","linear20","regime","boost"))] for k,r in development.iterrows()]),
        "Regime-model one-week out-of-sample R² versus a zero return, reported as percentages. Negative values indicate a larger squared error than the benchmark.",
        table(["Currency",*map(str, detail.columns)],[[LABEL[a],*(f"{100*x:.2f}%" for x in row)] for a,row in detail.iterrows()]),
        f"In the prespecified EUR/GBP ratio, {pair['extreme_weeks']} of {pair['weeks']} eligible weeks had |60-day z| ≥ 1. The signed next-week ratio return was {pair['reversal_bps']:.2f} bp (marginal block interval {pair['low_bps']:.2f} to {pair['high_bps']:.2f}). The outcome measures the euro's return in pounds, calculated as (1 + r_EUR)/(1 + r_GBP) − 1, where both currency returns are measured in USD. A USD investor taking equal opposing dollar positions would earn the difference between the two USD returns per dollar of each leg before costs. This exploratory comparison evaluates the cross-rate signal.",
        "## Portfolio translation",
        "The one-week regime forecasts enter a long-only allocation with a USD cash balance. Maximize expected simple return minus ten times weekly variance. Estimate covariance from the latest 52 fully released weekly returns, compare 0% and 50% shrinkage to the diagonal, cap each currency at 35%, and cap total invested wealth at 100%. Equal weighting provides a broad USD-basket benchmark. A fixed fee on dollar turnover is paid on entry, rebalancing, and final liquidation. Solve for post-cost wealth before sizing each trade. Turnover below is cumulative one-way turnover over the whole holdout. Beta is measured against a weekly equal-currency basket. Cost break-even is the one-way fee exhausting cumulative gross profit.",
        table(["Allocation","Gross","Net 2 bp","Net 10 bp","Turnover","Invested","Basket β","Break-even bp"],artifact),
        "Asset gains on the 50%-shrinkage portfolio at 2 bp per traded dollar, expressed as percentages of initial capital. Gains reconcile to net return after subtracting total fees.",
        table([*(LABEL[a] for a in DEV),"Fees","Net"],[[*(f"{100*x:.3f}%" for x in sectors["contribution"]),f"{100*sectors['total_cost']:.3f}%",f"{100*sectors['total_return']:.3f}%"]]),
        f"The mean largest allocation was {100*risk['mean_largest_weight']:.1f}%. The simulation sets portfolio weights on Friday and sizes units at the subsequent common fixing. This assumes simultaneous fills at indicative H.10 noon buying rates and exact target-weight rebalancing. USD cash earns zero, and foreign holdings accrue only spot price changes. The data cannot identify a traded spread or distinguish bid–ask bounce from temporary economic pressure. Scenario fees summarize hypothetical implementation costs. Depth, market impact, stochastic fills and executable capacity are unobserved.",
        "## Reproduction and interpretation",
        "From a prepared checkout run `python -m qlab.mean`. The experiment writes deterministic tables, fit records, date-block test results, attribution and a figure. Input and protocol hashes are recorded in `study.json`. Every prespecified comparator, including models that increased final errors, appears in the table. Conclusions concern these currencies, source delays, horizons and years. Dependence can persist beyond the selected block length. Structural changes and selected survivors limit extrapolation. No position in this study was traded.",
    ]
    (directory/"paper.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
