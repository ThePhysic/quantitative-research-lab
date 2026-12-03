"""Post-registration sensitivity to separately dated Federal Reserve vintage evidence."""
from __future__ import annotations

import pandas as pd

from .mean_core import fit_forecasts, prepare
from .mean_portfolio import portfolios
from .mean_stats import summarize


def _extract(metrics, port):
    errors = [r for r in metrics["errors"] if r["fold"] == "final"]
    return {"tests":metrics["tests"], "held_out_errors":errors,
            "portfolio_net_2bp":{k:p["scenarios"]["2"]["total_return"] for k,p in port.items()}}


def sensitivity(primary_data, audited_data, primary_panel, primary):
    """Score both unchanged primary fits and same-specification, pre-cutoff refits."""
    cols = ["asset", "date"]
    old = primary_data.copy().sort_values(cols).set_index(cols)
    new = audited_data.copy().sort_values(cols).set_index(cols)
    if not old.index.equals(new.index):
        raise ValueError("vintage comparison requires the same registered currency/date universe")
    different = old.close != new.close
    old_time = pd.to_datetime(old.available_at, utc=True)
    new_time = pd.to_datetime(new.available_at, utc=True)
    alt = prepare(audited_data)
    out = {
        "scope":"Post-registration sensitivity. Same registered horizons, decision rule, models, portfolio constraints, costs and tests.",
        "price_changes":int(different.sum()), "availability_changes":int((old_time != new_time).sum()),
        "max_absolute_revision_bps":float((1e4*(new.close/old.close - 1).abs()).max()),
        "primary":_extract(primary, primary["portfolios"]),
    }
    for key, fixed_train in (("primary_fit_audited_evaluation", primary_panel),
                             ("audited_fit_and_evaluation", None)):
        pred, _ = fit_forecasts(alt, training_panel=fixed_train)
        out[key] = _extract(summarize(pred), portfolios(alt, pred))
    return out


def section(s):
    rows = []
    for key, label in (("primary", "Primary archive"),
                       ("primary_fit_audited_evaluation", "Original fits, audited observations"),
                       ("audited_fit_and_evaluation","Audited training and evaluation")):
        v = s[key]
        rev, gain = (v["tests"][k] for k in ("signed_reversal", "mse_gain"))
        rows.append(f"| {label} | {1e4*rev['mean']:.4f} | {1e8*gain['mean']:.4f} | "
                    f"{rev['holm_p']:.4f} / {gain['holm_p']:.4f} | {100*v['portfolio_net_2bp']['shrink50']:.4f}% |")
    stable = all((s[k]["tests"][t]["holm_p"] < .05) == (s["primary"]["tests"][t]["holm_p"] < .05)
                 for k in ("primary_fit_audited_evaluation", "audited_fit_and_evaluation")
                 for t in ("signed_reversal", "mse_gain"))
    return "\n".join([
        "## Archived-release sensitivity", "",
        f"A post-registration audit compares dated Board issues with the later snapshot. "
        f"The number of revised currency/date rates is {s['price_changes']}. Publication timing changes for "
        f"{s['availability_changes']} observations. The largest absolute rate revision is "
        f"{s['max_absolute_revision_bps']:.4f} bp. The first sensitivity holds all fitted predictors fixed "
        "and changes the evaluation observations, labels and historically eligible covariance inputs. "
        "The second reruns the same fixed specification with earlier audited training information. "
        "Neither analysis changes model or portfolio selection. [Source audit](../../data/manifests/daily-vintage-audit.json)",
        "", "| Vintage calculation | Signed reversal (bp) | Regime improvement (bp²) | Holm p, reversal / regime | Shrinkage net 2 bp |",
        "|---|---|---|---|---|", *rows, "",
        ("Both prespecified decisions at 5% are stable across the audited alternatives." if stable else
         "At least one prespecified decision at 5% changes under the audited alternatives.") +
        " The archive coverage and residual vintage uncertainty are documented with the source data. "
        "Full final scores for both horizons and the CHF transfer are in [the sensitivity artifact](vintage.json).", "",
    ])
