"""Registered Bitstamp study CLI. Run fetch then run from a source checkout."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .micro_data import MANIFEST, PROTOCOL, RAW, ROOT, acquire, protocol, verified_files
from .micro_features import load_session
from .micro_models import SCENARIOS, fitted_models, metrics, replay

OUTPUT = ROOT / "reports/micro"


def splits(cfg):
    past = list(cfg["train"])
    for date in cfg["validation"]:
        yield "validation", past.copy(), [date]
        past.append(date)
    yield "test", past, cfg["test"]


def comparison(rows, asset, cfg):
    sub = rows.loc[(rows.asset == asset) & (rows.phase == "test") &
                   (rows["mode"] == "clock") & (rows.horizon == cfg["primary_clock_seconds"])]
    table = sub.pivot(index="date", columns="model", values="brier")
    effect = (table.linear_history_spread - table.linear_full).to_numpy()
    if sorted(table.index) != sorted(cfg["test"]):
        raise ValueError("Missing or unexpected final dates")
    rng = np.random.default_rng(cfg["seed"])
    means = rng.choice(effect, size=(cfg["n_boot"],len(effect))).mean(axis=1)
    # Enumerate all paired sign reversals under the symmetric null.
    signs = np.asarray(list(product((-1,1), repeat=len(effect))))
    p = np.mean(np.abs((signs*effect).mean(1)) >= abs(effect.mean()) - 1e-15)
    return dict(effect=float(effect.mean()), ci=np.quantile(means,[.025,.975]).tolist(),
                sign_flip_p=float(p), positive_dates=int((effect>0).sum()), dates=len(effect))


def execution_rows(decisions, predict, books, date, asset):
    outcomes = []
    for key, part in decisions.groupby("segment", sort=False):
        probs = predict(part)
        buy = probs[:,2] - probs[:,0] > .10
        for scenario, fee, delay, size, slip in SCENARIOS:
            result = replay(books[key], part.t.to_numpy(),buy,fee,delay,size,slip)
            outcomes.append(dict(date=date,asset=asset,scenario=scenario,**result))
    return outcomes


def run(raw=RAW, output=OUTPUT):
    cfg = protocol()
    frames, books, coverage = [], {}, []
    for (date,asset), paths in verified_files(raw).items():
        frame, segments, quality = load_session(paths,date,asset,cfg)
        frames.append(frame)
        if date in cfg["test"]:
            books.update(segments)
        coverage.append(quality)
    data = pd.concat(frames,ignore_index=True)
    del frames
    trials, trading, strata = [], [], []
    with threadpool_limits(limits=1):
        for phase, train_dates, target_dates in splits(cfg):
            for mode in ("clock","event"):
                sampled = data.loc[data["mode"] == mode]
                for h in cfg["horizons"]:
                    label = f"y{h}"
                    train = sampled.loc[sampled.date.isin(train_dates) &
                                        (sampled.asset == cfg["training_asset"])].dropna(subset=[label])
                    models = fitted_models(train,label,cfg["seed"])
                    spread_threshold = train.spread.median()
                    targets = sampled.loc[sampled.date.isin(target_dates)]
                    for (date,asset), candidates in targets.groupby(["date","asset"], sort=True):
                        labeled = candidates.dropna(subset=[label])
                        if labeled.empty:
                            raise ValueError("No eligible labels for a registered date")
                        for name,predict in models.items():
                            probs = predict(labeled)
                            common = dict(phase=phase,date=date,asset=asset,mode=mode,horizon=h,model=name,
                                          training_end=max(train_dates),n_train=len(train))
                            trials.append(dict(**common, **metrics(labeled[label],probs)))
                            if mode == "clock" and h == 5 and name in ("linear_full","linear_history_spread"):
                                wider = labeled.spread.to_numpy() > spread_threshold
                                for regime, mask in [("wide",wider),("narrow",~wider)]:
                                    if mask.any():
                                        strata.append(dict(**common,regime=regime,
                                                           **metrics(labeled.loc[mask,label],probs[mask])))
                        if phase == "test" and mode == "clock" and h == 5:
                            trading.extend(execution_rows(candidates,models["linear_full"],books,date,asset))
    output.mkdir(parents=True,exist_ok=True)
    results = pd.DataFrame(trials)
    trades = pd.DataFrame(trading).groupby(["asset","date","scenario"],as_index=False).sum(numeric_only=True)
    quality = pd.DataFrame(coverage)
    regimes = pd.DataFrame(strata)
    summary = {}
    # Canonical protocol hashes ignore checkout line endings.
    for name, path in (("protocol_sha256",PROTOCOL),("manifest_sha256",MANIFEST)):
        summary[name] = hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
    summary["comparisons"] = {a:comparison(results,a,cfg) for a in cfg["test_assets"]}
    for filename, frame in [("trials",results),("execution",trades),("coverage",quality),("strata",regimes)]:
        frame.to_csv(output / f"{filename}.csv", index=False,float_format="%.10g",lineterminator="\n")
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    render(output)


def render(output):
    from .micro_paper import paper
    frames = [pd.read_csv(output / f"{name}.csv") for name in ("trials","execution","coverage","strata")]
    summary = json.loads((output / "summary.json").read_text(encoding="utf8"))
    paper(output,*frames,summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--raw",type=Path,default=RAW)
    research = sub.add_parser("run")
    research.add_argument("--raw",type=Path,default=RAW)
    research.add_argument("--output",type=Path,default=OUTPUT)
    report = sub.add_parser("report",help="Render the paper from saved aggregate results")
    report.add_argument("--output",type=Path,default=OUTPUT)
    args = parser.parse_args()
    if args.command == "fetch":
        acquire(raw=args.raw)
    elif args.command == "report":
        render(args.output)
    else:
        run(args.raw,args.output)


if __name__ == "__main__":
    main()
