const byId = id => document.getElementById(id);
const fixed = (value, digits = 4) => value == null ? "—" : Number(value).toFixed(digits);
const percent = value => value == null ? "—" : `${fixed(value * 100, 2)}%`;
const count = value => Number(value).toLocaleString("en-US");
const interval = (bounds, factor = 1, digits = 4) =>
  `[${bounds.map(value => fixed(value * factor, digits)).join(", ")}]`;
const average = (rows, field) => rows.reduce((sum, row) => sum + Number(row[field]), 0) / rows.length;
const human = value => value.replaceAll("_", " ");

const currencies = {
  DEXCAUS: "CAD", DEXJPUS: "JPY", DEXSZUS: "CHF", DEXUSAL: "AUD", DEXUSEU: "EUR", DEXUSUK: "GBP",
  equal_weight: "Equal-weight basket",
};
const models = {
  zero: "Zero change", mean: "Training mean", linear20: "OLS · 20-day deviation",
  linear60: "OLS · 60-day deviation", median20: "OLS · 20-day median", regime: "OLS · volatility regime",
  boost: "Gradient boosting", linear_history_spread: "Logistic · history + spread",
  linear_full: "Logistic · full", linear_history_book: "Logistic · baseline + book",
  linear_history_flow: "Logistic · baseline + trade flow", boost_full: "Gradient boosting · full",
  fixed_no_change: "No-change rule", imbalance_microprice_rule: "Microprice rule",
  training_class_prior: "Training class prior", static: "Fixed", filtered_250: "Filtered 250",
  filtered_500: "Filtered 500", both_clocks: "Both clocks · post-registration",
};
const titleFor = key => models[key] ?? human(key);

function element(tag, content) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  return node;
}

function table(target, title, headers, rows) {
  const container = byId(target);
  const wrapper = element("div");
  wrapper.className = "results";
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-label", title);
  const grid = element("table");
  grid.createCaption().textContent = title;
  const heading = grid.createTHead().insertRow();
  for (const label of headers) {
    const cell = element("th", label);
    cell.scope = "col";
    heading.append(cell);
  }
  const body = grid.createTBody();
  for (const [name, ...values] of rows) {
    const row = body.insertRow();
    const label = element("th", name);
    label.scope = "row";
    row.append(label);
    for (const value of values) row.append(element("td", value));
  }
  wrapper.append(grid);
  container.replaceChildren(wrapper);
}

function withFilters(ids, render) {
  for (const id of ids) byId(id).addEventListener("change", render);
  render();
}

function showFx(data) {
  withFilters(["fx-sample", "fx-horizon"], () => {
    const sample = byId("fx-sample").value;
    const horizon = Number(byId("fx-horizon").value);
    const rows = data.fx.errors.filter(row => row.fold === "final" && row.sample === sample && row.horizon === horizon);
    table("fx-models", `Held-out forecasts · ${sample} · ${horizon}w`, ["Model", "RMSE (bp)", "R² vs zero", "Rows"],
      rows.map(row => [titleFor(row.model), fixed(row.rmse_bps, 2), percent(row.r2_vs_zero), count(row.rows)]));
  });
  const tests = [["Signed reversal (bp)", "signed_reversal", 1e4], ["Regime improvement (bp²)", "mse_gain", 1e8]];
  table("fx-tests", "Eight-week blocks · marginal 95% intervals",
    ["Statistic", "Effect", "95% interval", "Weeks", "Holm p", "Archived-release effect"],
    tests.map(([name, key, scale]) => {
      const row = data.fx.tests[key];
      return [name, fixed(row.mean * scale, 2), interval([row.low, row.high], scale, 2),
        row.weeks, fixed(row.holm_p), fixed(data.fxVintage[key].mean * scale, 2)];
    }));
  const currenciesInTest = [...new Set(data.fx.asset_year_errors.map(row => row.asset))];
  const years = [...new Set(data.fx.asset_year_errors.map(row => row.year))].sort();
  table("fx-stability", "Regime model · one-week R² vs zero", ["Currency", ...years],
    currenciesInTest.map(asset => [currencies[asset], ...years.map(year =>
      percent(data.fx.asset_year_errors.find(row => row.asset === asset && row.year === year)?.r2_vs_zero))]));
}

function microDates(rows) {
  const base = rows.filter(row => row.model === "linear_history_spread");
  const full = new Map(rows.filter(row => row.model === "linear_full").map(row => [row.date, row]));
  return base.sort((a, b) => a.date.localeCompare(b.date)).map(row => ({
    ...row, fullBrier: Number(full.get(row.date).brier), gain: Number(row.brier) - Number(full.get(row.date).brier),
  }));
}

function leadChart(rows) {
  const scale = 0.58 / Math.max(...rows.map(row => Math.abs(row.gain)));
  const offset = Math.max(31, 15 + Math.max(...rows.map(row => -row.gain * scale * 100)));
  const plot = byId("lead-chart");
  plot.style.setProperty("--zero", `${offset}%`);
  for (const row of rows) {
    const column = element("div");
    const bar = element("div");
    column.className = "bar-column";
    bar.className = row.gain < 0 ? "bar negative" : "bar";
    bar.title = `${row.date} · ${fixed(row.gain)}`;
    // Keep a common scale for positive and negative effects.
    const size = Math.abs(row.gain) * scale * 100;
    bar.style.setProperty("--base", `${offset - (row.gain < 0 ? size : 0)}%`);
    bar.style.setProperty("--height", `${size}%`);
    const month = element("span", row.date.slice(5, 7));
    month.className = "bar-month";
    column.append(bar, month);
    plot.append(column);
  }
}

function showMicro(data) {
  const tests = data.microTrials.filter(row => row.phase === "test");
  const fiveSeconds = asset => tests.filter(row => row.asset === asset && row.mode === "clock" && row.horizon === "5");
  leadChart(microDates(fiveSeconds("BTCUSD")));
  withFilters(["micro-asset", "micro-horizon"], () => {
    const asset = byId("micro-asset").value;
    const [mode, horizon] = byId("micro-horizon").value.split(":");
    const selected = tests.filter(row => row.asset === asset && row.mode === mode && row.horizon === horizon);
    const keys = [...new Set(selected.map(row => row.model))];
    const metrics = keys.map(key => {
      const rows = selected.filter(row => row.model === key);
      return [titleFor(key), average(rows, "brier"), percent(average(rows, "balanced_accuracy")),
        percent(average(rows, "up_probability")), percent(average(rows, "up_frequency")),
        count(rows.reduce((sum, row) => sum + Number(row.n), 0))];
    });
    table("micro-models", `${asset} · ${horizon} ${mode === "clock" ? "seconds" : "quote updates"}`,
      ["Model", "Brier loss", "Balanced accuracy", "Mean P(up)", "Observed up", "Scored rows"],
      metrics.sort((a, b) => a[1] - b[1]).map(([name, brier, ...rest]) => [name, fixed(brier), ...rest]));
    const dates = microDates(fiveSeconds(asset));
    const pair = data.micro[asset];
    table("micro-paired", `Five-second paired comparison · ${asset === "BTCUSD" ? "registered BTC contrast" : "descriptive ETH transfer"}`,
      ["Instrument", "Brier reduction", "95% paired date interval", "Sign-flip p", "Dates favoring full"],
      [[asset, fixed(pair.effect), interval(pair.ci), fixed(pair.sign_flip_p), `${pair.positive_dates}/${pair.dates}`]]);
    table("micro-dates", `Five-second date-level results · ${asset}`,
      ["Test date", "Baseline Brier", "Full Brier", "Reduction", "Scored rows"],
      dates.map(row => [row.date, fixed(row.brier), fixed(row.fullBrier), fixed(row.gain), count(row.n)]));
    const quarters = Object.entries(pair.exploratory_quarter_means).map(([q, gain]) => [q, fixed(gain)]);
    table("micro-quarters", `Post-registration quarter check · sign-flip p = ${fixed(pair.exploratory_quarter_sign_flip_p, 2)}`,
      ["Quarter", "Mean Brier reduction"], quarters);
    table("micro-execution", `Held-out execution simulations · ${asset}`,
      ["Scenario", "Entries", "Depth-limited", "Open marks", "Net marked USD", "Net bp / dollar bought"],
      [...data.execution, ...data.bothClocks].filter(row => row.asset === asset)
        .map(row => [titleFor(row.scenario), count(row.entries), count(row.partial), row.open, fixed(row.pnl, 2), fixed(row.bp, 2)]));
  });
}

function showRisk(data) {
  const assets = Object.keys(data.riskProfiles).filter(key => key !== "equal_weight");
  const asset = byId("risk-asset");
  for (const key of assets) asset.add(new Option(currencies[key], key));
  withFilters(["risk-asset"], () => {
    const key = asset.value;
    const rows = data.riskScores.filter(row => row.split === "test" && row.asset === key);
    table("risk-scores", `Held-out tail calibration · ${currencies[key]}`,
      ["Model", "Exceptions / intervals", "Exception rate", "95% block interval", "After exception", "Quantile loss (bp)"],
      rows.map(row => [titleFor(row.model), `${row.exceptions}/${row.n}`, percent(row.exception_rate),
        `${interval(row.calibration_ci95, 100, 2)}%`, percent(row.conditional_after_exception), fixed(row.mean_quantile_score * 1e4, 3)]));
    const p = data.riskProfiles[key];
    table("risk-profile", "Terminal forecast · mark interval ending 2025-12-31",
      ["Exposure", "Conditional sigma", "VaR loss", "ES loss"],
      [[currencies[key], percent(p.sigma_per_interval), percent(p.var_loss_fraction), percent(p.es_loss_fraction)]]);
  });
  const primary = data.risk.test;
  const alternate = data.riskVintage.audited_primary;
  table("risk-intervals", "Adaptive minus static QLIKE · negative favors adaptive",
    ["Evidence", "Block length", "Mean difference", "95% interval", "Joint dates"], [
      ["Registered", 20, fixed(primary.mean), interval(primary.intervals["20"]), primary.n_dates],
      ...[10, 40].map(n => ["Block length sensitivity", n, fixed(primary.mean), interval(primary.intervals[n]), primary.n_dates]),
      ["Archived releases · post-registration", 20, fixed(alternate.mean), interval(alternate.intervals["20"]), alternate.n_dates],
    ]);
  table("stress-results", "Prespecified historical episodes",
    ["Window", "Intervals", "Basket change", "Max drawdown", "Mean pairwise correlation", "Ordinary median [P10, P90]", "Worst mark"],
    data.stress.map(s => {
      const pairs = s.daily_correlation.flatMap((row, index) => row.slice(index + 1));
      const correlation = pairs.reduce((sum, value) => sum + value, 0) / pairs.length;
      const ordinary = s.ordinary_correlation;
      return [human(s.name), s.n_intervals, percent(s.compounded_change.equal_weight),
        percent(s.max_drawdown.equal_weight), fixed(correlation, 2),
        `${fixed(ordinary.median, 2)} ${interval([ordinary.p10, ordinary.p90], 1, 2)}`, s.worst_basket_interval.end];
    }));
  const episode = byId("stress-episode");
  data.stress.forEach((s, index) => episode.add(new Option(human(s.name), index)));
  withFilters(["stress-episode"], () => {
    const s = data.stress[episode.value];
    table("stress-shock", `Joint spot shocks · ${s.worst_basket_interval.end}`, ["Exposure", "Worst-day return", "Episode change"],
      Object.entries(s.worst_basket_interval.shocks).map(([key, value]) =>
        [currencies[key], percent(value), percent(s.compounded_change[key])]));
  });
  table("risk-liquidity", "Displayed bid capacity and quoted crossing cost",
    ["Condition", "Dates", "Quote states", "Bid crossing (bp)", "Unpriced fraction"],
    data.liquidity.map(row => [row.condition, row.dates, count(row.quotes), fixed(row.mean_bid_crossing_bps, 3),
      percent(row.mean_unpriced_fraction)]));
}

function revealHash() {
  const id = location.hash.slice(1);
  const target = byId(id);
  if (target instanceof HTMLDetailsElement) target.open = true;
}

addEventListener("hashchange", revealHash);
revealHash();

try {
  const response = await fetch("evidence.json");
  if (!response.ok) throw new Error(`Evidence request returned ${response.status}`);
  const data = await response.json();
  showFx(data);
  showMicro(data);
  showRisk(data);
  document.documentElement.dataset.evidence = data.revision;
} catch (error) {
  byId("load-status").hidden = false;
  byId("load-status").textContent = "Interactive evidence could not load. The study figures and paper links are still available.";
  console.error(error);
}
