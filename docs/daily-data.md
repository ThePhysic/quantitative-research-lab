# Daily FX data, availability and reuse

The primary source is the Federal Reserve Board's G.5/H.10 SDMX archive. The six bilateral series are New York noon buying reference rates. They are observed marks used for measuring returns in USD. Volume, bid and ask quotes, fills, and interest carry require other sources. The study fixes EUR, GBP, AUD, CAD, JPY and CHF in advance. This is a sample of established currencies with a common history, and cannot establish generalization to historical currency listings or emerging markets. [Board methodology](https://www.federalreserve.gov/releases/h10/Hist/)

The frozen file contains 6,523 weekdays from January 2001 through December 2025. For each series, 6,266 entries have an observed rate and 257 have the Board's `ND` flag, stored as null. The loader retains declared absences in the snapshot and omits them from the observed long panel. No values are imputed and no prices are carried through closures. The study modules align complete common observed dates. The elapsed time between marks can include weekends and holidays.

| Asset | Currency | Source quote | Transformation |
|---|---|---|---|
| DEXUSEU | EUR | USD/EUR | Identity |
| DEXUSUK | GBP | USD/GBP | Identity |
| DEXUSAL | AUD | USD/AUD | Identity |
| DEXCAUS | CAD | CAD/USD | Reciprocal |
| DEXJPUS | JPY | JPY/USD | Reciprocal |
| DEXSZUS | CHF | CHF/USD | Reciprocal |

## Point-in-time assumptions

The snapshot preserves the original rate string and a modeled UTC availability timestamp for every observation date. `load_daily()` exposes `date` (naive calendar date), `asset`, `close` (USD per foreign unit), and `available_at` (UTC). `as_of(panel, cutoff)` returns the most recent historically eligible observation per instrument at a timezone-aware cutoff. Feature construction and evaluation must use the availability field.

The regular weekly release covers the previous business week. The Board schedules it on Mondays at 4:15 p.m. Eastern, with holiday and exceptional shifts. For each observation week we use noon UTC on the calendar day **after the last actual Board calendar entry in the following release week**. This delay places the boundary after the close of the relevant U.S. publication day and handles weeks with multiple dated entries. If that week lacks an entry, the next archived release supplies the boundary. A gap over 21 days raises an error. The January 2025 calendar, for example, records both January 6 and January 7 after a weather closure, so the December 30–January 3 observations enter on January 8 at noon UTC. In the daily-update period beginning May 22, 2006, observations enter in weekly batches on the following Friday at noon UTC, until the weekly releases resumed on January 5, 2009. The lag there is a modeling choice. [Board release calendar](https://www.federalreserve.gov/releases/h10/default.htm) · [Publication change](https://www.federalreserve.gov/releases/h10/2009.htm) · [January 2025 closure](https://www.federalreserve.gov/newsevents/2025-january.htm)

The archive records the **December 1, 2026 SDMX vintage**. Its current-vintage values can include subsequent data corrections. Historical release dates and conservative time alignment protect the timing of inputs under the stated assumptions. They do not reconstruct the original value in every possible vintage or measure trading-system receipt times. These limitations apply to every study using this panel.

## Reproduction

```sh
python -m qlab.daily verify
python -m qlab.daily fetch --cache data/raw --snapshot artifacts/verified-daily.csv.gz
```

The first command runs offline. The second obtains the official XML and calendar if absent and verifies the canonical 2001–2025 content before writing a local copy. With both raw files already acquired, use `rebuild` in place of `fetch`. The [manifest](../configs/daily.json) records the observed source hashes, fixed universe, source preparation date, checked units, and canonical digest. Later Board updates beyond this project's range can change the whole-file source hashes while leaving the historical projection intact. A revision within the panel fails verification and preserves the previously frozen snapshot. The committed compressed copy enables reproduction even after upstream revisions. The Board identifies its content as public domain unless otherwise indicated. [Board terms](https://www.federalreserve.gov/disclaimer.htm)

## Dated-release audit

An independent source check parsed 324 dated H.10 weekly issue pages. It covered every weekday from January 2020 through December 2025 and the first complete April and October weeks of 2015–2019. The parser reads the printed table dates, currency names, quote orientation and original decimal values directly from each archived issue. All six series are checked, including missing cells. The code verifies dated headers across year boundaries and records a digest of each extracted six-currency table. HTML pages stay in the local cache. [Complete issue ledger and discrepancies](../data/manifests/daily-vintage-audit.json)

| Sample | Archived weekday/currency cells | Equal observed rates | Equal missing flags | Rate discrepancies | Unavailable cells |
|---|---:|---:|---:|---:|---:|
| 2020–2025, all 1,566 weekdays | 9,396 | 8,993 | 402 | 1 | 0 |
| Ten development weeks, 50 weekdays | 300 | 300 | 0 | 0 | 0 |

The archived August 8, 2022 issue printed **135.3200 JPY/USD** on August 5. The 2026 SDMX vintage gives **135.3300**. We retain the registered snapshot and publish the exact discrepancy. [August 8 issue](https://www.federalreserve.gov/releases/h10/20220808/)

Three January 2020 pages carry revised mastheads dated January 30. Their correction notices name the Broad and EME dollar indexes, outside the selected bilateral universe. Across 13 held-out weekdays the baseline calendar convention predates this evidence of the archived page versions. Of these, five observation dates also have a modeled availability time before the end of the original issue-title date. The URL ending January 20 points to a January 21 holiday-shifted issue. May 19, 2020 and August 7, 2024 paths show earlier masthead dates than their URL identifiers and already enter later under the model. The archival record cannot establish an intraday release instant. [January 6 issue](https://www.federalreserve.gov/releases/h10/20200106/) · [January 13 issue](https://www.federalreserve.gov/releases/h10/20200113/) · [January 21 issue](https://www.federalreserve.gov/releases/h10/20200120/)

`load_audited_daily()` in `qlab.daily_vintages` provides a post-evaluation sensitivity panel. It replaces the one revised JPY mark and delays each of the three January release batches through January 31 at noon UTC. The later public-page dates are conservative uncertainty bounds for the bilateral rates. The original registered series, model choices and test intervals are preserved. The checked sample includes every one of the 1,499 final joint observed dates. Unsampled history, including the 2006–2008 daily-update era, retains the documented vintage limitations. The two FX reports give the effect on their original estimates.

```sh
python -m qlab.daily_vintages --out artifacts/vintage-audit.json
```

This command fetches the selected Board pages with three concurrent readers and reuses previously verified pages from `data/raw/h10-weekly`. The committed ledger stores each verified release date, printed masthead, title date, table digest, timing adjustment and changed rate. The risk and mean-reversion sensitivity calculations use this ledger offline.
