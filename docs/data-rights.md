# Source attribution and project rights

Copyright © 2026 ThePhysic. The original software, documentation, and research presentation retain their existing ownership. The repository includes no separate open-source license grant. GitHub's terms govern use of the public repository on GitHub. Contact the copyright holder for permissions beyond applicable law and those terms.

## Market data and upstream software

| Material | Attribution and distribution |
|---|---|
| Daily FX reference rates and archived releases | Board of Governors of the Federal Reserve System, *Foreign Exchange Rates — H.10*. The Board's disclaimer describes its public-domain policy and exceptions. The lab preserves the [daily source manifest](../configs/daily.json) and [dated-release audit](../data/manifests/daily-vintage-audit.json). [H.10](https://www.federalreserve.gov/releases/h10/) · [Board disclaimer](https://www.federalreserve.gov/disclaimer.htm) |
| Bitstamp order book and trade observations | Source data supplied by Tardis.dev. The [microstructure](../configs/micro-sources.json) and [risk](../configs/risk-quotes.json) manifests identify the upstream files. The repository and explorer publish aggregate research statistics and figures. Source archives stay in the researcher's local cache. Provider terms govern acquisition, redistribution, and model use. [Bitstamp data description](https://docs.tardis.dev/historical-data-details/bitstamp) · [Tardis terms, clauses 9.3 and 9.5](https://docs.tardis.dev/legal/terms-of-service) |
| Python dependencies | Packages are installed separately using the [environment lock](../uv.lock) and retain their upstream licenses. The GitHub Pages explorer uses browser-native HTML, CSS, and JavaScript. |

The explorer's publication build copies three registered research figures and selects aggregate results from the checksummed outputs. The selected crypto records express session-level model scores and execution totals, plus summaries across eight liquidity sessions. Acquisition commands and risk exports retain their source and unit conventions.
