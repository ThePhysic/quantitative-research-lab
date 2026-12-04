# Reproducing the research

The presentation release reads the original [frozen evidence revision](https://github.com/ThePhysic/quantitative-research-lab/tree/research-evidence-v1). Its `configs/experiments.json`, input fingerprints, protocols, and recorded outputs are the release of record.

Run the following commands in the repository root with CPython 3.13 and uv. The lock records package versions and distribution hashes. The original paper runs used Python 3.13.0. Installing this environment needs the package index or a populated uv cache.

```sh
uv sync --frozen --extra test
uv run --offline --frozen --extra test python -m pytest -q
uv run --offline --frozen --extra test python -m qlab.registry list
uv run --offline --frozen --extra test python -m qlab.registry verify
uv run --offline --frozen --extra test python -m qlab.registry history
```

Expected checks report `Verified 58 registered inputs and artifacts.` and `Verified 3 frozen Git registrations.` For the studies, plan on about one minute of computation per workflow or less on a comparable machine and at least 300 MB of free space for the compressed book and trade cache, plus the installed environment and generated outputs. The first book and trade download depends on network throughput.

The verify command checks every registered input, analysis module, protocol, and released artifact against its recorded SHA-256. It works offline from a checkout and requires no exchange credentials. UTF-8 text hashes normalize CRLF to LF. Archive and image hashes cover the exact bytes. In a full clone, the history command verifies that each frozen research protocol matches its original Git object and that the registration is an ancestor of the current revision. Study-specific origin commits, source manifests, horizons, and trial records are linked below. The environment records and full argument vectors are available in the [machine-readable experiment registry](../configs/experiments.json).

## Run the studies

Each command runs the frozen workflow in a new directory and compares its outputs with the released evidence. A successful run writes `reproduction.json` with the executed recipe, input fingerprints, elapsed time, Python version, OS and processor. Choose an unused destination on each run. A failed comparison exits with an error and leaves existing outputs untouched. These reruns use already evaluated periods.

```sh
uv run --offline --frozen --extra test python -m qlab.registry run mean-reversion work/reproduction/mean
uv run --offline --frozen --extra test python -m qlab.registry run risk work/reproduction/risk
uv run --offline --frozen --extra test python -m qlab.registry run microstructure work/reproduction/micro
uv run --offline --frozen --extra test python -m qlab.registry run optimization work/reproduction/benchmark
uv run --offline --frozen --extra test python -m qlab.registry run p1-reference work/reproduction/p1
```

| Workflow | Clean-checkout wall time | Compared outputs |
|---|---:|---:|
| Mean reversion | 19 s | 5 |
| Empirical risk | 8 s | 4 |
| Microstructure, warm verified archive cache | 59 s | 7 |
| Numerical benchmark | 28 s | 1 |
| Verifiable research task | 8 s | 3 |

Measurements are rounded from the Windows reproduction receipts for the frozen evidence revision (AMD64 Family 25 Model 116, Python 3.13.0). Workflows were run concurrently, so host load affects these timings. For measured feature-computation memory use and single-process timings, see the [numerical benchmark](../reports/benchmark.json).

The FX study, risk study, verifiable research task, and numerical benchmark read committed public H.10 observations or aggregate liquidity summaries. The microstructure command retrieves the registered public research samples from Tardis into `data/raw/micro/` on first use. uv's offline flag controls Python package resolution. The source acquisition step needs network access with an empty market-data cache. A subsequent run can use the verified local archives offline. To reuse an existing dataset from a different checkout, append `--source-cache PATH` to the microstructure registry command. Both acquisition and analysis verify that cache against the same source manifest. [Microstructure source manifest](../configs/micro-sources.json) · [Tardis terms](https://docs.tardis.dev/legal/terms-of-service)

| Study | Frozen design | Reproduction and trial evidence |
|---|---|---|
| Mean reversion | Registration at `ccfe7ce`, five fitted currencies, CHF transfer, 2021–25 holdout | [Hypotheses and folds](../configs/mean-protocol.md) · [All forecast comparisons](../reports/mean/trials.csv) · [Fit records, uncertainty and account attribution](../reports/mean/study.json) |
| Market microstructure | Registration at `01c1996`, 2025 BTC/USD and ETH/USD held out from fitting | [Calendar, horizons and models](../configs/micro.json) · [Coverage](../reports/micro/coverage.csv) · [Forecast trials](../reports/micro/trials.csv) · [Execution scenarios](../reports/micro/execution.csv) |
| Empirical risk | Registration at `bd1a629`, test origins from 2020 and eight prespecified BTC/USD liquidity sessions | [Risk protocol](risk-protocol.md) · [All calibration scores](../reports/risk/scores.json) · [Risk estimates and units](../reports/risk/p6-v1.json) |
| Numerical optimization | Prior-window deviations, four lookbacks, same observations for both implementations | [Timings, memory, accuracy and host information](../reports/benchmark.json) |
| Verifiable research task | Allowed training packet, independently withheld evaluator observations and structured evidence report | [Methodology verdict](../reports/p1/grade.json) · [Verified conclusion](../reports/p1/report.json) · [Example trajectories](../reports/p1/trajectories.json) |

The verifiable research task reproduction directory contains both sides of a local evaluator demonstration. In a candidate evaluation expose only the generated candidate packet to the solver. Keep `evaluator/key.json` and the source checkout on the trusted evaluator side.

## Preview the explorer and inspect CI

```sh
python scripts/build_explorer.py work/explorer
python -m http.server 8000 --directory work/explorer
```

Open `http://localhost:8000`. The build uses the Python standard library and reads the original aggregate outputs and figures. The Pages workflow publishes the generated directory. The research CI verifies the evidence and Git protocols, runs the offline tests with a coverage report, validates the package wheel, and compares four lightweight workflows. The full microstructure rerun uses the pinned source cache described above.

The wheel packages the Python modules. Use the versioned Git checkout for research commands that read the committed protocols, data snapshots, and registered artifacts.

## Check results and data lineage

Use `python -m qlab.registry compare STUDY OUTPUT` to compare an existing reproduction directory. JSON and CSV comparisons check the structure, labels and integer counts exactly. Floating-point results use relative tolerance 10⁻⁷ and absolute tolerance 10⁻¹⁰. The benchmark also checks the asset, date and price fingerprint, workload, finite timings, profile measurements and agreement with the direct calculation. Runtime and memory depend on the host. Figure comparison decodes each PNG against a white background. It allows a mean absolute channel difference of one intensity level over the canvas and six per approximately 32-by-32-pixel tile to accommodate small rendering differences. The release checksum covers the exact PNG bytes. Each figure has corresponding registered numerical evidence.

For the independent Federal Reserve acquisition, run `python -m qlab.daily fetch --cache data/raw --snapshot work/rebuilt-h10.csv.gz`. The source manifest and event/publication semantics document the snapshot and its vintage limitations. The order-book study and liquidity stress analysis use a distinct market and instrument from the FX panel. To rederive the eight risk session summaries from full quotes, run `python -m qlab.risk_data --cache data/raw/risk`, then `python -m qlab.risk --quote-cache data/raw/risk --out work/risk-from-raw` and `python -m qlab.registry compare risk work/risk-from-raw`. [H.10 provenance](daily-data.md) · [Quote archive hashes](../configs/risk-quotes.json) · [Risk export contract](risk-exports.md)

## Reuse chronological validation

`qlab.validation.fold_masks` accepts decision, outcome-end and outcome-publication columns along with the evaluation interval. The FX study uses its expanding training window. To use the preceding two years of eligible observations with a seven-day separation before the test interval:

```python
from qlab.validation import fold_masks

training, evaluating = fold_masks(
    observations, start="2021-01-01", stop="2022-01-01",
    decision="decision", label_end="outcome_end", label_available="outcome_available",
    lookback="730D", embargo="7D",
)
```

Labels that overlap the boundary or were still unreleased at the training cutoff are purged. A test observation enters a retrospective score only when its realized label ends inside the test interval. Each training fold fits its own model and fitted transformations.
