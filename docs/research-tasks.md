# Executable quantitative research tasks

## Historical forecasting task

Evaluate whether a published EUR/USD log-rate deviation predicts the simple return between the first and second noon fixings after the decision. The benchmark fixes the hypothesis, lookback and model family so a verifier can assess statistical implementation and temporal alignment independently. The longer multi-currency paper investigates different horizons and includes execution and portfolio tests. [Flagship FX paper](../reports/mean/paper.md)

The trusted task builder assigns observations with modeled availability before 2020-01-01T00:00Z to the candidate. Each distinct release produces at most one decision. Standardize the latest log rate against its **preceding** 20 observed log rates, using sample standard deviation. Fit the negative standardized deviation and an intercept by OLS. Train only on labels whose endpoint observations have been released. Compare with the training-mean return. The candidate commits coefficients, sample count, baseline, last causal feature and last training-label endpoint. The evaluator recomputes features by direct summation, fits the reference by centered covariance, and applies the candidate's fixed coefficients to the subsequent observations. It evaluates squared forecast error and paired eight-release circular-block uncertainty.

The task requires a contiguous observed price history. If an older fixing arrives late, each subsequent fixing is withheld until the whole prefix is available. The original timestamps remain in the source panel.

Prepare the candidate packet and evaluator key in separate directories under trusted parents. Each destination may start absent or empty. Preparation publishes each completed directory with a single rename and checks both destinations in a consistent order. If preparation stops after publishing one role, rerun the same command to finish the pair. An identical packet or key can be reused. The candidate directory holds only `task.json`. An evaluator directory with the matching `key.json` may also hold regular auxiliary files. Keep submissions and subsequent exports outside candidate directories.

Run from a source checkout with the locked environment active.

```sh
python -m qlab.tasks prepare artifacts/p1/candidate private/p1-evaluator
python -m qlab.tasks observe artifacts/p1/candidate/task.json 2012-01-06T23:59:00Z --limit 3
python -m qlab.tasks solve artifacts/p1/candidate/task.json artifacts/p1/submission.json
python -m qlab.tasks grade artifacts/p1/candidate/task.json private/p1-evaluator/key.json artifacts/p1/submission.json artifacts/p1/grade.json
python -m qlab.tasks report artifacts/p1/grade.json artifacts/p1/report.json
python -m qlab.tasks audit-report artifacts/p1/grade.json artifacts/p1/report.json
```

For an external agent, send only `candidate/task.json` to its isolated workspace or expose the bounded `observe(packet, request)` tool. The tool accepts a timestamp and a record limit, with no evaluator handle or user-supplied path. Keep the research checkout, final series, private evaluator directory and grading commands on the trusted host. Return one frozen JSON submission for grading, then release its aggregate result for the report-writing stage. The local walkthrough above exercises both roles on a trusted researcher's computer. An agent with independent access to the internet or the research repository could obtain the public historical series. External evaluation therefore requires controlling that access, or reserving a fresh unpublished period.

A correct fit receives full methodological credit for any realized loss difference. The report verifier checks the direction supported by the interval, numeric evidence, evaluated horizon and economic scope. This is an exact-reference protocol with a structured conclusion. Open-ended strategy invention, causal identification and P1 post-training are separate research questions. The released run contains 985 fit decisions and 313 final decisions. Its paired interval spans zero. [Independent grade](../reports/p1/grade.json) · [Validated task report](../reports/p1/report.json)

## P1 episode interface

`qlab.p1_adapter` is a standard-library implementation of the P1 environment contract. A seeded synthetic AR(1) price path defines the available observations. The first action computes a causal log-rate deviation. The second prices an immediate-or-cancel buy with displayed-depth and fee constraints. The verifier recomputes both answers and awards component-level credit. Groups bind split and seed. A reference success and a deliberate feature error show how an incorrect trajectory is scored and replayed. Both public examples come from the training split. [Reproducible trajectories](../reports/p1/trajectories.json)

```sh
python -m qlab.p1_examples --output artifacts/p1/trajectories.json
```

From an environment with P1's `verirl` package and the P5 checkout on the import path, add `--check-p1` to run both traces with P1's actual registry, episode runtime and replay verifier. P1 revision `bb67eb1ff027631b4c5b91af386133e7d9da74fb` was exercised with Python 3.12. The historical numerical study uses P5's Python 3.13 lock. JSON is the interchange boundary. P1 can register the adapter with `register("p5_research", "qlab.p1_adapter")` in a fresh trusted process. No model training is required for P5's numerical results.

## Controls

The offline tests exercise a registered fixed-seed stationary process and a random walk built from identical shocks. They check recovery of the planted reversal relative to the null, rejection of contaminated features, causal invariance under changes to hidden observations, strict publication and fill boundaries, and rejection of a report that exaggerates its conclusion. These tests establish specific numerical and temporal properties. The empirical studies use observed markets. [Control tests](../tests/test_tasks.py)
