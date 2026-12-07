# Reproducing composable symbolic calculations in MathKernel

## Questions and endpoints

This study measures whether an integration result survives conversion to MathIR, can be passed by ID to the next operation, and differentiates back to its input. Each row has an explicit input, Boolean handle and recovery outcomes, dependency versions, platform and elapsed wall time. The seeded cases cover elementary expressions, a Gaussian integral and an inverse trigonometric antiderivative. The corpus is fixed and is not a representative sample of all integrations.

The numerical endpoint is per-case workflow latency. The first call includes cold initialization of the solver worker. Later measurements reuse that worker. The checker uses SymPy for the derivative and comparison, so its agreement is a regression indicator and shares implementation dependencies with the producer.

## Run

Install the checkout with `python -m pip install -e ".[mcp,dev]"`. Run `python examples/reproducibility/calculus_benchmark.py --runs 5 > results.jsonl`. Run `python -m pytest -q tests/test_mcp_calculus_release.py` for the process-level transport, workspace separation, alternate engine, persistence and calculus tests. Install the optional Alkahest extra and a compatible Woxi executable on PATH to exercise both alternate engines. The optional Woxi regression uses its native coefficient list. Both adapters compare every rational polynomial coefficient in an independently constructed SymPy polynomial.

For client launch latency, use `python examples/reproducibility/transport_benchmark.py --runs 5`. It times initial connection and tool discovery alongside the warm parse/differentiate chain. The network URLs must point to already running services. Record server startup separately in comparisons across deployment styles.

## Interpretation

Count unsupported cases, failed checks and absent backends separately. Keep the raw rows when reporting distributions or comparisons. A valid certificate attachment and a successful independent Lean replay are separate events. Their presence does not establish a population error rate for a language model. Report test failures, compiler and checker versions, Git revision, machine, environment and sample counts in any external evaluation. An independent reproduction or new benchmark corpus should identify its authors and use the exact source revision.

## Reproduction record

The existing `tests/test_calculus.py` suite covered 22 cases before this change. At the baseline commit `922e3a392e9d64dd903c69e97102c13671a34bdf`, integrating `exp(-x^2)` and `1/(1+x^2)` produced display strings without stored expression IDs. The new targeted regression asserts a stored handle and derivative recovery in each case.

For a polynomial cross-check, use `(x+1/3)^2` and compare the coefficient sequence in increasing degree, `[1/9, 2/3, 1]`. Alkahest 3.15.1 and Woxi 0.4.0 were exercised on this case. The Alkahest certificate attachment describes its own derivation and uses the private variable name listed in the response. The optional MathKernel Lean check regenerates the theorem from the actual input and returned output. It requires the separately provisioned pinned Lean toolchain. This keeps executable third-party certificate text outside the checker input path.

## Applicability and study limits

The context transfer implementation handles identity symbol mappings, set inclusion and a bounded exact polynomial relation fragment. Changed propositions, arbitrary substitutions or unproved domain extensions require independent evidence. Dynamic catalog changes depend on SDK session support. In hosted mode each operator-configured workspace has one kernel and one SQLite path. Resources are provisioned for the server lifetime. The shared tool set is restricted to expression and calculus operations. The repository CI includes Windows transport checks; local verification was performed on Linux.

The multivariate implementations use explicit ordered coordinates and Cartesian conventions. The implemented joint-limit method returns a value at nonsingular rational points, a pair of path witnesses for supported path-dependent cases, or unknown. The change-of-variables integral accepts an invertible affine map of a rational parameter box. Taylor output is a total-degree truncation for polynomial inputs and compositions of supported entire functions. Nonlinear many-to-one transformations, general path-independent joint-limit proofs, and analytic remainder estimates require further algorithms. Research replication by an independent team and archival DOI issuance remain separate publication steps.
