# Sample Complexity in Portfolio Optimization

A reproducible computational study of how the amount of training data affects long-only mean–variance portfolio decisions. The experiment compares regularized sample-average approximation (RSAA) under light- and heavy-tailed return models, evaluating the resulting portfolios against a known population optimum.

## Research question

How does the population optimality gap change with sample size \(N\), portfolio dimension \(d\), and the geometry of an \(\ell_q\)-based regularizer?

For a portfolio on the simplex, the population objective is

$$
F(w)=-\mu^\top w+\frac{\gamma}{2}w^\top\Sigma w,
\qquad w\geq 0,\quad \mathbf{1}^\top w=1.
$$

The fitted portfolio minimizes

$$
-\widehat\mu_N^\top w+\frac{\gamma}{2}w^\top\widehat\Sigma_N w
+\frac{\lambda_0}{2}\|w-w_0\|_q^2,
\qquad w_0=\frac{\mathbf{1}}{d},
$$

with \(\lambda_0=\epsilon/(2R_V)\), \(R_V=\max_{w\in\Delta_d}\tfrac12\|w-w_0\|_q^2\), and \(\epsilon=\min(1,0.02\sqrt{1000/N})\) under the default configuration.

The primary evaluation metric is the **population optimality gap**, \(F(\widehat w)-F(w^*)\), alongside the improvement over equal weighting and the fraction of the attainable improvement recovered. The simulation uses known population parameters to evaluate fitted portfolios, not to fit them.

## Experimental design

| Component | Default setting |
|---|---|
| Dimensions | 100, 1,000, 5,000 |
| Norm exponents | 1.01, 1.5, 2 |
| Training distributions | Multivariate Gaussian; Student-t with 6 degrees of freedom (scaled to match covariance) |
| Population mean | Seeded permutation of annual means from 4% to 12% |
| Population covariance | Annual variance 0.04; AR(1) correlation \(0.3^{|i-j|}\) |
| Risk aversion | 5 |
| Training sizes, d = 100 or 1,000 | 20 through 1,000,000 (13 grid points) |
| Training sizes, d = 5,000 | 20; 2,000; 50,000 |
| Replications per distribution | 20 at d = 100 and 1,000; 1 at d = 5,000 |

The default run schedules 3,138 fits. The high-dimensional panels are single-replication illustrations, not statistically precise estimates of expected performance.

## Implementation

- **Streaming sufficient statistics:** chunked, mergeable empirical means and covariance accumulators; avoids retaining the entire training dataset.
- **Structured sampling:** an AR(1) filter generates correlated innovations, avoiding a dense population Cholesky multiplication for every observation.
- **Convex optimization:** a simplex active-set quadratic solver for the population reference and \(q=2\); CVXPY and Clarabel power-cone or rational-norm formulations for \(q=1.01,1.5\).
- **Numerical verification:** feasibility and objective-gap certificates, with separate empirical and population-reference tolerances.
- **Reproducibility and recovery:** deterministic random streams, parameter-hashed output directories, atomic per-fit and moment checkpoints, validation of compatible prior outputs, and a configurable wall-clock budget.

## Quick start

Use Python 3.10 or newer.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Run a small, end-to-end demonstration (one replication, two sample sizes, both distributions, all three norms):

```bash
python portfolio_study.py --dimensions 10 --sample-sizes 20 100 --replications 1 --time-limit-minutes 3 --output results_demo
```

The following plot is from the small, single-replication demonstration. It illustrates the output format, not a statistical conclusion about sample complexity.

![Small synthetic demonstration: population optimality gap versus sample size](examples/demo_population_gap.png)

The corresponding grouped values are in [examples/demo_summary.csv](examples/demo_summary.csv).

Preview the original experimental grid without fitting or sampling:

```bash
python portfolio_study.py --dry-run
```

Run the full study (30-minute default time budget):

```bash
python portfolio_study.py --time-limit-minutes 30
```

Repeating a command with the same experiment settings resumes from saved results. Increase the time budget as needed; the budget is not a guarantee that every fit finishes. Set `PORTFOLIO_THREADS` to control numerical-library threads (default: 4). Large dimensions and sample sizes can be memory- and compute-intensive: use the small demo first.

To use compatible results from an earlier run, provide its output directory with `--reuse-from PATH`. Use `--prepare-only` to import and report without fitting new portfolios.

## Outputs

Each experiment writes a parameter-hashed subdirectory under its selected output directory.

| File | Contents |
|---|---|
| `raw_results.csv` | One row per completed fit, including metrics and numerical certificates |
| `summary.csv` | Grouped results by dimension, distribution, sample size and norm; actual replication counts |
| `population_cost_vs_N.png / .pdf` | Population costs versus training sample size |
| `population_gap_vs_N.png / .pdf` | Population optimality gaps versus training sample size |
| `configuration.json` | Experiment settings |
| `reuse_manifest.json` | Prior-result import and validation audit |
| `fits/`, `references/`, `working/` | Portfolio, reference, and resumable moment/RNG checkpoints |

Completed runs write `completion.json`; time-limited partial runs write `time_budget_status.json`. A partial report is not a completed experiment.

## Checks

```bash
python -m unittest discover -s tests -v
```

The included tests cover the population covariance operator, simplex QP feasibility, and small RSAA fits with all three norm exponents.

**Validation:** All four unit tests passed, and the quick-start demonstration completed all 12 fits using Python 3.12, CVXPY 1.10.0 and Clarabel 0.11.1. The maximum reported empirical objective-gap certificate was 1.81e-10 (target: 1e-7).

## Scope and limitations

This is a simulation-based coding sample. It does not use market data or constitute an investment recommendation. The script includes a theorem-related base-condition diagnostic, but no theorem statement, proof, or manuscript is bundled; the numerical experiment alone does not establish a sample-complexity theorem. Full-scale historical outputs were not supplied with the source, so no full-grid results, timings or plots are claimed here. The small demonstration above is a software validation, not a full-scale research result.
