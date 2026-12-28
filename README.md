# qsp-submodel

Submodel-based Bayesian inference (MCMC/SVI and Neural Posterior Estimation) for calibrating quantitative systems pharmacology (QSP) parameter priors from structured `SubmodelTarget` YAML specifications (`maple-qsp`).

## Overview

`qsp-submodel` turns mechanistic, literature-backed submodel targets into empirical marginal prior distributions and Gaussian-copula dependence blocks for downstream whole-model QSP calibration:

- **`submodel.inference`**: NumPyro MCMC/SVI and `sbi` Neural Posterior Estimation (NPE) inference over connected submodel components.
- **`submodel.aggregate` & `submodel.prior`**: Aggregates component posteriors into empirical quantile marginals and nonzero Gaussian-copula blocks.
- **`submodel.comparison` & `submodel.ppc_audit`**: Compares inference engines and runs posterior predictive checks.
- **`submodel.freshness` & `submodel.refit_check`**: Content-hash freshness tracking to detect stale components when targets or code change.
- **`submodel.parameter_groups` & `submodel.parameterizer`**: Hierarchical partial pooling across parameter families and prior export.

## Installation

Requires Python 3.11+.

```bash
pip install -e .
```

Optional extras:

- `pip install -e ".[fit]"` — NumPyro/JAX/Diffrax MCMC & SVI backend
- `pip install -e ".[npe]"` — PyTorch/`sbi` Neural Posterior Estimation backend
- `pip install -e ".[plots]"` — Matplotlib diagnostic plotting
- `pip install -e ".[dev]"` — `pytest` test suite

## Testing

```bash
pytest
```

## License

MIT License (see [LICENSE](LICENSE)).
