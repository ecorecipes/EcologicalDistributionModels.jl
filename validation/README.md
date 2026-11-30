# Validation against R and Python reference software

Cross-language verification of `EcologicalDistributionModels.jl` against established CRAN
R packages and independent Python (`numpy` + `scipy`) implementations written directly
from published textbook equations.

The validation scripts (`sdm_reference.R`, `scipy_sdm_reference.py`) write
provenance-stamped JSON fixtures under `test/fixtures/validation/`. The Julia test suite
(`test/test_validation.jl`) reads only those JSON fixtures, so `Pkg.test()` remains 100%
pure Julia with zero R or Python runtime dependency.

## Licensing and GPL boundary

Several R reference packages (`maxnet`, `dismo`, `ecospat`, `pROC`, `PresenceAbsence`,
`gllvm`, `mgcv`) are licensed under the GPL, whereas `EcologicalDistributionModels.jl` is
licensed under the MIT License. **No GPL source code is read, copied, or translated into
this repository.** Every algorithm in `src/` and `ext/` is implemented cleanly from the
published mathematical papers and verified strictly against public numerical outputs via
JSON fixtures. The classic 1975 Dutch hunting-spider abundance and habitat tables
(van der Aart & Smeenk-Enserink 1975, *Netherlands Journal of Zoology* 25:1–45) are
transcribed with full citation.

## Versions used

- **Julia:** 1.13.4 (`EcologicalDistributionModels.jl` 0.1.0, `GAM.jl` 0.3.0)
- **R:** 4.6.0 (2026-04-24), `stats` 4.6.0, `maxnet` 0.1.4 (`glmnet` 5.2), `dismo` 1.3.16,
  `ecospat` 4.1.4, `pROC` 1.19.1, `PresenceAbsence` 1.1.11, `gllvm` 2.0.15, `mgcv` 1.9.4,
  `mvabund` 4.2.8, `jsonlite` 2.0.0
- **Python:** 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1

## Side-by-side comparison tables

### R reference suite (`validation/sdm_reference.R` -> `r_sdm_reference.json`)

| Quantity | Reference package | Ours | Reference | Max diff / Corr |
|:--|:--|--:|--:|--:|
| PA GLM (`:logit`), 3 coefs | `stats::glm` | exact MLE | exact MLE | max diff `1.7e-12` |
| PA GLM (`:logit`), SEs & logLik | `stats::glm` | `-46.79642` | `-46.79642` | SE `1.2e-7`; ll `3.8e-13` |
| PA GLM (`:cloglog` + offset), 3 coefs | `stats::glm` (`eps=1e-12`) | exact MLE | exact MLE | max diff `2.1e-7` |
| PA GLM (`:cloglog` + offset), logLik | `stats::glm` | `-55.53438` | `-55.53438` | diff `1.4e-13` |
| PA GLM (`:cloglog` + offset), SEs | `stats::glm` | observed Hessian | expected Fisher | max diff `6.6e-3` (Finding 1) |
| ROC-AUC (continuous scores) | `pROC::auc` | `0.8788571` | `0.8788571` | diff `4.3e-14` |
| ROC-AUC (tied scores) | `pROC::auc` | `0.8200000` | `0.8200000` | diff `0.0` |
| Sensitivity, specificity, TSS @ 0.5 | `PresenceAbsence` | `0.5885714` | `0.5885714` | diff `2.9e-14` |
| MESS (20 cells x 3 covariates) | `dismo::mess` | 60 sims + 20 RMESS | 60 sims + 20 RMESS | max diff `3.2e-12` |
| Continuous Boyce Index (strong niche) | `ecospat::ecospat.boyce` | `0.9321` | `0.933` (rounded) | diff `9e-4` (Finding 2) |
| Continuous Boyce Index (flat niche) | `ecospat::ecospat.boyce` | `-0.3272` | `-0.328` (rounded) | diff `8e-4` (Finding 2) |
| MaxEnt linear (`betas`, `cloglog`, `entropy`) | `maxnet::maxnet` (`regmult=1e-4`) | unpenalised MLE | L1 `1e-4` | `beta` `5.3e-4`; `cloglog` `2.7e-4` |
| GAM SDM (`:logit`, REML, `k=8`, `bs=:tp`) | `mgcv::gam` | ll `-91.1014` | ll `-91.0085` | pred `4.5e-3`; SE `1.4e-3` |
| JSDM Poisson VA (1975 Dutch spiders, $q=2$) | `gllvm::gllvm` (`n.init=5`) | ll `-547.2718` | ll `-547.2701` | ll diff `1.7e-3`; `r(B_10)=1.000`; `r(R_env)=0.9975`; `r(R_res)=1.000` |
| JSDM Probit VA ($n=80, S=8, q=2$) | `gllvm::gllvm` (VA & LA) | ll `-326.6019` | VA `-370.25`; LA `-313.92` | `r(B)=0.9815`; `r(R_res vs LA)=0.905` (Finding 3) |

### Python / SciPy reference suite (`validation/scipy_sdm_reference.py` -> `py_sdm_reference.json`)

| Quantity | Reference method | Max absolute difference |
|:--|:--|--:|
| IPPP Berman–Turner MLE (`coef`, `se`, `loglik`) | `scipy.optimize.minimize` (BFGS) | `coef` `4.5e-8`; `se` `3.5e-6` |
| Exact IPPP–MaxEnt equivalence (`lambda_ippp = m * lambda_maxent`) | exact theorem check | `max \|beta_IPPP - beta_MaxEnt\| = 9.7e-14` |
| MaxEnt predictions (`cloglog`, `logistic`, `raw`, `relative`, `entropy`) | direct Gibbs formulas | `< 1e-7` |
| Integrated SDM (`fit_isdm`: PO + PA joint MLE, SEs, logLik, bias-corrected) | `scipy.optimize.minimize` | `coef` `3.2e-7`; `se` `3.2e-5`; `ll` `1.6e-11` |
| Occupancy-SDM (`fit_occupancy_sdm` with missing visits) | `scipy.optimize.minimize` | `coef` `8.2e-8`; `se` `9.4e-6`; `ll` `1.4e-13` |
| PR-AUC (average precision, tied thresholds) | independent Python loop | `0.0` |
| Optimal TSS & threshold | independent Python loop | `0.0` |
| Brier score | `numpy.mean` | `5.6e-17` |
| Schoener's $D$ & Warren's $I$ | independent `numpy` formulas | `0.0` / `0.0` |
| Mahalanobis novelty distances & $\chi^2_p$ p-values | `numpy.linalg.inv` + `scipy.stats.chi2.sf` | dist `1.1e-15`; p-val `4.4e-16` |

## Findings and numerical notes

1. **Observed vs expected Fisher information for non-canonical GLM links (`:cloglog`).**
   For the canonical `:logit` link, the observed negative Hessian $-\nabla^2 \ell(\hat{\theta})$
   (computed via `ForwardDiff.hessian`) is algebraically identical to the expected Fisher
   information $X^\top W X$ used by `R stats::glm`'s IRLS, and standard errors match to
   `1.2e-7`. For the non-canonical `:cloglog` link, the observed Hessian and expected
   Fisher information differ by an $O(n^{-1/2})$ residual curvature term (`~0.0066` at
   $n = 120$); both are consistent asymptotic variance estimators (Efron & Hinkley 1978).
   Additionally, R's default `glm` deviance stopping criterion (`epsilon = 1e-8`) halted
   `~1.3e-5` from the true cloglog MLE; tightening `glm.control(epsilon = 1e-12)` reduced
   the coefficient gap to `2.1e-7`, and adding a `NewtonTrustRegion` polish step in
   `src/utils.jl` ensured full machine-precision convergence on our side.
2. **Continuous Boyce Index rounding in `ecospat`.**
   `ecospat::ecospat.boyce` rounds its returned `$cor` value to 3 decimal places
   (`round(..., 3)`), whereas `continuous_boyce_index` returns full `Float64` precision.
   Agreement is within `0.001` on both discriminative (`0.9321` vs `0.933`) and flat
   (`-0.3272` vs `-0.328`) test cases.
3. **JSDM Gaussian variational approximation vs `gllvm` (`Poisson` and `Probit`).**
   - On the 1975 Dutch hunting-spider counts, `gllvm` with a single start (`n.init = 1`)
     converged to a local optimum (`logLik = -556.6325`) with non-positive-definite Hessian
     warnings, whereas `fit_jsdm` reached `-547.2718` on a single start. Running `gllvm`
     with `n.init = 5` reaches the exact same global VA optimum (`-547.2701`, difference
     `0.0017`), with correlation `1.0000` on the 10 common species' slopes, `0.9975` on
     $R_{\mathrm{env}}$, and `1.0000` on $R_{\mathrm{res}}$.
   - For binary `:probit` communities, `gllvm(..., method = "VA")` uses Albert–Chib
     auxiliary-variable mean-field factorisation $q(z, u) = q(z) q(u)$ (`logLik = -370.25`),
     whereas `fit_jsdm` collapses $z$ analytically via $\log \Phi$ and evaluates
     $\mathbb{E}_{q(u)}[\log \Phi(\cdot)]$ via exact 15-point Gauss–Hermite quadrature
     (`logLik = -326.60`), giving a strictly tighter variational lower bound closer to
     `gllvm`'s Laplace marginal likelihood (`-313.92`) with `r(B) = 0.9815` and
     `r(R_res vs LA) = 0.905`.

## How to reproduce

From the package root:

```sh
Rscript validation/sdm_reference.R
../DecisionAnalysis.jl/validation/.venv/bin/python validation/scipy_sdm_reference.py
julia +1.13 --project -e 'using Pkg; Pkg.test()'
```
