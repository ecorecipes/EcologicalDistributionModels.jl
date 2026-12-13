# EcologicalDistributionModels.jl

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://ecorecipes.github.io/EcologicalDistributionModels.jl/dev/)

Statistical species distribution modelling (SDM) for the `ecorecipes` Julia 1.13 ecosystem:

- **Spatial grids & presheaf operations:** `EnvironmentalGrid` (`EcologicalInterfaces.AbstractSpatialDomain`), `extract_covariates` (`:nearest` / `:bilinear`), `restrict_grid`, `coarsen_grid`, `background_quadrature`, `OccurrenceDataset`, `spatial_thin`, and `FeatureSpec`.
- **Point-process & MaxEnt SDMs:** `fit_ippp` (Berman–Turner / Renner–Warton quadrature) and `fit_maxent` (Phillips et al. 2006, 2017) with exact mathematical equivalence, exact `ForwardDiff` Hessian standard errors, and `spatial_predict`.
- **Presence–absence, Integrated & Occupancy SDMs:** `fit_pa_sdm` (`:logit` / `:cloglog` + offsets), `fit_isdm` (Fithian et al. 2015 / Isaac et al. 2020 joint PO + PA likelihood with `bias_corrected_suitability`), and `fit_occupancy_sdm` (Kéry et al. 2010 detection-corrected spatial occupancy).
- **Joint Species Distribution Models (GLLVMs):** `fit_jsdm` (`:bernoulli` / `:poisson` Gaussian variational approximation), `environmental_correlation`, `residual_correlation`, `species_richness_predict`, and `cooccurrence_summary`.
- **Spatial CV, Extrapolation & Range Dynamics:** `spatial_block_folds`, `environmental_block_folds`, `buffered_loo_folds`, `cross_validate_sdm`, `roc_auc`, `pr_auc`, `tss`, `brier_score`, `continuous_boyce_index`, `calibration_slope`, `mess_surface`, `mahalanobis_novelty`, `niche_overlap`, `range_metrics`, `permutation_importance`, `response_curve`, and `SDMEnsemble`.
- **Optional weak-dependency extensions:** `GAM.jl` (`fit_gam_sdm`), `BayesianAdditiveRegressionTrees.jl` (`fit_bart_sdm`), `DecisionAnalysis.jl` (`spatial_outcome_table`, `sdm_decision_problem`), `ResilienceCore.jl` (`derivation_ledger`, `coarsening_bound`), and `Rasters.jl` (`from_raster_stack`, `to_raster_stack`).

Strictly Catlab-free core (ADR 0009). Licensed under the MIT License.

## Installation

`EcologicalDistributionModels.jl` requires Julia 1.13 or later. Install via [EcorecipesRegistry](https://github.com/ecorecipes/EcorecipesRegistry):

```julia
using Pkg
Pkg.Registry.add(url="https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("EcologicalDistributionModels")
```

## Quick Start

Fit equivalent Inhomogeneous Poisson Point Process (`fit_ippp`) and MaxEnt (`fit_maxent`) models on an `EnvironmentalGrid`:

```julia
using EcologicalDistributionModels, Random

xs = collect(0.5:1.0:19.5)
ys = collect(0.5:1.0:19.5)
temp = [16.0 - 0.3 * ys[i] for i in eachindex(ys), j in eachindex(xs)]
precip = [700.0 + 25.0 * xs[j] for i in eachindex(ys), j in eachindex(xs)]
grid = EnvironmentalGrid(xs, ys, (; temp, precip))

quad = background_quadrature(grid; layers=[:temp, :precip])
rng = Xoshiro(1)
log_lam = [-1.5 - 0.15 * (quad.covariates[q, 1] - 12.0)^2 for q in axes(quad.covariates, 1)]
probs = exp.(log_lam) ./ sum(exp.(log_lam))
pres_idx = [findfirst(≥(rand(rng)), cumsum(probs)) for _ in 1:80]
X_pres = quad.covariates[pres_idx, :]

ippp = fit_ippp(X_pres, quad.covariates, quad.weights;
                classes=[:linear, :quadratic], covariate_names=[:temp, :precip])
maxent = fit_maxent(X_pres, quad.covariates, quad.weights;
                    classes=[:linear, :quadratic], covariate_names=[:temp, :precip])
maximum(abs.(ippp.beta .- maxent.beta))
```

## Tutorials & Documentation

Browse the [online documentation](https://ecorecipes.github.io/EcologicalDistributionModels.jl/dev/) or read the three rendered Quarto tutorials:

1. [MaxEnt as an Inhomogeneous Poisson Point Process, Climate Novelty, and Range Shifts](https://github.com/ecorecipes/EcologicalDistributionModels.jl/blob/main/vignettes/01_ippp_maxent_equivalence/01_ippp_maxent_equivalence.md)
2. [Integrated Species Distribution Modelling, GAM/BART Uncertainty, and Detection Correction](https://github.com/ecorecipes/EcologicalDistributionModels.jl/blob/main/vignettes/02_ecology_integrated_sdm/02_ecology_integrated_sdm.md)
3. [Joint Species Distribution Modelling, Spatial Block Cross-Validation, and Corridor Decisions](https://github.com/ecorecipes/EcologicalDistributionModels.jl/blob/main/vignettes/03_ecology_jsdm_and_spatial_cv/03_ecology_jsdm_and_spatial_cv.md)

To run the tutorials from a clone of the repository, activate the `vignettes/` environment (`julia --project=vignettes -e 'using Pkg; Pkg.instantiate()'`).
