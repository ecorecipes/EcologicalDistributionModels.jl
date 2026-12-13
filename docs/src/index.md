# EcologicalDistributionModels.jl

Statistical species distribution modelling (SDM), point-process MaxEnt equivalence,
integrated presence-only/presence–absence models, detection-corrected occupancy SDMs,
joint species distribution models (GLLVMs), spatial and environmental block
cross-validation, climate novelty diagnostics, range-shift metrics, and decision-analysis
bridges for the `ecorecipes` Julia ecosystem.

## Installation

`EcologicalDistributionModels.jl` requires Julia 1.13 or later. Install via [EcorecipesRegistry](https://github.com/ecorecipes/EcorecipesRegistry):

```julia
using Pkg
Pkg.Registry.add(url="https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("EcologicalDistributionModels")
```

## Tutorials & Case Studies

1. [MaxEnt as an Inhomogeneous Poisson Point Process, Climate Novelty, and Range Shifts](tutorials/01_ippp_maxent_equivalence.md)
2. [Integrated Species Distribution Modelling, GAM/BART Uncertainty, and Detection Correction](tutorials/02_ecology_integrated_sdm.md)
3. [Joint Species Distribution Modelling, Spatial Block Cross-Validation, and Corridor Decisions](tutorials/03_ecology_jsdm_and_spatial_cv.md)

## Design principles

- **Exact automatic differentiation & Hessian inference:** every parametric likelihood
  (`fit_ippp`, `fit_maxent`, `fit_pa_sdm`, `fit_isdm`, `fit_occupancy_sdm`) uses exact
  `ForwardDiff` gradients and Hessians, and `fit_jsdm` uses exact analytic Gaussian
  variational gradients verified against finite differences.
- **Reproducible by construction:** immutable model and grid types, frozen training feature
  standardisation for out-of-sample climate projection, and seeded `Random.Xoshiro` random
  number streams throughout.
- **Lean hard dependencies with optional ecosystem extensions:** `GAM.jl`,
  `BayesianAdditiveRegressionTrees.jl`, `DecisionAnalysis.jl`, `ResilienceCore.jl`, and
  `Rasters.jl` load on demand as Julia package extensions with zero precompilation method
  overwrites.

## Model families

| Model | Constructor | Ecological data design | Key references |
|:--|:--|:--|:--|
| Inhomogeneous Poisson Point Process | [`fit_ippp`](@ref) | Presence-only + quadrature grid | Berman & Turner (1992); Renner & Warton (2013) |
| Maximum Entropy (MaxEnt) | [`fit_maxent`](@ref) | Presence-only + background quadrature | Phillips et al. (2006, 2017) |
| Presence–Absence GLM | [`fit_pa_sdm`](@ref) | Binary PA + optional log-area offset | McCullagh & Nelder (1989) |
| Integrated SDM (PO + PA) | [`fit_isdm`](@ref) | Biased PO + unbiased PA surveys | Fithian et al. (2015); Isaac et al. (2020) |
| Detection-corrected Occupancy-SDM | [`fit_occupancy_sdm`](@ref) | Replicated site-by-visit histories | MacKenzie et al. (2002); Kéry et al. (2010) |
| Joint SDM (GLLVM) | [`fit_jsdm`](@ref) | Multi-species community matrix | Warton et al. (2015); Hui et al. (2017); Ovaskainen et al. (2017) |
| Penalised-spline GAM SDM | [`fit_gam_sdm`](@ref) | Nonlinear PA smooths (`using GAM`) | Wood (2017) |
| Bayesian Additive Regression Trees SDM | [`fit_bart_sdm`](@ref) | Tree-ensemble PA + posterior SD (`using BayesianAdditiveRegressionTrees`) | Chipman et al. (2010); Carlson (2020) |
