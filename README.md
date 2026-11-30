# EcologicalDistributionModels.jl

Statistical species distribution modelling (SDM) for the `ecorecipes` Julia ecosystem:

- **Spatial grids & presheaf operations:** `EnvironmentalGrid` (`EcologicalInterfaces.AbstractSpatialDomain`), `extract_covariates` (`:nearest` / `:bilinear`), `restrict_grid`, `coarsen_grid`, `background_quadrature`, `OccurrenceDataset`, `spatial_thin`, and `FeatureSpec`.
- **Point-process & MaxEnt SDMs:** `fit_ippp` (Berman–Turner / Renner–Warton quadrature) and `fit_maxent` (Phillips et al. 2006, 2017) with exact mathematical equivalence, exact `ForwardDiff` Hessian standard errors, and `spatial_predict`.
- **Presence–absence, Integrated & Occupancy SDMs:** `fit_pa_sdm` (`:logit` / `:cloglog` + offsets), `fit_isdm` (Fithian et al. 2015 / Isaac et al. 2020 joint PO + PA likelihood with `bias_corrected_suitability`), and `fit_occupancy_sdm` (Kéry et al. 2010 detection-corrected spatial occupancy).
- **Joint Species Distribution Models (GLLVMs):** `fit_jsdm` (`:bernoulli` / `:poisson` Gaussian variational approximation), `environmental_correlation`, `residual_correlation`, `species_richness_predict`, and `cooccurrence_summary`.
- **Spatial CV, Extrapolation & Range Dynamics:** `spatial_block_folds`, `environmental_block_folds`, `buffered_loo_folds`, `cross_validate_sdm`, `roc_auc`, `pr_auc`, `tss`, `brier_score`, `continuous_boyce_index`, `calibration_slope`, `mess_surface`, `mahalanobis_novelty`, `niche_overlap`, `range_metrics`, `permutation_importance`, `response_curve`, and `SDMEnsemble`.
- **Optional weak-dependency extensions:** `GAM.jl` (`fit_gam_sdm`), `BayesianAdditiveRegressionTrees.jl` (`fit_bart_sdm`), `DecisionAnalysis.jl` (`spatial_outcome_table`, `sdm_decision_problem`), `ResilienceCore.jl` (`derivation_ledger`, `coarsening_bound`), and `Rasters.jl` (`from_raster_stack`, `to_raster_stack`).

Strictly Catlab-free core (ADR 0009). Licensed under the MIT License.
