"""
    EcologicalDistributionModels

Statistical species distribution modelling (SDM), point-process MaxEnt equivalence,
integrated presence-only/presence–absence models, detection-corrected occupancy SDMs,
joint species distribution models (GLLVMs), spatial/environmental block cross-validation,
climate novelty surfaces (MESS, Mahalanobis), range dynamics, and decision-analysis
bridges for the `ecorecipes` ecosystem.

Provides:
- **Spatial grids & datasets**: [`EnvironmentalGrid`](@ref) (implementing
  `EcologicalInterfaces.AbstractSpatialDomain` with presheaf restriction
  [`restrict_grid`](@ref) and upscaling [`coarsen_grid`](@ref)),
  [`OccurrenceDataset`](@ref), [`SpatialPrediction`](@ref), [`extract_covariates`](@ref),
  [`background_quadrature`](@ref), and [`spatial_thin`](@ref).
- **Point-process & MaxEnt models**: [`FeatureSpec`](@ref), [`fit_ippp`](@ref),
  [`fit_maxent`](@ref) (verifying Renner & Warton 2013 exact equivalence),
  [`predict_intensity`](@ref), [`predict_suitability`](@ref), and [`spatial_predict`](@ref).
- **Presence–absence, Integrated & Occupancy SDMs**: [`fit_pa_sdm`](@ref) (`:logit` /
  `:cloglog` with offsets), [`fit_isdm`](@ref) (Fithian et al. 2015 / Isaac et al. 2020
  joint PO + PA likelihood with [`bias_corrected_suitability`](@ref)), and
  [`fit_occupancy_sdm`](@ref) (Kéry et al. 2010 detection-corrected spatial occupancy).
- **Joint Species Distribution Models (GLLVM)**: [`fit_jsdm`](@ref) (`:bernoulli` /
  `:poisson` Gaussian variational approximation), [`environmental_correlation`](@ref),
  [`residual_correlation`](@ref), [`species_richness_predict`](@ref), and
  [`cooccurrence_summary`](@ref).
- **Spatial CV, Extrapolation & Range Dynamics**: [`spatial_block_folds`](@ref),
  [`environmental_block_folds`](@ref), [`buffered_loo_folds`](@ref),
  [`cross_validate_sdm`](@ref), [`roc_auc`](@ref), [`pr_auc`](@ref), [`tss`](@ref),
  [`brier_score`](@ref), [`continuous_boyce_index`](@ref), [`calibration_slope`](@ref),
  [`mess_surface`](@ref), [`mahalanobis_novelty`](@ref), [`niche_overlap`](@ref),
  [`range_metrics`](@ref), [`permutation_importance`](@ref), [`response_curve`](@ref), and
  [`SDMEnsemble`](@ref).
- **Optional weak-dependency extensions**: [`fit_gam_sdm`](@ref) (`GAM.jl`),
  [`fit_bart_sdm`](@ref) (`BayesianAdditiveRegressionTrees.jl`),
  [`spatial_outcome_table`](@ref) / [`sdm_decision_problem`](@ref) (`DecisionAnalysis.jl`),
  `ResilienceCore.derivation_ledger` / `coarsening_bound` (`ResilienceCore.jl`), and
  [`from_raster_stack`](@ref) / [`to_raster_stack`](@ref) (`Rasters.jl`).

Strictly Catlab-free core (ADR 0009).
"""
module EcologicalDistributionModels

using Distributions: Chisq, Normal, Poisson, ccdf, quantile
using EcologicalInterfaces: EcologicalInterfaces, NoIntervention, apply_action,
                            draw_weights, no_intervention, outcome, parameter_draws,
                            simulate, spatial_crs, spatial_extent, spatial_resolution,
                            with_parameters
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal, I, SymTridiagonal, Symmetric, diag, dot, eigen, inv, norm,
                     qr, svd
using LogExpFunctions: log1pexp, logaddexp, logistic, logit
using Logging: @warn
using Optim: Optim
using Random: AbstractRNG, Xoshiro, randperm
using SpecialFunctions: erfc, loggamma
using Statistics: cov, mean, median, std, var
using StatsAPI: StatsAPI
using StatsBase: corspearman, tiedrank
using Tables: Tables

# Errors & root abstraction
export DistributionModelError, SpatialDomainError, ExtrapolationError, FittingError,
       MissingSDMExtensionError
export AbstractSDM

# Spatial grids, datasets & predictions
export EnvironmentalGrid, OccurrenceDataset, SpatialPrediction
export extract_covariates, restrict_grid, coarsen_grid, grid_to_table,
       background_quadrature, spatial_thin

# Feature engineering
export FeatureSpec, build_feature_spec, transform_features, feature_names

# IPPP & MaxEnt
export IPPPModel, MaxEntModel, fit_ippp, fit_maxent
export predict_intensity, predict_suitability, spatial_predict

# Presence-absence, Integrated SDM & Occupancy-SDM
export PresenceAbsenceSDM, fit_pa_sdm
export IntegratedSDM, fit_isdm, simulate_isdm, bias_corrected_suitability
export OccupancySDM, fit_occupancy_sdm, simulate_occupancy_sdm

# Joint Species Distribution Model (JSDM / GLLVM)
export JSDMModel, fit_jsdm, simulate_jsdm
export environmental_correlation, residual_correlation, species_richness_predict,
       cooccurrence_summary

# Evaluation, Spatial CV, Extrapolation, Range Dynamics & Ensembles
export CVResult, MESSResult, SDMEnsemble
export spatial_block_folds, environmental_block_folds, buffered_loo_folds,
       cross_validate_sdm
export roc_auc, pr_auc, tss, brier_score, continuous_boyce_index, calibration_slope
export mess_surface, mahalanobis_novelty, niche_overlap, range_metrics
export permutation_importance, response_curve

# Ecosystem adapter & weak-dependency extension stubs
export SpatialManagementProblem
export fit_gam_sdm, fit_bart_sdm, spatial_outcome_table, sdm_decision_problem,
       from_raster_stack, to_raster_stack

include("errors.jl")
include("utils.jl")
include("spatial.jl")
include("features.jl")
include("ippp_maxent.jl")
include("pa_and_isdm.jl")
include("jsdm.jl")
include("evaluation.jl")
include("interfaces.jl")

end # module EcologicalDistributionModels
