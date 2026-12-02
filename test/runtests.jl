using Test
using Distributions: Poisson
using EcologicalDistributionModels
using EcologicalInterfaces: EcologicalInterfaces
using LinearAlgebra: diag
using Random: Xoshiro
using SpecialFunctions: SpecialFunctions
using Statistics: cor, mean, std
using StatsAPI: StatsAPI
using Tables: Tables

# Check unloaded-extension errors BEFORE loading weak-dependency packages!
@testset "Unloaded extension stubs throw MissingSDMExtensionError" begin
    @test_throws MissingSDMExtensionError fit_gam_sdm(zeros(2, 1), [0.0, 1.0])
    @test_throws MissingSDMExtensionError fit_bart_sdm(zeros(2, 1), [0.0, 1.0])
    @test_throws MissingSDMExtensionError spatial_outcome_table(nothing, nothing, [:a])
    @test_throws MissingSDMExtensionError sdm_decision_problem(nothing, nothing, [:a])
    @test_throws MissingSDMExtensionError from_raster_stack(nothing)
    @test_throws MissingSDMExtensionError to_raster_stack(nothing)
end

@testset "EcologicalDistributionModels.jl" begin
    include("test_aqua.jl")
    include("test_jet.jl")
    include("test_docstrings.jl")
    include("test_spatial_and_features.jl")
    include("test_models.jl")
    include("test_evaluation.jl")

    # Load weak-dependency packages for extension, algebraic-law, and R-validation tests
    using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
    using DecisionAnalysis: DecisionAnalysis
    using GAM: GAM
    using ResilienceCore: ResilienceCore

    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
end
