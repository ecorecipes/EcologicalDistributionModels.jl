"""
    EcologicalDistributionModelsBARTExt

Weak-dependency extension bridging `EcologicalDistributionModels.jl` and
`BayesianAdditiveRegressionTrees.jl` for Bayesian Additive Regression Trees SDMs
([`fit_bart_sdm`](@ref)) with full posterior mean and standard-deviation spatial maps.
"""
module EcologicalDistributionModelsBARTExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
using EcologicalDistributionModels: EcologicalDistributionModels, AbstractSDM,
                                    EnvironmentalGrid, ExtrapolationError,
                                    SpatialPrediction, _check_finite_matrix,
                                    _check_finite_vector, _clean_names, _fmt_num,
                                    background_quadrature
using EcologicalInterfaces: EcologicalInterfaces
using Random: AbstractRNG
using Statistics: mean, std
using StatsAPI: StatsAPI

const BART = BayesianAdditiveRegressionTrees

"""
    BARTSDM{F} <: AbstractSDM

Fitted Bayesian Additive Regression Trees Species Distribution Model wrapping a
`BayesianAdditiveRegressionTrees.BARTFit` (`:probit` / `:logit`) or `CloglogFit`
(`:cloglog`).

Construct via `fit_bart_sdm`. Calling `spatial_predict` returns both the posterior mean
suitability map (`.values`) and the pointwise posterior standard-deviation map (`.se`).
"""
struct BARTSDM{F} <: AbstractSDM
    fit::F
    covariate_names::Vector{Symbol}
    link::Symbol
    n_obs::Int
    n_draws::Int
    draw_index::Union{Nothing,Int}
end

function _fit_bart_sdm(X::AbstractMatrix, y::AbstractVector;
                       covariate_names=nothing, link::Symbol=:probit,
                       ntrees::Integer=50, nburn::Integer=200, nsave::Integer=200,
                       nthin::Integer=1, nchains::Integer=1, seed::Integer=1, kwargs...)
    link in (:probit, :logit, :cloglog) ||
        throw(ArgumentError("link must be :probit, :logit, or :cloglog, got :$link"))
    Xf = _check_finite_matrix(X, :X)
    yf = _check_finite_vector(y, :y)
    n, p = size(Xf)
    length(yf) == n ||
        throw(ArgumentError("y length ($(length(yf))) must match X rows ($n)"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only binary 0/1 observations"))
    yi = Int.(round.(yf))
    cnames = _clean_names(covariate_names, p, "x")
    nd = Int(nsave) * Int(nchains)

    if link === :cloglog
        fit = BART.bart_cloglog(Xf, yi; ntrees=Int(ntrees), nburn=Int(nburn),
                                nsave=Int(nsave), nthin=Int(nthin),
                                nchains=Int(nchains), seed=UInt64(seed), kwargs...)
        return BARTSDM(fit, cnames, link, n, nd, nothing)
    else
        out_spec = link === :probit ? BART.ProbitOutcome() : BART.LogitOutcome()
        fit = BART.bart(Xf, yi; outcome=out_spec, ntrees=Int(ntrees), nburn=Int(nburn),
                        nsave=Int(nsave), nthin=Int(nthin), nchains=Int(nchains),
                        seed=UInt64(seed), retain=:trees,
                        feature_names=String.(cnames), kwargs...)
        return BARTSDM(fit, cnames, link, n, nd, nothing)
    end
end

EcologicalDistributionModels._model_covariate_names(m::BARTSDM) = m.covariate_names

# Extract a (n_draws_total × nrows) matrix of posterior probability draws P(Y = 1 | x)
function _bart_prob_draws(m::BARTSDM{<:BART.BARTFit}, Xf::Matrix{Float64})
    arr = BART.predict(m.fit, Xf; draws=true)  # (nsave, nchains, nrows)
    ns, nc, nr = size(arr)
    return reshape(Float64.(arr), ns * nc, nr)
end

function _bart_prob_draws(m::BARTSDM{<:BART.CloglogFit}, Xf::Matrix{Float64})
    arr = BART.predict(m.fit, Xf; draws=true)  # (nsave, nchains, nrows, K)
    pos_col = findfirst(==(1), m.fit.labels)
    pos_col === nothing &&
        throw(ArgumentError("CloglogFit labels $(m.fit.labels) do not include class 1"))
    ns, nc, nr, _ = size(arr)
    return reshape(Float64.(view(arr, :, :, :, pos_col)), ns * nc, nr)
end

function EcologicalDistributionModels.predict_suitability(m::BARTSDM, X::AbstractMatrix;
                                                          type::Symbol=:response,
                                                          return_sd::Bool=false,
                                                          se::Bool=false)
    eff_type = type in (:cloglog, :logistic, :probit) ? :response : type
    eff_type === :response ||
        throw(ArgumentError("BARTSDM supports type = :response, got :$type"))
    Xf = _check_finite_matrix(X, :X)
    size(Xf, 2) == length(m.covariate_names) ||
        throw(ExtrapolationError(:X, size(Xf, 2),
                                 "expected $(length(m.covariate_names)) covariates, got $(size(Xf, 2))"))
    draws = _bart_prob_draws(m, Xf)  # ndraws x nrows
    if m.draw_index !== nothing
        d = clamp(m.draw_index, 1, size(draws, 1))
        vals = vec(draws[d, :])
        return (return_sd || se) ? (vals, zeros(length(vals))) : vals
    end
    μ = vec(mean(draws; dims=1))
    (return_sd || se) || return μ
    σ = size(draws, 1) > 1 ? vec(std(draws; dims=1)) : zeros(length(μ))
    return μ, σ
end

function EcologicalDistributionModels.spatial_predict(m::BARTSDM, grid::EnvironmentalGrid;
                                                      type::Symbol=:response,
                                                      layers::Union{Nothing,
                                                                    AbstractVector{Symbol}}=nothing,
                                                      se::Bool=true)
    req_layers = layers === nothing ? m.covariate_names : collect(Symbol, layers)
    quad = background_quadrature(grid; layers=req_layers)
    μ, σ = EcologicalDistributionModels.predict_suitability(m, quad.covariates; type,
                                                            return_sd=true)
    ny, nx = length(grid.ys), length(grid.xs)
    V = fill(NaN, ny, nx)
    S = se ? fill(NaN, ny, nx) : nothing
    @inbounds for q in eachindex(quad.indices)
        ci = quad.indices[q]
        V[ci] = μ[q]
        if S !== nothing
            S[ci] = σ[q]
        end
    end
    return SpatialPrediction(grid, V, S, :response, :BARTSDM)
end

function EcologicalDistributionModels._apply_param_draw(m::BARTSDM, θ::NamedTuple)
    d = hasproperty(θ, :bart_draw) ? Int(round(Float64(getproperty(θ, :bart_draw)))) :
        nothing
    return BARTSDM(m.fit, m.covariate_names, m.link, m.n_obs, m.n_draws, d)
end

function EcologicalInterfaces.parameter_draws(m::BARTSDM; X=nothing,
                                              n_draws::Union{Nothing,Integer}=nothing,
                                              seed::Integer=1,
                                              rng::Union{Nothing,AbstractRNG}=nothing)
    total = m.n_draws
    idxs = if n_draws === nothing
        collect(1:total)
    else
        nd = Int(n_draws)
        nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
        if nd <= total
            # Deterministic evenly spaced thinning across MCMC draws
            [clamp(round(Int, 1 + (k - 1) * (total - 1) / max(nd - 1, 1)), 1, total)
             for k in 1:nd]
        else
            [mod1(k, total) for k in 1:nd]
        end
    end
    base = (; bart_draw=Float64.(idxs))
    if X !== nothing
        Xf = _check_finite_matrix(X, :X)
        D = _bart_prob_draws(m, Xf)
        syms = Tuple(vcat([:bart_draw], [Symbol(:p_, j) for j in 1:size(Xf, 1)]))
        cols = Tuple(vcat(Any[Float64.(idxs)],
                          [Vector{Float64}(D[idxs, j]) for j in 1:size(Xf, 1)]))
        return NamedTuple{syms}(cols)
    end
    if m.fit isa BART.BARTFit
        p_draws = EcologicalInterfaces.parameter_draws(m.fit; include_sigma=false)
        sub = map(col -> Float64.(col[idxs]), p_draws)
        return merge(base, sub)
    end
    return base
end

function EcologicalInterfaces.draw_weights(m::BARTSDM;
                                           n_draws::Union{Nothing,Integer}=nothing)
    nd = n_draws === nothing ? m.n_draws : Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $nd"))
    return fill(1.0 / nd, nd)
end

StatsAPI.nobs(m::BARTSDM) = m.n_obs

function Base.show(io::IO, ::MIME"text/plain", m::BARTSDM)
    println(io, "BARTSDM (link=:", m.link, ", n=", m.n_obs, ", posterior draws=",
            m.n_draws, ")")
    print(io, "  covariates: ", join(string.(m.covariate_names), ", "))
    return nothing
end

end # module EcologicalDistributionModelsBARTExt
