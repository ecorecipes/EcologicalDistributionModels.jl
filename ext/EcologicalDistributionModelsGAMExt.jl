"""
    EcologicalDistributionModelsGAMExt

Weak-dependency extension bridging `EcologicalDistributionModels.jl` and `GAM.jl` for
penalised-spline Generalised Additive Species Distribution Models ([`fit_gam_sdm`](@ref)).
"""
module EcologicalDistributionModelsGAMExt

using EcologicalDistributionModels: EcologicalDistributionModels, AbstractSDM,
                                    ExtrapolationError, _check_finite_matrix,
                                    _check_finite_vector, _clean_names, _cloglog_inv,
                                    _fmt_num
using EcologicalInterfaces: EcologicalInterfaces
using GAM: GAM
using LogExpFunctions: logistic
using Random: AbstractRNG
using StatsAPI: StatsAPI
using Tables: Tables

const _GAM_CONTROL = GAM.gam_control(; epsilon=1e-11, outer_maxit=2000)

"""
    GAMSDM <: AbstractSDM

Fitted Generalised Additive Species Distribution Model wrapping a `GAM.GamModel`
(binomial family with `:logit` or `:cloglog` link).

Construct via `fit_gam_sdm`.
"""
struct GAMSDM <: AbstractSDM
    model::GAM.GamModel
    covariate_names::Vector{Symbol}
    link::Symbol
    k::Int
    method::Symbol
    bs::Symbol
    n_obs::Int
    coef_override::Union{Nothing,Vector{Float64}}
end

function _clean_gam_param_names(raw::AbstractVector{<:AbstractString})
    seen = Dict{Symbol,Int}()
    out = Vector{Symbol}(undef, length(raw))
    for (i, s0) in enumerate(raw)
        s = lowercase(replace(strip(s0), r"[^A-Za-z0-9_]+" => "_"))
        s = strip(s, '_')
        isempty(s) && (s = "coef_$i")
        isdigit(first(s)) && (s = "c_" * s)
        sym = Symbol(s)
        cnt = get(seen, sym, 0) + 1
        seen[sym] = cnt
        out[i] = cnt == 1 ? sym : Symbol(sym, :_, cnt)
    end
    return out
end

function _gam_newdata_table(X::Matrix{Float64}, names::Vector{Symbol})
    cols = Tuple(Vector{Float64}(X[:, j]) for j in eachindex(names))
    return NamedTuple{Tuple(names)}(cols)
end

function _fit_gam_sdm(X::AbstractMatrix, y::AbstractVector;
                      covariate_names=nothing, link::Symbol=:logit,
                      k::Integer=10, method::Symbol=:REML, bs::Symbol=:tp,
                      weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                      offset::Union{Nothing,AbstractVector{<:Real}}=nothing)
    link in (:logit, :cloglog) ||
        throw(ArgumentError("link must be :logit or :cloglog, got :$link"))
    Xf = _check_finite_matrix(X, :X)
    yf = _check_finite_vector(y, :y)
    n, p = size(Xf)
    length(yf) == n ||
        throw(ArgumentError("y length ($(length(yf))) must match X rows ($n)"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only binary 0/1 observations"))
    cnames = _clean_names(covariate_names, p, "x")
    terms = GAM.StatsModels.AbstractTerm[]
    for j in 1:p
        distinct = length(unique(view(Xf, :, j)))
        if distinct > 3
            kj = max(3, min(Int(k), distinct - 1))
            push!(terms, GAM.SmoothTerm(GAM.s(cnames[j]; k=kj, bs=bs)))
        else
            push!(terms, GAM.term(cnames[j]))
        end
    end
    formula = GAM.term(:y) ~ reduce(+, terms)
    tbl = merge((; y=yf), _gam_newdata_table(Xf, cnames))
    link_obj = link === :logit ? GAM.LogitLink() : GAM.CloglogLink()
    w_arg = weights === nothing ? nothing : Float64.(collect(weights))
    o_arg = offset === nothing ? nothing : Float64.(collect(offset))
    m = GAM.gam(formula, tbl; family=GAM.Binomial(), link=link_obj, method=method,
                weights=w_arg, offset=o_arg, control=_GAM_CONTROL)
    return GAMSDM(m, cnames, link, Int(k), method, bs, n, nothing)
end

EcologicalDistributionModels._model_covariate_names(m::GAMSDM) = m.covariate_names

function EcologicalDistributionModels.predict_suitability(m::GAMSDM, X::AbstractMatrix;
                                                          type::Symbol=:response,
                                                          offset::Union{Nothing,
                                                                        AbstractVector{<:Real}}=nothing,
                                                          se::Bool=false)
    eff_type = type in (:cloglog, :logistic) ? :response : type
    eff_type in (:response, :link) ||
        throw(ArgumentError("type must be :response or :link, got :$type"))
    Xf = _check_finite_matrix(X, :X)
    size(Xf, 2) == length(m.covariate_names) ||
        throw(ExtrapolationError(:X, size(Xf, 2),
                                 "expected $(length(m.covariate_names)) covariates, got $(size(Xf, 2))"))
    newdata = _gam_newdata_table(Xf, m.covariate_names)
    o_arg = offset === nothing ? nothing : Float64.(collect(offset))
    if m.coef_override !== nothing
        Xp = GAM.lpmatrix(m.model, newdata)
        η = Xp * m.coef_override
        o_arg !== nothing && (η .+= o_arg)
        vals = if eff_type === :link
            η
        elseif m.link === :logit
            logistic.(η)
        else
            _cloglog_inv.(η)
        end
        if se
            return vals, zeros(length(vals))
        end
        return vals
    end
    return GAM.predict(m.model, newdata; type=eff_type, se=se, offset=o_arg)
end

function EcologicalDistributionModels._apply_param_draw(m::GAMSDM, θ::NamedTuple)
    syms = _clean_gam_param_names(GAM.coefnames(m.model))
    β = copy(GAM.coef(m.model))
    for (j, sym) in enumerate(syms)
        if hasproperty(θ, sym)
            β[j] = Float64(getproperty(θ, sym))
        end
    end
    return GAMSDM(m.model, m.covariate_names, m.link, m.k, m.method, m.bs, m.n_obs, β)
end

function EcologicalInterfaces.parameter_draws(m::GAMSDM; n_draws::Integer=1000,
                                              seed::Integer=1,
                                              rng::Union{Nothing,AbstractRNG}=nothing,
                                              unconditional::Bool=false)
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    use_seed = rng === nothing ? Int(seed) : Int(rand(rng, 1:1_000_000_000))
    draws = GAM.posterior_samples(m.model; n=nd, seed=use_seed, unconditional)
    syms = _clean_gam_param_names(GAM.coefnames(m.model))
    return NamedTuple{Tuple(syms)}(Tuple(Vector{Float64}(draws[:, j])
                                         for j in eachindex(syms)))
end

function StatsAPI.coef(m::GAMSDM)
    return m.coef_override === nothing ? copy(GAM.coef(m.model)) :
           copy(m.coef_override)
end
StatsAPI.vcov(m::GAMSDM) = copy(GAM.vcov(m.model))
StatsAPI.stderror(m::GAMSDM) = copy(GAM.stderror(m.model))
StatsAPI.loglikelihood(m::GAMSDM) = Float64(GAM.loglikelihood(m.model))
StatsAPI.aic(m::GAMSDM) = Float64(GAM.aic(m.model))
StatsAPI.aicc(m::GAMSDM) = Float64(GAM.aicc(m.model))
StatsAPI.nobs(m::GAMSDM) = m.n_obs

function Base.show(io::IO, ::MIME"text/plain", m::GAMSDM)
    println(io, "GAMSDM (link=:", m.link, ", method=:", m.method, ", bs=:", m.bs, ", n=",
            m.n_obs, ")")
    print(io, "  logLik = ", _fmt_num(StatsAPI.loglikelihood(m); digits=3), ", EDF = ",
          _fmt_num(GAM.model_edf(m.model); digits=2), ", AIC = ",
          _fmt_num(StatsAPI.aic(m); digits=2), ", covariates: ",
          join(string.(m.covariate_names), ", "))
    return nothing
end

end # module EcologicalDistributionModelsGAMExt
