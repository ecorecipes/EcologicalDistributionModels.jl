# Inhomogeneous Poisson Point Process (IPPP) and MaxEnt species distribution models.
# Implements the exact Berman-Turner / Renner & Warton (2013) quadrature likelihood and
# Phillips et al. (2006, 2017) exponential-tilting MaxEnt equivalence.

"""
    IPPPModel <: AbstractSDM

Fitted Inhomogeneous Poisson Point Process (IPPP) species distribution model with
log-intensity

```math
\\log \\lambda(s) = \\alpha + \\phi(s)^\\top \\beta
```

estimated by maximising the Berman–Turner / Renner–Warton (2013) penalised quadrature
log-likelihood

```math
\\ell(\\alpha, \\beta) = \\sum_{i=1}^m \\bigl(\\alpha + \\phi(s_i)^\\top \\beta\\bigr)
  - \\sum_{q=1}^Q w_q \\exp\\bigl(\\alpha + \\phi(s_q)^\\top \\beta\\bigr)
  - \\frac{\\lambda_2}{2}\\|\\beta\\|_2^2.
```

Construct via [`fit_ippp`](@ref).
"""
struct IPPPModel <: AbstractSDM
    alpha::Float64
    beta::Vector{Float64}
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    param_names::Vector{Symbol}
    feature_spec::FeatureSpec
    loglik::Float64
    aic::Float64
    aicc::Float64
    n_presences::Int
    n_background::Int
    lambda2::Float64
    domain_area::Float64
    log_Z::Float64
    eta_offset::Float64
    entropy::Float64
    converged::Bool
end

"""
    MaxEntModel <: AbstractSDM

Fitted Maximum Entropy (MaxEnt) presence-background species distribution model
(Phillips et al. 2006, 2017; Renner & Warton 2013) maximising the penalised exponential
tilting objective

```math
J(\\beta) = \\frac{1}{m}\\sum_{i=1}^m \\phi(s_i)^\\top \\beta
  - \\log\\Bigl(\\sum_{q=1}^Q w_q \\exp(\\phi(s_q)^\\top \\beta)\\Bigr)
  - \\frac{\\lambda_2}{2}\\|\\beta\\|_2^2.
```

Under matched regularisation ``\\lambda_{\\mathrm{IPPP}} = m \\lambda_{\\mathrm{MaxEnt}}``,
`MaxEntModel` and [`IPPPModel`](@ref) share identical feature coefficients ``\\hat{\\beta}``,
identical relative intensity surfaces, and identical profile-likelihood Fisher covariances.

Construct via [`fit_maxent`](@ref).
"""
struct MaxEntModel <: AbstractSDM
    beta::Vector{Float64}
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    param_names::Vector{Symbol}
    feature_spec::FeatureSpec
    loglik::Float64
    objective::Float64
    aic::Float64
    aicc::Float64
    n_presences::Int
    n_background::Int
    lambda2::Float64
    domain_area::Float64
    log_Z::Float64
    eta_offset::Float64
    entropy::Float64
    converged::Bool
end

struct _IPPPNegLogLik
    sum_phi_p::Vector{Float64}
    m::Float64
    Phi_q::Matrix{Float64}
    log_w::Vector{Float64}
    lambda2::Float64
end

function (obj::_IPPPNegLogLik)(θ::AbstractVector)
    α = θ[1]
    β = view(θ, 2:length(θ))
    η_q = obj.Phi_q * β
    log_Z = _weighted_logsumexp(η_q, obj.log_w)
    ll = obj.m * α + dot(obj.sum_phi_p, β) - exp(α + log_Z)
    pen = 0.5 * obj.lambda2 * sum(abs2, β)
    return -(ll - pen)
end

struct _MaxEntNegProfileLL
    sum_phi_p::Vector{Float64}
    m::Float64
    Phi_q::Matrix{Float64}
    log_w::Vector{Float64}
    lambda2_scaled::Float64
end

function (obj::_MaxEntNegProfileLL)(β::AbstractVector)
    η_q = obj.Phi_q * β
    log_Z = _weighted_logsumexp(η_q, obj.log_w)
    # Minimising m * (log_Z - mean_phi_p' β + 0.5 * λ_maxent * ||β||^2) so the Hessian at
    # the optimum is the exact profile-likelihood Fisher information matrix!
    return obj.m * log_Z - dot(obj.sum_phi_p, β) + 0.5 * obj.lambda2_scaled * sum(abs2, β)
end

function _validate_quadrature(X_pres::AbstractMatrix, X_bg::AbstractMatrix,
                              bg_weights::AbstractVector)
    Xp = _check_finite_matrix(X_pres, :X_pres)
    Xq = _check_finite_matrix(X_bg, :X_bg)
    w = _check_finite_vector(bg_weights, :weights)
    size(Xp, 1) >= 1 || throw(ArgumentError("at least one presence record is required"))
    size(Xq, 1) >= 1 ||
        throw(ArgumentError("at least one background quadrature point is required"))
    size(Xp, 2) == size(Xq, 2) ||
        throw(ArgumentError("X_pres ($(size(Xp, 2)) cols) and X_bg ($(size(Xq, 2)) cols) must have the same number of covariates"))
    length(w) == size(Xq, 1) ||
        throw(ArgumentError("weights length ($(length(w))) must match X_bg rows ($(size(Xq, 1)))"))
    all(>(0.0), w) ||
        throw(SpatialDomainError(:weights, minimum(w),
                                 "all quadrature weights must be positive"))
    return Xp, Xq, w
end

function _gibbs_summary(Phi_q::Matrix{Float64}, log_w::Vector{Float64},
                        β::Vector{Float64})
    η_q = Phi_q * β
    log_Z = _weighted_logsumexp(η_q, log_w)
    log_p = η_q .+ log_w .- log_Z
    p = exp.(log_p)
    eta_offset = dot(p, η_q)
    # Shannon entropy of the discrete Gibbs distribution over quadrature points
    H = -sum(p[i] * log_p[i] for i in eachindex(p) if p[i] > 0.0)
    return log_Z, eta_offset, H
end

"""
    fit_ippp(X_pres, X_bg, weights=ones(size(X_bg, 1));
             classes=[:linear], n_hinges=4, standardize=true,
             lambda=0.0, covariate_names=nothing, feature_spec=nothing,
             max_iter=1000) -> IPPPModel
    fit_ippp(data::OccurrenceDataset, grid::EnvironmentalGrid; kwargs...) -> IPPPModel

Fit an Inhomogeneous Poisson Point Process (IPPP) species distribution model to
presence-only covariates `X_pres` (`m × p`) and background quadrature covariates `X_bg`
(`Q × p`) with positive cell-area weights `weights`.

Passing an [`OccurrenceDataset`](@ref) (with `kind === :presence_only`) and an
[`EnvironmentalGrid`](@ref) automatically constructs the exact habitat-masked
[`background_quadrature`](@ref).

Returns an [`IPPPModel`](@ref) with exact `ForwardDiff` Hessian standard errors.
"""
function fit_ippp(X_pres::AbstractMatrix, X_bg::AbstractMatrix,
                  weights::AbstractVector{<:Real}=ones(size(X_bg, 1));
                  classes::AbstractVector{Symbol}=Symbol[:linear],
                  n_hinges::Integer=4, standardize::Bool=true,
                  lambda::Real=0.0, covariate_names=nothing,
                  feature_spec::Union{Nothing,FeatureSpec}=nothing,
                  max_iter::Integer=1000)
    Xp, Xq, w = _validate_quadrature(X_pres, X_bg, weights)
    lam = Float64(lambda)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))
    spec = feature_spec === nothing ?
           build_feature_spec(Xq; covariate_names, classes, n_hinges, standardize) :
           feature_spec
    Phi_p = transform_features(spec, Xp)
    Phi_q = transform_features(spec, Xq)
    m = size(Phi_p, 1)
    d = size(Phi_p, 2)
    sum_phi_p = vec(sum(Phi_p; dims=1))
    log_w = log.(w)
    domain_area = sum(w)

    θ0 = zeros(d + 1)
    θ0[1] = log(m / domain_area)
    obj = _IPPPNegLogLik(sum_phi_p, Float64(m), Phi_q, log_w, lam)
    θ_hat, _, conv, H = _optimize_mle(obj, θ0; model_name=:fit_ippp,
                                      max_iter=Int(max_iter))
    α_hat = θ_hat[1]
    β_hat = θ_hat[2:end]
    log_Z, eta_offset, entropy = _gibbs_summary(Phi_q, log_w, β_hat)
    ll = m * α_hat + dot(sum_phi_p, β_hat) - exp(α_hat + log_Z)
    V, se, _ = _hessian_vcov(H)
    k = d + 1
    aic_val = -2.0 * ll + 2.0 * k
    aicc_val = _aicc(ll, k, m)
    pnames = vcat([:intercept], feature_names(spec))
    return IPPPModel(α_hat, β_hat, θ_hat, se, V, pnames, spec, ll, aic_val, aicc_val, m,
                     size(Phi_q, 1), lam, domain_area, log_Z, eta_offset, entropy, conv)
end

function fit_ippp(data::OccurrenceDataset, grid::EnvironmentalGrid; kwargs...)
    data.kind === :presence_only ||
        throw(ArgumentError("fit_ippp requires a :presence_only dataset, got :$(data.kind)"))
    quad = background_quadrature(grid; layers=data.covariate_names)
    return fit_ippp(data.covariates, quad.covariates, quad.weights;
                    covariate_names=data.covariate_names, kwargs...)
end

"""
    fit_maxent(X_pres, X_bg, weights=ones(size(X_bg, 1));
               classes=[:linear], n_hinges=4, standardize=true,
               lambda=0.0, covariate_names=nothing, feature_spec=nothing,
               max_iter=1000) -> MaxEntModel
    fit_maxent(data::OccurrenceDataset, grid::EnvironmentalGrid; kwargs...) -> MaxEntModel

Fit a Maximum Entropy (MaxEnt) species distribution model to presence-only covariates
`X_pres` (`m × p`) and background quadrature covariates `X_bg` (`Q × p`) with positive
quadrature weights `weights`.

Maximises the Phillips et al. (2006, 2017) exponential-tilting objective with L2
regularisation penalty `lambda` on the feature weights ``\\beta``. At matched penalty
scaling `lambda_ippp = m * lambda_maxent` (in particular at `lambda = 0`), the fitted
coefficients ``\\hat{\\beta}`` match [`fit_ippp`](@ref) to machine precision (Renner &
Warton 2013).
"""
function fit_maxent(X_pres::AbstractMatrix, X_bg::AbstractMatrix,
                    weights::AbstractVector{<:Real}=ones(size(X_bg, 1));
                    classes::AbstractVector{Symbol}=Symbol[:linear],
                    n_hinges::Integer=4, standardize::Bool=true,
                    lambda::Real=0.0, covariate_names=nothing,
                    feature_spec::Union{Nothing,FeatureSpec}=nothing,
                    max_iter::Integer=1000)
    Xp, Xq, w = _validate_quadrature(X_pres, X_bg, weights)
    lam = Float64(lambda)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))
    spec = feature_spec === nothing ?
           build_feature_spec(Xq; covariate_names, classes, n_hinges, standardize) :
           feature_spec
    Phi_p = transform_features(spec, Xp)
    Phi_q = transform_features(spec, Xq)
    m = size(Phi_p, 1)
    d = size(Phi_p, 2)
    sum_phi_p = vec(sum(Phi_p; dims=1))
    log_w = log.(w)
    domain_area = sum(w)

    β0 = zeros(d)
    obj = _MaxEntNegProfileLL(sum_phi_p, Float64(m), Phi_q, log_w, Float64(m) * lam)
    β_hat, _, conv, H = _optimize_mle(obj, β0; model_name=:fit_maxent,
                                      max_iter=Int(max_iter))
    log_Z, eta_offset, entropy = _gibbs_summary(Phi_q, log_w, β_hat)
    # Profile Poisson log-likelihood up to the constant m(log m - 1): exact Poisson ll at α̂
    α_equiv = log(Float64(m)) - log_Z
    ll = m * α_equiv + dot(sum_phi_p, β_hat) - Float64(m)
    J = dot(sum_phi_p, β_hat) / m - log_Z - 0.5 * lam * sum(abs2, β_hat)
    V, se, _ = _hessian_vcov(H)
    k = d
    aic_val = -2.0 * ll + 2.0 * (k + 1)
    aicc_val = _aicc(ll, k + 1, m)
    return MaxEntModel(β_hat, copy(β_hat), se, V, feature_names(spec), spec, ll, J,
                       aic_val, aicc_val, m, size(Phi_q, 1), lam, domain_area, log_Z,
                       eta_offset, entropy, conv)
end

function fit_maxent(data::OccurrenceDataset, grid::EnvironmentalGrid; kwargs...)
    data.kind === :presence_only ||
        throw(ArgumentError("fit_maxent requires a :presence_only dataset, got :$(data.kind)"))
    quad = background_quadrature(grid; layers=data.covariate_names)
    return fit_maxent(data.covariates, quad.covariates, quad.weights;
                      covariate_names=data.covariate_names, kwargs...)
end

"""
    predict_intensity(model, X::AbstractMatrix) -> Vector{Float64}

Predict point-process intensity at the rows of covariate matrix `X`:
- For [`IPPPModel`](@ref): expected intensity per unit area
  ``\\hat{\\lambda}(s) = \\exp(\\hat{\\alpha} + \\phi(s)^\\top \\hat{\\beta})``.
- For [`MaxEntModel`](@ref): relative intensity normalised to mean 1 over the background
  domain, ``\\exp(\\phi(s)^\\top \\hat{\\beta} - \\log Z + \\log |D|)``.
- For [`IntegratedSDM`](@ref): unbiased ecological intensity
  ``\\exp(\\hat{\\alpha}_{\\mathrm{pa}} + x(s)^\\top \\hat{\\beta})``.
"""
function predict_intensity(model::IPPPModel, X::AbstractMatrix)
    Φ = transform_features(model.feature_spec, X)
    return exp.(model.alpha .+ Φ * model.beta)
end

function predict_intensity(model::MaxEntModel, X::AbstractMatrix)
    Φ = transform_features(model.feature_spec, X)
    return exp.(Φ * model.beta .- model.log_Z .+ log(model.domain_area))
end

"""
    predict_suitability(model, X::AbstractMatrix; type=:cloglog, area=1.0,
                        tau=0.5, se=false, kwargs...)

Predict habitat suitability (or response probability) from a fitted SDM at the rows of
covariate matrix `X`.

Supported `type` values for [`IPPPModel`](@ref) and [`MaxEntModel`](@ref):
- `:cloglog`: complementary log-log occurrence probability. For [`IPPPModel`](@ref),
  ``1 - \\exp(-\\mathrm{area} \\cdot \\hat{\\lambda}(s))``; for [`MaxEntModel`](@ref), the
  Phillips et al. (2017) transformation ``1 - \\exp(-\\exp(\\eta(s) - \\mathbb{E}_p[\\eta]))``.
- `:logistic`: Phillips & Dudík (2008) logistic suitability with default prevalence `tau`
  (default `0.5`).
- `:raw`: Gibbs density normalised so ``\\sum_q w_q r(s_q) = 1``.
- `:relative`: relative intensity normalised to area-weighted background mean 1 (identical
  between matched [`IPPPModel`](@ref) and [`MaxEntModel`](@ref)).
- `:link`: linear predictor ``\\eta(s)``.
"""
function predict_suitability(model::IPPPModel, X::AbstractMatrix;
                             type::Symbol=:cloglog, area::Real=1.0, tau::Real=0.5,
                             se::Bool=false)
    type in (:cloglog, :logistic, :raw, :relative, :link) ||
        throw(ArgumentError("type must be :cloglog, :logistic, :raw, :relative, or :link; got :$type"))
    (isfinite(area) && area > 0.0) ||
        throw(ArgumentError("area must be finite and positive, got $area"))
    (isfinite(tau) && 0.0 < tau < 1.0) ||
        throw(ArgumentError("tau must lie in (0, 1), got $tau"))
    Φ = transform_features(model.feature_spec, X)
    η_feat = Φ * model.beta
    η_full = model.alpha .+ η_feat
    n = size(Φ, 1)
    log_a = log(Float64(area))
    vals = if type === :cloglog
        v = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            v[i] = _cloglog_inv(η_full[i] + log_a)
        end
        v
    elseif type === :logistic
        c = logit(Float64(tau)) - model.eta_offset
        v = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            v[i] = logistic(η_feat[i] + c)
        end
        v
    elseif type === :raw
        exp.(η_feat .- model.log_Z)
    elseif type === :relative
        exp.(η_feat .- model.log_Z .+ log(model.domain_area))
    else
        η_full
    end
    se || return vals
    X_des = hcat(ones(n), Φ)
    var_eta = max.(vec(sum((X_des * model.vcov) .* X_des; dims=2)), 0.0)
    se_eta = sqrt.(var_eta)
    if type === :link
        return vals, se_eta
    elseif type === :cloglog
        deriv = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            u = clamp(η_full[i] + log_a, -36.0, 36.0)
            deriv[i] = exp(u - exp(u))
        end
        return vals, deriv .* se_eta
    elseif type === :logistic
        var_f = max.(vec(sum((Φ * model.vcov[2:end, 2:end]) .* Φ; dims=2)), 0.0)
        return vals, vals .* (1.0 .- vals) .* sqrt.(var_f)
    else
        var_f = max.(vec(sum((Φ * model.vcov[2:end, 2:end]) .* Φ; dims=2)), 0.0)
        return vals, vals .* sqrt.(var_f)
    end
end

function predict_suitability(model::MaxEntModel, X::AbstractMatrix;
                             type::Symbol=:cloglog, tau::Real=0.5, se::Bool=false)
    type in (:cloglog, :logistic, :raw, :relative, :link) ||
        throw(ArgumentError("type must be :cloglog, :logistic, :raw, :relative, or :link; got :$type"))
    (isfinite(tau) && 0.0 < tau < 1.0) ||
        throw(ArgumentError("tau must lie in (0, 1), got $tau"))
    Φ = transform_features(model.feature_spec, X)
    η = Φ * model.beta
    vals = if type === :cloglog
        [_cloglog_inv(η[i] - model.eta_offset) for i in eachindex(η)]
    elseif type === :logistic
        c = logit(Float64(tau)) - model.eta_offset
        [logistic(η[i] + c) for i in eachindex(η)]
    elseif type === :raw
        exp.(η .- model.log_Z)
    elseif type === :relative
        exp.(η .- model.log_Z .+ log(model.domain_area))
    else
        η
    end
    se || return vals
    var_eta = max.(vec(sum((Φ * model.vcov) .* Φ; dims=2)), 0.0)
    se_eta = sqrt.(var_eta)
    if type === :link
        return vals, se_eta
    elseif type === :cloglog
        deriv = [let u = clamp(η[i] - model.eta_offset, -36.0, 36.0)
                     exp(u - exp(u))
                 end
                 for i in eachindex(η)]
        return vals, deriv .* se_eta
    elseif type === :logistic
        return vals, vals .* (1.0 .- vals) .* se_eta
    else
        return vals, vals .* se_eta
    end
end

_model_covariate_names(m::IPPPModel) = m.feature_spec.covariate_names
_model_covariate_names(m::MaxEntModel) = m.feature_spec.covariate_names

"""
    spatial_predict(model::AbstractSDM, grid::EnvironmentalGrid;
                    type=:cloglog, layers=nothing, se=false, kwargs...) -> SpatialPrediction

Project a fitted species distribution model across all unmasked cells of `grid`, returning
a [`SpatialPrediction`](@ref) whose `.values` matrix has size `(length(grid.ys),
length(grid.xs))` with `NaN` outside `grid.mask`.
"""
function spatial_predict(model::AbstractSDM, grid::EnvironmentalGrid;
                         type::Symbol=:cloglog,
                         layers::Union{Nothing,AbstractVector{Symbol}}=nothing,
                         se::Bool=false, kwargs...)
    req_layers = layers === nothing ? _model_covariate_names(model) :
                 collect(Symbol, layers)
    quad = background_quadrature(grid; layers=req_layers)
    ny, nx = length(grid.ys), length(grid.xs)
    V = fill(NaN, ny, nx)
    if se
        vals, ses = predict_suitability(model, quad.covariates; type, se=true, kwargs...)
        S = fill(NaN, ny, nx)
        @inbounds for q in eachindex(quad.indices)
            ci = quad.indices[q]
            V[ci] = vals[q]
            S[ci] = ses[q]
        end
        return SpatialPrediction(grid, V, S, type, nameof(typeof(model)))
    else
        vals = predict_suitability(model, quad.covariates; type, se=false, kwargs...)
        @inbounds for q in eachindex(quad.indices)
            V[quad.indices[q]] = vals[q]
        end
        return SpatialPrediction(grid, V, nothing, type, nameof(typeof(model)))
    end
end
