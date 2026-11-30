# Presence-absence GLM SDM, Fithian et al. (2015) Integrated SDM (PO + PA),
# and Kéry et al. (2010) detection-corrected spatial Occupancy-SDM.

# ==============================================================================
# 1. Presence-Absence GLM SDM (logit / cloglog, offsets, L2 regularisation)
# ==============================================================================

"""
    PresenceAbsenceSDM <: AbstractSDM

Fitted presence–absence generalised linear species distribution model with `:logit` or
`:cloglog` link, optional log-area/effort offset, optional L2 ridge regularisation on
slopes, and exact `ForwardDiff` Fisher Hessian standard errors.

Construct via [`fit_pa_sdm`](@ref).
"""
struct PresenceAbsenceSDM <: AbstractSDM
    link::Symbol
    alpha::Float64
    beta::Vector{Float64}
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    param_names::Vector{Symbol}
    feature_spec::FeatureSpec
    loglik::Float64
    deviance::Float64
    null_deviance::Float64
    aic::Float64
    aicc::Float64
    n_obs::Int
    lambda2::Float64
    converged::Bool
end

struct _PABernoulliNegLogLik
    Phi::Matrix{Float64}
    y::Vector{Float64}
    offset::Vector{Float64}
    link::Symbol
    lambda2::Float64
end

function (obj::_PABernoulliNegLogLik)(θ::AbstractVector)
    α = θ[1]
    β = view(θ, 2:length(θ))
    η = α .+ obj.Phi * β .+ obj.offset
    ll = zero(eltype(θ))
    if obj.link === :logit
        @inbounds for i in eachindex(obj.y)
            yi = obj.y[i]
            ll += yi * _log_logistic(η[i]) + (1.0 - yi) * _log1m_logistic(η[i])
        end
    else
        @inbounds for i in eachindex(obj.y)
            yi = obj.y[i]
            ll += yi * _log_cloglog_p(η[i]) + (1.0 - yi) * _log1m_cloglog_p(η[i])
        end
    end
    pen = 0.5 * obj.lambda2 * sum(abs2, β)
    return -(ll - pen)
end

struct _PANullNegLogLik
    y::Vector{Float64}
    offset::Vector{Float64}
    link::Symbol
end

function (obj::_PANullNegLogLik)(θ::AbstractVector)
    α = θ[1]
    ll = zero(eltype(θ))
    if obj.link === :logit
        @inbounds for i in eachindex(obj.y)
            η = α + obj.offset[i]
            yi = obj.y[i]
            ll += yi * _log_logistic(η) + (1.0 - yi) * _log1m_logistic(η)
        end
    else
        @inbounds for i in eachindex(obj.y)
            η = α + obj.offset[i]
            yi = obj.y[i]
            ll += yi * _log_cloglog_p(η) + (1.0 - yi) * _log1m_cloglog_p(η)
        end
    end
    return -ll
end

"""
    fit_pa_sdm(X::AbstractMatrix, y::AbstractVector; link=:logit, offset=nothing,
               lambda=0.0, classes=[:linear], n_hinges=4, standardize=false,
               covariate_names=nothing, feature_spec=nothing, max_iter=1000) -> PresenceAbsenceSDM
    fit_pa_sdm(data::OccurrenceDataset; kwargs...) -> PresenceAbsenceSDM

Fit a presence–absence binomial GLM SDM with `:logit` or `:cloglog` link, optional
linear-predictor `offset` (for example, `log.(plot_areas)`), and optional L2 slope penalty
`lambda`.

By default (`classes=[:linear]`, `standardize=false`, `lambda=0.0`), coefficients,
standard errors, deviance, and AIC match standard maximum-likelihood logistic and
complementary log-log regression (`R stats::glm`).
"""
function fit_pa_sdm(X::AbstractMatrix, y::AbstractVector;
                    link::Symbol=:logit,
                    offset::Union{Nothing,AbstractVector{<:Real}}=nothing,
                    lambda::Real=0.0,
                    classes::AbstractVector{Symbol}=Symbol[:linear],
                    n_hinges::Integer=4, standardize::Bool=false,
                    covariate_names=nothing,
                    feature_spec::Union{Nothing,FeatureSpec}=nothing,
                    max_iter::Integer=1000)
    link in (:logit, :cloglog) ||
        throw(ArgumentError("link must be :logit or :cloglog, got :$link"))
    Xf = _check_finite_matrix(X, :X)
    yf = _check_finite_vector(y, :y)
    n = size(Xf, 1)
    length(yf) == n ||
        throw(ArgumentError("y length ($(length(yf))) must match X rows ($n)"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only 0 and 1 binary observations"))
    off = offset === nothing ? zeros(n) : _check_finite_vector(offset, :offset)
    length(off) == n ||
        throw(ArgumentError("offset length ($(length(off))) must match X rows ($n)"))
    lam = Float64(lambda)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))

    spec = feature_spec === nothing ?
           build_feature_spec(Xf; covariate_names, classes, n_hinges, standardize) :
           feature_spec
    Phi = transform_features(spec, Xf)
    d = size(Phi, 2)
    p_bar = clamp(mean(yf), 1e-4, 1.0 - 1e-4)
    α0 = link === :logit ? logit(p_bar) - mean(off) :
         log(-log1p(-p_bar)) - mean(off)
    θ0 = zeros(d + 1)
    θ0[1] = α0

    obj = _PABernoulliNegLogLik(Phi, yf, off, link, lam)
    θ_hat, _, conv, H = _optimize_mle(obj, θ0; model_name=:fit_pa_sdm,
                                      max_iter=Int(max_iter))
    α_hat = θ_hat[1]
    β_hat = θ_hat[2:end]
    # Unpenalised log-likelihood for exact deviance & AIC
    ll = -_PABernoulliNegLogLik(Phi, yf, off, link, 0.0)(θ_hat)
    dev = -2.0 * ll
    null_obj = _PANullNegLogLik(yf, off, link)
    _, null_fmin, _, _ = _optimize_mle(null_obj, [α0]; model_name=:fit_pa_sdm_null,
                                       max_iter=200)
    null_dev = 2.0 * null_fmin
    V, se, _ = _hessian_vcov(H)
    k = d + 1
    aic_val = -2.0 * ll + 2.0 * k
    aicc_val = _aicc(ll, k, n)
    pnames = vcat([:intercept], feature_names(spec))
    return PresenceAbsenceSDM(link, α_hat, β_hat, θ_hat, se, V, pnames, spec, ll, dev,
                              null_dev, aic_val, aicc_val, n, lam, conv)
end

function fit_pa_sdm(data::OccurrenceDataset; use_effort_offset::Bool=false, kwargs...)
    data.kind === :presence_absence ||
        throw(ArgumentError("fit_pa_sdm requires a :presence_absence dataset, got :$(data.kind)"))
    off = use_effort_offset ? log.(data.effort) : nothing
    return fit_pa_sdm(data.covariates, data.response::Vector{Float64};
                      covariate_names=data.covariate_names, offset=off, kwargs...)
end

_model_covariate_names(m::PresenceAbsenceSDM) = m.feature_spec.covariate_names

function predict_suitability(model::PresenceAbsenceSDM, X::AbstractMatrix;
                             type::Symbol=:response,
                             offset::Union{Nothing,AbstractVector{<:Real}}=nothing,
                             se::Bool=false)
    # Accept :cloglog or :logistic aliases gracefully when called via spatial_predict default
    eff_type = type in (:cloglog, :logistic) ? :response : type
    eff_type in (:response, :link) ||
        throw(ArgumentError("type must be :response or :link, got :$type"))
    Φ = transform_features(model.feature_spec, X)
    n = size(Φ, 1)
    off = offset === nothing ? zeros(n) : _check_finite_vector(offset, :offset)
    length(off) == n ||
        throw(ArgumentError("offset length ($(length(off))) must match X rows ($n)"))
    η = model.alpha .+ Φ * model.beta .+ off
    vals = if eff_type === :link
        η
    elseif model.link === :logit
        logistic.(η)
    else
        _cloglog_inv.(η)
    end
    se || return vals
    X_des = hcat(ones(n), Φ)
    se_eta = sqrt.(max.(vec(sum((X_des * model.vcov) .* X_des; dims=2)), 0.0))
    eff_type === :link && return vals, se_eta
    if model.link === :logit
        return vals, vals .* (1.0 .- vals) .* se_eta
    else
        deriv = [let u = clamp(η[i], -36.0, 36.0)
                     exp(u - exp(u))
                 end
                 for i in 1:n]
        return vals, deriv .* se_eta
    end
end

# ==============================================================================
# 2. Integrated SDM (Fithian et al. 2015 / Isaac et al. 2020)
# ==============================================================================

"""
    IntegratedSDM <: AbstractSDM

Joint Integrated Species Distribution Model (Fithian et al. 2015; Isaac et al. 2020)
combining:

1. Observer-biased presence-only records modelled as a thinned IPPP:
   ``\\log \\lambda_{\\mathrm{PO}}(s) = \\alpha_{\\mathrm{po}} + x(s)^\\top \\beta + z(s)^\\top \\gamma``.
2. Unbiased structured presence–absence plots of area ``A_j`` sharing the **exact same**
   ecological niche coefficients ``\\beta``:
   ``P(Y_j = 1 \\mid s_j) = 1 - \\exp(-A_j \\exp(\\alpha_{\\mathrm{pa}} + x(s_j)^\\top \\beta))``.

Use [`bias_corrected_suitability`](@ref) or [`predict_suitability`](@ref) to project the
unbiased ecological niche after stripping out observer-bias terms ``z(s)^\\top \\gamma``.
Construct via [`fit_isdm`](@ref).
"""
struct IntegratedSDM <: AbstractSDM
    alpha_pa::Float64
    alpha_po::Float64
    beta::Vector{Float64}
    gamma::Vector{Float64}
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    param_names::Vector{Symbol}
    env_names::Vector{Symbol}
    bias_names::Vector{Symbol}
    loglik::Float64
    loglik_po::Float64
    loglik_pa::Float64
    aic::Float64
    aicc::Float64
    n_po::Int
    n_pa::Int
    n_background::Int
    lambda2::Float64
    converged::Bool
end

struct _ISDMNegLogLik
    sum_x_po::Vector{Float64}
    sum_z_po::Vector{Float64}
    m_po::Float64
    X_bg::Matrix{Float64}
    Z_bg::Matrix{Float64}
    log_w::Vector{Float64}
    X_pa::Matrix{Float64}
    y_pa::Vector{Float64}
    log_area_pa::Vector{Float64}
    p_env::Int
    p_bias::Int
    lambda2::Float64
end

function _isdm_loglik_parts(obj::_ISDMNegLogLik, θ::AbstractVector)
    α_pa = θ[1]
    α_po = θ[2]
    β = view(θ, 3:(2 + obj.p_env))
    γ = view(θ, (3 + obj.p_env):(2 + obj.p_env + obj.p_bias))
    # Presence-only thinned IPPP log-likelihood
    η_bg = obj.X_bg * β .+ obj.Z_bg * γ
    log_Z = _weighted_logsumexp(η_bg, obj.log_w)
    ll_po = obj.m_po * α_po + dot(obj.sum_x_po, β) + dot(obj.sum_z_po, γ) -
            exp(α_po + log_Z)
    # Structured presence-absence complementary log-log log-likelihood
    η_pa = α_pa .+ obj.X_pa * β .+ obj.log_area_pa
    ll_pa = zero(eltype(θ))
    @inbounds for j in eachindex(obj.y_pa)
        yj = obj.y_pa[j]
        ll_pa += yj * _log_cloglog_p(η_pa[j]) + (1.0 - yj) * _log1m_cloglog_p(η_pa[j])
    end
    return ll_po, ll_pa
end

function (obj::_ISDMNegLogLik)(θ::AbstractVector)
    ll_po, ll_pa = _isdm_loglik_parts(obj, θ)
    pen = 0.5 * obj.lambda2 * sum(abs2, view(θ, 3:length(θ)))
    return -(ll_po + ll_pa - pen)
end

"""
    fit_isdm(X_po_env, X_po_bias, X_bg_env, X_bg_bias, bg_weights, X_pa_env, y_pa;
             pa_area=ones(length(y_pa)), lambda=0.0, env_names=nothing,
             bias_names=nothing, max_iter=1000) -> IntegratedSDM

Fit a Fithian et al. (2015) / Isaac et al. (2020) Integrated Species Distribution Model
jointly estimating:

- `alpha_pa`: ecological log-intensity intercept anchored by structured presence–absence
  plots (`X_pa_env`, `y_pa`, plot areas `pa_area`),
- `alpha_po`: presence-only baseline log-intensity intercept,
- `beta`: shared ecological niche slopes across both PO and PA data streams, and
- `gamma`: sampling/observer bias slopes estimated from the contrast between biased PO
  records (`X_po_bias`, `X_bg_bias`) and unbiased PA surveys.

Returns an [`IntegratedSDM`](@ref) with exact `ForwardDiff` Hessian standard errors.
"""
function fit_isdm(X_po_env::AbstractMatrix, X_po_bias::AbstractMatrix,
                  X_bg_env::AbstractMatrix, X_bg_bias::AbstractMatrix,
                  bg_weights::AbstractVector{<:Real},
                  X_pa_env::AbstractMatrix, y_pa::AbstractVector;
                  pa_area::AbstractVector{<:Real}=ones(length(y_pa)),
                  lambda::Real=0.0, env_names=nothing, bias_names=nothing,
                  max_iter::Integer=1000)
    Xpo = _check_finite_matrix(X_po_env, :X_po_env)
    Zpo = _check_finite_matrix(X_po_bias, :X_po_bias)
    Xbg = _check_finite_matrix(X_bg_env, :X_bg_env)
    Zbg = _check_finite_matrix(X_bg_bias, :X_bg_bias)
    w = _check_finite_vector(bg_weights, :bg_weights)
    Xpa = _check_finite_matrix(X_pa_env, :X_pa_env)
    ypa = _check_finite_vector(y_pa, :y_pa)
    area = _check_finite_vector(pa_area, :pa_area)

    m_po, p_env = size(Xpo)
    p_bias = size(Zpo, 2)
    Q = size(Xbg, 1)
    n_pa = size(Xpa, 1)

    m_po >= 1 || throw(ArgumentError("at least one presence-only record is required"))
    n_pa >= 1 || throw(ArgumentError("at least one presence-absence site is required"))
    Q >= 1 || throw(ArgumentError("at least one background quadrature point is required"))
    size(Zpo, 1) == m_po ||
        throw(ArgumentError("X_po_bias rows ($(size(Zpo, 1))) must match X_po_env rows ($m_po)"))
    size(Xbg, 2) == p_env ||
        throw(ArgumentError("X_bg_env cols ($(size(Xbg, 2))) must match X_po_env cols ($p_env)"))
    size(Zbg) == (Q, p_bias) ||
        throw(ArgumentError("X_bg_bias size $(size(Zbg)) must be ($Q, $p_bias)"))
    length(w) == Q && all(>(0.0), w) ||
        throw(SpatialDomainError(:bg_weights, length(w),
                                 "bg_weights must have length $Q and be positive"))
    size(Xpa, 2) == p_env ||
        throw(ArgumentError("X_pa_env cols ($(size(Xpa, 2))) must match X_po_env cols ($p_env)"))
    length(ypa) == n_pa && all(v -> v == 0.0 || v == 1.0, ypa) ||
        throw(ArgumentError("y_pa must have length $n_pa with binary 0/1 entries"))
    length(area) == n_pa && all(>(0.0), area) ||
        throw(SpatialDomainError(:pa_area, length(area),
                                 "pa_area must have length $n_pa and be positive"))
    lam = Float64(lambda)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))

    enames = _clean_names(env_names, p_env, "env")
    bnames = _clean_names(bias_names, p_bias, "bias")
    log_w = log.(w)
    log_area = log.(area)
    sum_x_po = vec(sum(Xpo; dims=1))
    sum_z_po = vec(sum(Zpo; dims=1))

    # Good starting values: PA intercept + PO intercept
    p_bar = clamp(mean(ypa), 1e-3, 1.0 - 1e-3)
    θ0 = zeros(2 + p_env + p_bias)
    θ0[1] = log(-log1p(-p_bar)) - mean(log_area)
    θ0[2] = log(m_po / sum(w))

    obj = _ISDMNegLogLik(sum_x_po, sum_z_po, Float64(m_po), Xbg, Zbg, log_w, Xpa, ypa,
                         log_area, p_env, p_bias, lam)
    θ_hat, _, conv, H = _optimize_mle(obj, θ0; model_name=:fit_isdm,
                                      max_iter=Int(max_iter))
    ll_po, ll_pa = _isdm_loglik_parts(obj, θ_hat)
    ll = ll_po + ll_pa
    V, se, _ = _hessian_vcov(H)
    k = length(θ_hat)
    n_tot = m_po + n_pa
    aic_val = -2.0 * ll + 2.0 * k
    aicc_val = _aicc(ll, k, n_tot)
    pnames = vcat([:alpha_pa, :alpha_po], enames, [Symbol(:bias_, b) for b in bnames])
    return IntegratedSDM(θ_hat[1], θ_hat[2], θ_hat[3:(2 + p_env)],
                         θ_hat[(3 + p_env):end], θ_hat, se, V, pnames, enames, bnames, ll,
                         ll_po, ll_pa, aic_val, aicc_val, m_po, n_pa, Q, lam, conv)
end

_model_covariate_names(m::IntegratedSDM) = m.env_names

function predict_intensity(model::IntegratedSDM, X_env::AbstractMatrix)
    Xf = _check_finite_matrix(X_env, :X_env)
    size(Xf, 2) == length(model.beta) ||
        throw(ExtrapolationError(:X_env, size(Xf, 2),
                                 "expected $(length(model.beta)) environmental covariates, got $(size(Xf, 2))"))
    return exp.(model.alpha_pa .+ Xf * model.beta)
end

"""
    bias_corrected_suitability(model::IntegratedSDM, X_env::AbstractMatrix;
                               area=1.0, type=:cloglog, se=false)

Predict unbiased ecological habitat suitability from an [`IntegratedSDM`](@ref) using only
the ecological intercept `alpha_pa` and shared niche slopes `beta`, stripping out all
presence-only sampling-bias terms `gamma`.
"""
function bias_corrected_suitability(model::IntegratedSDM, X_env::AbstractMatrix;
                                    area::Real=1.0, type::Symbol=:cloglog, se::Bool=false)
    type in (:cloglog, :intensity, :link) ||
        throw(ArgumentError("type must be :cloglog, :intensity, or :link; got :$type"))
    (isfinite(area) && area > 0.0) ||
        throw(ArgumentError("area must be finite and positive, got $area"))
    Xf = _check_finite_matrix(X_env, :X_env)
    p = length(model.beta)
    size(Xf, 2) == p ||
        throw(ExtrapolationError(:X_env, size(Xf, 2),
                                 "expected $p environmental covariates, got $(size(Xf, 2))"))
    log_a = log(Float64(area))
    η = model.alpha_pa .+ Xf * model.beta .+ log_a
    vals = if type === :cloglog
        _cloglog_inv.(η)
    elseif type === :intensity
        exp.(model.alpha_pa .+ Xf * model.beta)
    else
        η
    end
    se || return vals
    idx = vcat([1], collect(3:(2 + p)))
    V_eco = model.vcov[idx, idx]
    X_des = hcat(ones(size(Xf, 1)), Xf)
    se_eta = sqrt.(max.(vec(sum((X_des * V_eco) .* X_des; dims=2)), 0.0))
    if type === :link
        return vals, se_eta
    elseif type === :intensity
        return vals, vals .* se_eta
    else
        deriv = [let u = clamp(η[i], -36.0, 36.0)
                     exp(u - exp(u))
                 end
                 for i in eachindex(η)]
        return vals, deriv .* se_eta
    end
end

function predict_suitability(model::IntegratedSDM, X_env::AbstractMatrix;
                             area::Real=1.0, type::Symbol=:cloglog, se::Bool=false)
    eff_type = type === :response ? :cloglog : type
    return bias_corrected_suitability(model, X_env; area, type=eff_type, se)
end

"""
    simulate_isdm(grid::EnvironmentalGrid, beta::AbstractVector, gamma::AbstractVector;
                  env_layers, bias_layers, alpha_pa=-1.0, alpha_po=0.5,
                  n_pa=100, pa_area=1.0, rng=Xoshiro(1))

Simulate a coupled presence-only (biased thinned IPPP) and structured presence–absence
(unbiased complementary log-log) dataset on `grid` for benchmarking [`fit_isdm`](@ref).

Returns a `NamedTuple` with `po_coords`, `po_env`, `po_bias`, `pa_coords`, `pa_env`,
`pa_y`, `pa_area`, `bg_env`, `bg_bias`, `bg_weights`, `true_intensity`, and
`true_suitability`.
"""
function simulate_isdm(grid::EnvironmentalGrid, beta::AbstractVector{<:Real},
                       gamma::AbstractVector{<:Real};
                       env_layers::AbstractVector{Symbol},
                       bias_layers::AbstractVector{Symbol},
                       alpha_pa::Real=-1.0, alpha_po::Real=0.5,
                       n_pa::Integer=100, pa_area::Real=1.0,
                       rng::AbstractRNG=Xoshiro(1))
    length(env_layers) == length(beta) ||
        throw(ArgumentError("env_layers length must match beta length"))
    length(bias_layers) == length(gamma) ||
        throw(ArgumentError("bias_layers length must match gamma length"))
    n_pa >= 1 || throw(ArgumentError("n_pa must be >= 1"))
    pa_area > 0.0 || throw(ArgumentError("pa_area must be positive"))

    β = Float64.(collect(beta))
    γ = Float64.(collect(gamma))
    α_pa = Float64(alpha_pa)
    α_po = Float64(alpha_po)
    area_f = Float64(pa_area)

    q_env = background_quadrature(grid; layers=env_layers)
    q_bias = background_quadrature(grid; layers=bias_layers)
    Q = length(q_env.weights)
    res = EcologicalInterfaces.spatial_resolution(grid)

    # Simulate PO point pattern: Poisson count per cell, jittered inside cell
    po_x = Float64[]
    po_y = Float64[]
    po_cell_idx = Int[]
    true_int_vec = exp.(α_pa .+ q_env.covariates * β)
    po_int_vec = exp.(α_po .+ q_env.covariates * β .+ q_bias.covariates * γ)
    for q in 1:Q
        μ_q = q_env.weights[q] * po_int_vec[q]
        c = μ_q > 0.0 ? rand(rng, Poisson(μ_q)) : 0
        for _ in 1:c
            push!(po_x, q_env.coords[q, 1] + (rand(rng) - 0.5) * res.dx * 0.8)
            push!(po_y, q_env.coords[q, 2] + (rand(rng) - 0.5) * res.dy * 0.8)
            push!(po_cell_idx, q)
        end
    end
    po_coords = hcat(po_x, po_y)
    po_env = q_env.covariates[po_cell_idx, :]
    po_bias = q_bias.covariates[po_cell_idx, :]

    # Simulate unbiased structured PA plots sampled uniformly across habitat mask cells
    pa_idx = rand(rng, 1:Q, Int(n_pa))
    pa_coords = q_env.coords[pa_idx, :]
    pa_env = q_env.covariates[pa_idx, :]
    pa_prob = [_cloglog_inv(α_pa + dot(view(pa_env, j, :), β) + log(area_f))
               for j in 1:Int(n_pa)]
    pa_y = Float64[rand(rng) < pa_prob[j] ? 1.0 : 0.0 for j in 1:Int(n_pa)]

    ny, nx = length(grid.ys), length(grid.xs)
    true_int_mat = fill(NaN, ny, nx)
    true_suit_mat = fill(NaN, ny, nx)
    for q in 1:Q
        ci = q_env.indices[q]
        true_int_mat[ci] = true_int_vec[q]
        true_suit_mat[ci] = _cloglog_inv(log(true_int_vec[q]) + log(area_f))
    end

    return (; po_coords, po_env, po_bias, pa_coords, pa_env, pa_y,
            pa_area=fill(area_f, Int(n_pa)), bg_env=q_env.covariates,
            bg_bias=q_bias.covariates, bg_weights=q_env.weights,
            true_intensity=SpatialPrediction(grid, true_int_mat, nothing, :intensity,
                                             :true_isdm),
            true_suitability=SpatialPrediction(grid, true_suit_mat, nothing, :cloglog,
                                               :true_isdm))
end

# ==============================================================================
# 3. Detection-Corrected Spatial Occupancy-SDM (Kéry et al. 2010)
# ==============================================================================

"""
    OccupancySDM <: AbstractSDM

Detection-corrected spatial occupancy species distribution model (MacKenzie et al. 2002;
Kéry et al. 2010) jointly estimating site occupancy

```math
\\operatorname{logit} \\psi_i = \\alpha_\\psi + x_i^\\top \\beta
```

and visit-level detection probability

```math
\\operatorname{logit} p_{ij} = \\alpha_p + w_{ij}^\\top \\gamma
```

from replicated spatial site-by-visit detection histories. [`predict_suitability`](@ref)
predicts true occupancy ``\\hat{\\psi}(s)`` unconfounded by imperfect detection.

Construct via [`fit_occupancy_sdm`](@ref).
"""
struct OccupancySDM <: AbstractSDM
    alpha_occ::Float64
    beta_occ::Vector{Float64}
    alpha_det::Float64
    beta_det::Vector{Float64}
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    param_names::Vector{Symbol}
    occ_names::Vector{Symbol}
    det_names::Vector{Symbol}
    loglik::Float64
    aic::Float64
    aicc::Float64
    n_sites::Int
    n_visits::Int
    naive_occupancy::Float64
    mean_psi::Float64
    mean_p::Float64
    lambda2::Float64
    converged::Bool
end

struct _OccSDMNegLogLik
    Y::Matrix{Int8}              # -1 = missing, 0 = nondetection, 1 = detection
    ever_detected::BitVector
    X_occ::Matrix{Float64}       # S x p_occ
    X_det::Array{Float64,3}      # S x K x p_det
    lambda2::Float64
end

function (obj::_OccSDMNegLogLik)(θ::AbstractVector)
    S, K = size(obj.Y)
    p_occ = size(obj.X_occ, 2)
    p_det = size(obj.X_det, 3)
    α_occ = θ[1]
    β_occ = view(θ, 2:(1 + p_occ))
    α_det = θ[2 + p_occ]
    β_det = view(θ, (3 + p_occ):(2 + p_occ + p_det))

    ll = zero(eltype(θ))
    @inbounds for i in 1:S
        η_ψ = α_occ
        for r in 1:p_occ
            η_ψ += obj.X_occ[i, r] * β_occ[r]
        end
        log_ψ = _log_logistic(η_ψ)
        log_1mψ = _log1m_logistic(η_ψ)

        log_det_prod = zero(eltype(θ))
        any_vis = false
        for j in 1:K
            yij = obj.Y[i, j]
            yij < 0 && continue
            any_vis = true
            η_p = α_det
            for r in 1:p_det
                η_p += obj.X_det[i, j, r] * β_det[r]
            end
            log_det_prod += yij == 1 ? _log_logistic(η_p) : _log1m_logistic(η_p)
        end
        any_vis || continue
        if obj.ever_detected[i]
            ll += log_ψ + log_det_prod
        else
            ll += logaddexp(log_ψ + log_det_prod, log_1mψ)
        end
    end
    pen = 0.5 * obj.lambda2 * (sum(abs2, β_occ) + sum(abs2, β_det))
    return -(ll - pen)
end

function _normalize_detection_matrix(Y::AbstractMatrix)
    S, K = size(Y)
    S >= 1 && K >= 1 ||
        throw(ArgumentError("detection history Y must be non-empty, got size ($S, $K)"))
    out = Matrix{Int8}(undef, S, K)
    ever = falses(S)
    @inbounds for i in 1:S
        for j in 1:K
            v = Y[i, j]
            if ismissing(v) || (v isa AbstractFloat && isnan(v)) || v < 0
                out[i, j] = Int8(-1)
            elseif v == 0
                out[i, j] = Int8(0)
            elseif v == 1
                out[i, j] = Int8(1)
                ever[i] = true
            else
                throw(ArgumentError("detection entries must be 0, 1, or missing/<0; got $(repr(v)) at ($i, $j)"))
            end
        end
    end
    return out, ever
end

function _normalize_det_covariates(X_det, S::Int, K::Int)
    if X_det === nothing
        return zeros(Float64, S, K, 0)
    elseif X_det isa AbstractMatrix
        Xm = _check_finite_matrix(X_det, :X_det)
        size(Xm, 1) == S ||
            throw(ArgumentError("site-level X_det rows ($(size(Xm, 1))) must match $S sites"))
        p = size(Xm, 2)
        arr = Array{Float64,3}(undef, S, K, p)
        for r in 1:p, j in 1:K, i in 1:S
            arr[i, j, r] = Xm[i, r]
        end
        return arr
    elseif X_det isa AbstractArray{<:Real,3}
        arr = Array{Float64,3}(X_det)
        all(isfinite, arr) ||
            throw(SpatialDomainError(:X_det, size(arr), "X_det contains non-finite values"))
        (size(arr, 1) == S && size(arr, 2) == K) ||
            throw(ArgumentError("3D X_det must have size ($S, $K, p_det), got $(size(arr))"))
        return arr
    else
        throw(ArgumentError("X_det must be nothing, an S x p Matrix, or an S x K x p Array"))
    end
end

"""
    fit_occupancy_sdm(Y::AbstractMatrix, X_occ::AbstractMatrix;
                      X_det=nothing, occ_names=nothing, det_names=nothing,
                      lambda=0.0, max_iter=1000) -> OccupancySDM

Fit a detection-corrected spatial occupancy SDM to an `S × K` site-by-visit detection
matrix `Y` (`0`, `1`, or `missing`/`-1` for unvisited occasions), site occupancy
covariates `X_occ` (`S × p_occ`), and optional detection covariates `X_det` (`nothing`,
`S × p_det` site-level matrix, or `S × K × p_det` visit-level array).

Returns an [`OccupancySDM`](@ref) with exact `ForwardDiff` Hessian standard errors.
"""
function fit_occupancy_sdm(Y::AbstractMatrix, X_occ::AbstractMatrix;
                           X_det=nothing, occ_names=nothing, det_names=nothing,
                           lambda::Real=0.0, max_iter::Integer=1000)
    Ym, ever = _normalize_detection_matrix(Y)
    S, K = size(Ym)
    Xo = _check_finite_matrix(X_occ, :X_occ)
    size(Xo, 1) == S ||
        throw(ArgumentError("X_occ rows ($(size(Xo, 1))) must match Y sites ($S)"))
    p_occ = size(Xo, 2)
    Xd = _normalize_det_covariates(X_det, S, K)
    p_det = size(Xd, 3)
    lam = Float64(lambda)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))

    onames = _clean_names(occ_names, p_occ, "occ")
    dnames = _clean_names(det_names, p_det, "det")

    naive = count(ever) / S
    θ0 = zeros(2 + p_occ + p_det)
    θ0[1] = logit(clamp(naive * 1.15, 0.05, 0.95))
    θ0[2 + p_occ] = 0.0

    obj = _OccSDMNegLogLik(Ym, ever, Xo, Xd, lam)
    θ_hat, _, conv, H = _optimize_mle(obj, θ0; model_name=:fit_occupancy_sdm,
                                      max_iter=Int(max_iter))
    ll = -_OccSDMNegLogLik(Ym, ever, Xo, Xd, 0.0)(θ_hat)
    V, se, _ = _hessian_vcov(H)

    α_occ = θ_hat[1]
    β_occ = θ_hat[2:(1 + p_occ)]
    α_det = θ_hat[2 + p_occ]
    β_det = θ_hat[(3 + p_occ):end]
    mean_psi = mean(logistic.(α_occ .+ Xo * β_occ))
    p_vals = Float64[]
    for i in 1:S, j in 1:K
        Ym[i, j] < 0 && continue
        η_p = α_det
        for r in 1:p_det
            η_p += Xd[i, j, r] * β_det[r]
        end
        push!(p_vals, logistic(η_p))
    end
    mean_p = isempty(p_vals) ? NaN : mean(p_vals)

    k = length(θ_hat)
    aic_val = -2.0 * ll + 2.0 * k
    aicc_val = _aicc(ll, k, S)
    pnames = vcat([:occ_intercept], [Symbol(:occ_, s) for s in onames], [:det_intercept],
                  [Symbol(:det_, s) for s in dnames])
    return OccupancySDM(α_occ, β_occ, α_det, β_det, θ_hat, se, V, pnames, onames, dnames,
                        ll, aic_val, aicc_val, S, K, naive, mean_psi, mean_p, lam, conv)
end

_model_covariate_names(m::OccupancySDM) = m.occ_names

function predict_suitability(model::OccupancySDM, X_occ::AbstractMatrix;
                             type::Symbol=:response, se::Bool=false)
    eff_type = type in (:cloglog, :logistic) ? :response : type
    eff_type in (:response, :link) ||
        throw(ArgumentError("type must be :response or :link, got :$type"))
    Xo = _check_finite_matrix(X_occ, :X_occ)
    p = length(model.beta_occ)
    size(Xo, 2) == p ||
        throw(ExtrapolationError(:X_occ, size(Xo, 2),
                                 "expected $p occupancy covariates, got $(size(Xo, 2))"))
    η = model.alpha_occ .+ Xo * model.beta_occ
    vals = eff_type === :link ? η : logistic.(η)
    se || return vals
    V_occ = model.vcov[1:(1 + p), 1:(1 + p)]
    X_des = hcat(ones(size(Xo, 1)), Xo)
    se_eta = sqrt.(max.(vec(sum((X_des * V_occ) .* X_des; dims=2)), 0.0))
    return eff_type === :link ? (vals, se_eta) : (vals, vals .* (1.0 .- vals) .* se_eta)
end

"""
    simulate_occupancy_sdm(X_occ, alpha_occ, beta_occ, alpha_det, beta_det=Float64[];
                           X_det=nothing, n_visits=4, rng=Xoshiro(1))

Simulate replicated spatial site-by-visit detection histories under an occupancy SDM with
true occupancy probability ``\\psi_i = \\operatorname{logistic}(\\alpha_\\psi + x_i^\\top \\beta)``
and detection probability ``p_{ij} = \\operatorname{logistic}(\\alpha_p + w_{ij}^\\top \\gamma)``.
"""
function simulate_occupancy_sdm(X_occ::AbstractMatrix, alpha_occ::Real,
                                beta_occ::AbstractVector{<:Real},
                                alpha_det::Real,
                                beta_det::AbstractVector{<:Real}=Float64[];
                                X_det=nothing, n_visits::Integer=4,
                                rng::AbstractRNG=Xoshiro(1))
    Xo = _check_finite_matrix(X_occ, :X_occ)
    S, p_occ = size(Xo)
    K = Int(n_visits)
    K >= 1 || throw(ArgumentError("n_visits must be >= 1"))
    length(beta_occ) == p_occ ||
        throw(ArgumentError("beta_occ length must match X_occ columns"))
    Xd = _normalize_det_covariates(X_det, S, K)
    p_det = size(Xd, 3)
    length(beta_det) == p_det ||
        throw(ArgumentError("beta_det length ($(length(beta_det))) must match X_det depth ($p_det)"))
    βo = Float64.(collect(beta_occ))
    βd = Float64.(collect(beta_det))
    ψ = logistic.(Float64(alpha_occ) .+ Xo * βo)
    z = BitVector([rand(rng) < ψ[i] for i in 1:S])
    Y = zeros(Int, S, K)
    p_mat = Matrix{Float64}(undef, S, K)
    for i in 1:S, j in 1:K
        η_p = Float64(alpha_det)
        for r in 1:p_det
            η_p += Xd[i, j, r] * βd[r]
        end
        pij = logistic(η_p)
        p_mat[i, j] = pij
        if z[i] && rand(rng) < pij
            Y[i, j] = 1
        end
    end
    return (; Y, z, psi=ψ, p=p_mat, naive_occupancy=mean(any(==(1), Y; dims=2)))
end
