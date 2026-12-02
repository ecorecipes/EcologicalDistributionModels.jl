# Shared numerical, automatic-differentiation, optimisation, and sampling helpers.
# Uses top-level callable structs instead of closures so every method has zero Core.Box.

const _LOG2 = log(2.0)

"""
    AbstractSDM

Abstract supertype for all fitted species distribution models in
`EcologicalDistributionModels.jl` (including models provided by weak-dependency extensions
such as `GAM` and `BayesianAdditiveRegressionTrees`).
"""
abstract type AbstractSDM end

@inline function _xlogy(x::Real, y::Real)
    T = promote_type(typeof(x), typeof(y))
    return iszero(x) ? zero(T) : T(x) * log(T(y))
end

# Dual-safe log(logistic(η)) = -log(1 + exp(-η)) and log(1 - logistic(η)) = -log(1 + exp(η))
@inline _log_logistic(η::Real) = -log1pexp(-η)
@inline _log1m_logistic(η::Real) = -log1pexp(η)

# Dual-safe complementary log-log probability p = 1 - exp(-exp(η)) and its logs.
# Clamping extreme values smoothly avoids Inf/NaN in ForwardDiff while staying exact on
# (-36, 36).
@inline function _cloglog_inv(η::Real)
    η_c = clamp(η, -36.0, 36.0)
    a = exp(η_c)
    return -expm1(-a)
end

@inline function _log_cloglog_p(η::Real)
    η_c = clamp(η, -36.0, 36.0)
    a = exp(η_c)
    # log(1 - exp(-a)): exact and smooth in ForwardDiff across the full range
    return a < _LOG2 ? log(-expm1(-a)) : log1p(-exp(-a))
end

@inline function _log1m_cloglog_p(η::Real)
    η_c = clamp(η, -36.0, 36.0)
    return -exp(η_c)
end

# Dual-safe standard normal CDF Φ(z) and log Φ(z) for probit models
@inline _norm_cdf(z::Real) = 0.5 * erfc(-z / sqrt(2.0))

@inline function _log_norm_cdf(z::Real)
    if z > -6.0
        return log(max(_norm_cdf(z), 1.0e-300))
    else
        # Asymptotic Mills-ratio expansion: log Φ(z) ≈ -z^2/2 - log(-z) - 0.5*log(2π) + log(1 - 1/z^2)
        z2 = z * z
        return -0.5 * z2 - log(-z) - 0.5 * log(2.0 * pi) +
            log1p(-1.0 / z2 + 3.0 / (z2 * z2))
    end
end

@inline _primal_float(x::Real) = Float64(x)
@inline _primal_float(x::ForwardDiff.Dual) = _primal_float(ForwardDiff.value(x))

# Stable softmax / logsumexp with positive weights (nested-Dual safe for ForwardDiff.hessian)
function _weighted_logsumexp(η::AbstractVector, logw::AbstractVector)
    m = -Inf
    @inbounds for i in eachindex(η, logw)
        v = _primal_float(η[i]) + _primal_float(logw[i])
        v > m && (m = v)
    end
    T = promote_type(eltype(η), eltype(logw))
    s = zero(T)
    @inbounds for i in eachindex(η, logw)
        s += exp(η[i] + logw[i] - m)
    end
    return m + log(s)
end

function _aicc(loglik::Real, k::Integer, n::Integer)
    aic_val = -2.0 * Float64(loglik) + 2.0 * Float64(k)
    denom = Int(n) - Int(k) - 1
    return denom > 0 ? aic_val + (2.0 * k * (k + 1)) / denom : Inf
end

function _clean_names(names, p::Int, prefix::String)
    if names === nothing
        return Symbol[Symbol(prefix, j) for j in 1:p]
    end
    syms = Symbol[Symbol(nm) for nm in names]
    length(syms) == p ||
        throw(ArgumentError("expected $p names, got $(length(syms))"))
    allunique(syms) ||
        throw(ArgumentError("names must be distinct, got $(syms)"))
    return syms
end

function _check_finite_matrix(X::AbstractMatrix, label::Symbol)
    Xf = Matrix{Float64}(X)
    all(isfinite, Xf) ||
        throw(SpatialDomainError(label, size(Xf), "matrix contains non-finite values"))
    return Xf
end

function _check_finite_vector(v::AbstractVector, label::Symbol)
    vf = Vector{Float64}(v)
    all(isfinite, vf) ||
        throw(SpatialDomainError(label, length(vf), "vector contains non-finite values"))
    return vf
end

# Callable wrapper for ForwardDiff gradient in Optim
struct _ADGradient{F}
    f::F
end
function (g::_ADGradient)(storage::AbstractVector, θ::AbstractVector)
    return ForwardDiff.gradient!(storage, g.f, θ)
end

struct _ADHessian{F}
    f::F
end
function (h::_ADHessian)(storage::AbstractMatrix, θ::AbstractVector)
    return ForwardDiff.hessian!(storage, h.f, θ)
end

"""
Optimise a smooth negative log-likelihood `negll(θ)` with exact `ForwardDiff` gradients
(and Newton refinement when small-dimensional), returning `(θ_hat, f_min, converged, H)`.
"""
function _optimize_mle(
        negll, θ0::Vector{Float64}; model_name::Symbol = :sdm,
        max_iter::Int = 1000, g_tol::Float64 = 1.0e-9,
        use_newton::Bool = length(θ0) <= 60
    )
    p = length(θ0)
    v0 = negll(θ0)
    isfinite(v0) ||
        throw(
        FittingError(
            model_name,
            "initial negative log-likelihood is non-finite ($v0)"
        )
    )
    opts = Optim.Options(;
        iterations = max_iter, g_tol = g_tol, f_reltol = 1.0e-13,
        x_abstol = 1.0e-12, allow_f_increases = true
    )
    grad_fn = _ADGradient(negll)
    res = Optim.optimize(negll, grad_fn, θ0, Optim.LBFGS(), opts)
    θ = Vector{Float64}(Optim.minimizer(res))
    fmin = Float64(Optim.minimum(res))
    conv = Optim.converged(res)
    # Polish with NewtonTrustRegion if moderately sized and gradient is not yet at machine scale
    if use_newton && p <= 60
        g_norm = norm(ForwardDiff.gradient(negll, θ), Inf)
        if !conv || g_norm > 1.0e-10
            try
                hess_fn = _ADHessian(negll)
                td = Optim.TwiceDifferentiable(negll, grad_fn, hess_fn, θ)
                res2 = Optim.optimize(
                    td, θ, Optim.NewtonTrustRegion(),
                    Optim.Options(; iterations = 200, g_tol = 1.0e-12)
                )
                if isfinite(Optim.minimum(res2)) && Optim.minimum(res2) <= fmin + 1.0e-10
                    θ = Vector{Float64}(Optim.minimizer(res2))
                    fmin = Float64(Optim.minimum(res2))
                    conv = conv || Optim.converged(res2)
                end
            catch
                # Keep LBFGS solution if Hessian trust-region encounters singularity
            end
        end
    end
    H = ForwardDiff.hessian(negll, θ)
    H_sym = Matrix{Float64}(0.5 .* (H .+ H'))
    return θ, fmin, conv, H_sym
end

function _hessian_vcov(H::Matrix{Float64}; ridge::Float64 = 1.0e-10)
    p = size(H, 1)
    p == 0 && return zeros(0, 0), Float64[], true
    all(isfinite, H) || return fill(NaN, p, p), fill(NaN, p), false
    F = eigen(Symmetric(H))
    min_ev = minimum(F.values)
    is_pd = min_ev > 1.0e-12
    vals = [max(ev, ridge) for ev in F.values]
    V = F.vectors * Diagonal(1.0 ./ vals) * F.vectors'
    V_sym = Matrix{Float64}(0.5 .* (V .+ V'))
    se = sqrt.(max.(diag(V_sym), 0.0))
    return V_sym, se, is_pd
end

function _mvnormal_draws(
        rng::AbstractRNG, μ::AbstractVector{Float64},
        Σ::AbstractMatrix{Float64}, n_draws::Int
    )
    p = length(μ)
    Z = randn(rng, p, n_draws)
    if p == 0
        return zeros(0, n_draws)
    end
    F = eigen(Symmetric(0.5 .* (Σ .+ Σ')))
    sq = sqrt.(max.(F.values, 0.0))
    L = F.vectors * Diagonal(sq)
    return μ .+ L * Z
end

function _draw_rng(seed::Integer, rng::Union{Nothing, AbstractRNG})
    return rng === nothing ? Xoshiro(Int(seed)) : rng
end

# 15-point probabilists' Gauss-Hermite nodes and weights for E_{Z ~ N(0, 1)}[g(Z)].
# Golub-Welsch tridiagonal eigendecomposition of the Hermite Jacobi matrix: exact for
# polynomials up to degree 2n - 1 (degree 29 here).
function _gauss_hermite_stdnormal(n::Int = 15)
    off = [sqrt(Float64(k)) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(n), off)
    F = eigen(J)
    nodes = Vector{Float64}(F.values)
    weights = Vector{Float64}(F.vectors[1, :] .^ 2)
    weights ./= sum(weights)
    return nodes, weights
end

const _GH15_NODES, _GH15_WEIGHTS = _gauss_hermite_stdnormal(15)
