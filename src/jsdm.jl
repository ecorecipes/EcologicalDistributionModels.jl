# Joint Species Distribution Model (JSDM / GLLVM) via Gaussian Variational Approximation
# (Warton et al. 2015; Hui et al. 2017; Ovaskainen et al. 2017).

"""
    JSDMModel <: AbstractSDM

Fitted Joint Species Distribution Model (Generalized Linear Latent Variable Model;
Warton et al. 2015; Hui et al. 2017; Ovaskainen et al. 2017) with linear predictor

```math
\\eta_{ij} = \\alpha_j + x_i^\\top \\beta_j + u_i^\\top \\lambda_j, \\qquad
u_i \\sim \\mathcal{N}(0, I_q),
```

supporting `:bernoulli` (`:probit` or `:logit` link) and `:poisson` (`:log` link) community
matrices, estimated by Gaussian variational approximation with full per-site Cholesky
variational covariances and exact analytic gradients.

Use [`environmental_correlation`](@ref), [`residual_correlation`](@ref),
[`species_richness_predict`](@ref), and [`cooccurrence_summary`](@ref) to partition abiotic
habitat filtering from residual biotic co-occurrence. Construct via [`fit_jsdm`](@ref).
"""
struct JSDMModel <: AbstractSDM
    family::Symbol
    link::Symbol
    n_sites::Int
    n_species::Int
    n_covariates::Int
    n_latent::Int
    alpha::Vector{Float64}          # S
    beta::Matrix{Float64}           # p x S
    loadings::Matrix{Float64}       # S x q (lower-triangular with nonnegative diagonal)
    latent_vars::Matrix{Float64}    # n x q posterior variational means a_i
    latent_vars_sd::Matrix{Float64} # n x q posterior variational marginal SDs
    species_names::Vector{Symbol}
    covariate_names::Vector{Symbol}
    loglik::Float64                 # Gaussian variational marginal log-likelihood (ELBO)
    aic::Float64
    aicc::Float64
    bic::Float64
    n_params::Int
    lambda2::Float64
    converged::Bool
end

# Parameter packing layout for JSDM VA:
# [1..S]: alpha
# [S+1 .. S+p*S]: beta (p x S, column-major)
# [next n_lam]: lower-triangular loadings Λ[j, r] for r in 1:q, j in r:S
# [next n*q]: variational means A (n x q)
# [next n*q*(q+1)/2]: per-site lower-triangular Cholesky factors L_i (log-diagonal τ, raw off-diag)
struct _JSDMLayout
    n::Int
    S::Int
    p::Int
    q::Int
    off_beta::Int
    off_lam::Int
    n_lam::Int
    off_a::Int
    off_L::Int
    n_L_site::Int
    total::Int
end

function _jsdm_layout(n::Int, S::Int, p::Int, q::Int)
    off_beta = S
    off_lam = off_beta + p * S
    n_lam = q == 0 ? 0 : (S * q - div(q * (q - 1), 2))
    off_a = off_lam + n_lam
    off_L = off_a + n * q
    n_L_site = div(q * (q + 1), 2)
    total = off_L + n * n_L_site
    return _JSDMLayout(n, S, p, q, off_beta, off_lam, n_lam, off_a, off_L, n_L_site, total)
end

function _jsdm_unpack_loadings!(Λ::Matrix{Float64}, θ::AbstractVector, lay::_JSDMLayout)
    fill!(Λ, 0.0)
    idx = lay.off_lam
    @inbounds for r in 1:lay.q
        for j in r:lay.S
            idx += 1
            Λ[j, r] = Float64(θ[idx])
        end
    end
    return Λ
end

function _jsdm_unpack_L!(L::Matrix{Float64}, θ::AbstractVector, lay::_JSDMLayout, i::Int)
    fill!(L, 0.0)
    idx = lay.off_L + (i - 1) * lay.n_L_site
    @inbounds for c in 1:lay.q
        idx += 1
        L[c, c] = exp(clamp(Float64(θ[idx]), -12.0, 6.0))
        for r in (c + 1):lay.q
            idx += 1
            L[r, c] = Float64(θ[idx])
        end
    end
    return L
end

# Exact analytic value & gradient of the negative Gaussian variational ELBO.
struct _JSDMVaObjective
    Y::Matrix{Float64}
    log_fact_Y::Float64
    X::Matrix{Float64}
    family::Symbol
    link::Symbol
    lay::_JSDMLayout
    lambda2::Float64
end

@inline function _bernoulli_psi_and_dpsi(z::Float64, link::Symbol)
    if link === :logit
        p = logistic(z)
        logf = _log_logistic(z)
        psi = 1.0 - p
        dpsi = -p * (1.0 - p)
        return logf, psi, dpsi
    else
        # Probit: log Φ(z), ψ(z) = φ(z)/Φ(z), ψ'(z) = -ψ(z)*(z + ψ(z))
        logf = _log_norm_cdf(z)
        if z > -6.0
            phi = exp(-0.5 * z * z) / sqrt(2.0 * pi)
            Φ = max(_norm_cdf(z), 1.0e-300)
            psi = phi / Φ
        else
            # Accurate Mills ratio inverse for extreme negative z: -z - 1/z + 2/z^3
            invz = 1.0 / z
            psi = -z - invz + 2.0 * invz^3
        end
        dpsi = -psi * (z + psi)
        return logf, psi, dpsi
    end
end

function _jsdm_elbo_and_grad!(
        G::Union{Nothing, Vector{Float64}}, obj::_JSDMVaObjective,
        θ::Vector{Float64}
    )
    lay = obj.lay
    n, S, p, q = lay.n, lay.S, lay.p, lay.q
    G !== nothing && fill!(G, 0.0)

    α = view(θ, 1:S)
    B = reshape(view(θ, (lay.off_beta + 1):(lay.off_beta + p * S)), p, S)
    Λ = zeros(Float64, S, q)
    q > 0 && _jsdm_unpack_loadings!(Λ, θ, lay)
    A = q > 0 ? reshape(view(θ, (lay.off_a + 1):(lay.off_a + n * q)), n, q) :
        zeros(Float64, n, 0)

    # Accumulators for gradients of α, B, Λ
    g_α = G === nothing ? zeros(Float64, 0) : zeros(Float64, S)
    g_B = G === nothing ? zeros(Float64, 0, 0) : zeros(Float64, p, S)
    g_Λ = G === nothing ? zeros(Float64, 0, 0) : zeros(Float64, S, q)

    elbo = -obj.log_fact_Y
    L = zeros(Float64, q, q)
    g_L = zeros(Float64, q, q)
    w_vec = zeros(Float64, q)
    Lw_vec = zeros(Float64, q)
    XB = p > 0 ? obj.X * B : zeros(Float64, n, S)

    @inbounds for i in 1:n
        if q > 0
            _jsdm_unpack_L!(L, θ, lay, i)
            G !== nothing && fill!(g_L, 0.0)
            # KL divergence contribution: +0.5 * (2*sum(log diag L) - ||L||_F^2 - ||a_i||^2 + q)
            kl_site = 0.5 * Float64(q)
            for c in 1:q
                kl_site += log(L[c, c]) - 0.5 * A[i, c]^2 - 0.5 * L[c, c]^2
                for r in (c + 1):q
                    kl_site -= 0.5 * L[r, c]^2
                end
            end
            elbo += kl_site
        end

        for j in 1:S
            μ = α[j] + XB[i, j]
            v = 0.0
            if q > 0
                for r in 1:q
                    μ += A[i, r] * Λ[j, r]
                end
                # w = L' * λ_j, v = ||w||^2
                for c in 1:q
                    s = 0.0
                    for r in c:q
                        s += L[r, c] * Λ[j, r]
                    end
                    w_vec[c] = s
                    v += s * s
                end
            end

            yij = obj.Y[i, j]
            g_μ = 0.0
            g_v = 0.0
            if obj.family === :poisson
                η_eff = clamp(μ + 0.5 * v, -40.0, 40.0)
                e_val = exp(η_eff)
                elbo += yij * μ - e_val
                g_μ = yij - e_val
                g_v = -0.5 * e_val
            else
                sgn = yij > 0.5 ? 1.0 : -1.0
                σ = sqrt(v)
                e_cell = 0.0
                gm_cell = 0.0
                gv_cell = 0.0
                for m in eachindex(_GH15_NODES)
                    ωm = _GH15_WEIGHTS[m]
                    z = sgn * (μ + σ * _GH15_NODES[m])
                    logf, psi, dpsi = _bernoulli_psi_and_dpsi(z, obj.link)
                    e_cell += ωm * logf
                    gm_cell += ωm * sgn * psi
                    gv_cell += 0.5 * ωm * dpsi
                end
                elbo += e_cell
                g_μ = gm_cell
                g_v = gv_cell
            end

            if G !== nothing
                g_α[j] += g_μ
                for k in 1:p
                    g_B[k, j] += g_μ * obj.X[i, k]
                end
                if q > 0
                    # ∂/∂a_i += g_μ * λ_j
                    for r in 1:q
                        G[lay.off_a + (r - 1) * n + i] -= g_μ * Λ[j, r]
                    end
                    # ∂/∂λ_j += g_μ * a_i + 2 * g_v * (L * w)
                    for r in 1:q
                        s = 0.0
                        for c in 1:r
                            s += L[r, c] * w_vec[c]
                        end
                        Lw_vec[r] = s
                        g_Λ[j, r] += g_μ * A[i, r] + 2.0 * g_v * s
                    end
                    # ∂/∂L_i += 2 * g_v * (λ_j * w') on lower triangle
                    two_gv = 2.0 * g_v
                    for c in 1:q
                        wc = two_gv * w_vec[c]
                        for r in c:q
                            g_L[r, c] += Λ[j, r] * wc
                        end
                    end
                end
            end
        end

        # Finalise site-i variational gradients (negated because Optim minimises -ELBO)
        if G !== nothing && q > 0
            for r in 1:q
                G[lay.off_a + (r - 1) * n + i] += A[i, r]
            end
            idx = lay.off_L + (i - 1) * lay.n_L_site
            for c in 1:q
                idx += 1
                lcc = L[c, c]
                # d(elbo)/d(τ_c) = g_L[c,c] * lcc + 1 - lcc^2
                G[idx] = -(g_L[c, c] * lcc + 1.0 - lcc * lcc)
                for r in (c + 1):q
                    idx += 1
                    G[idx] = -(g_L[r, c] - L[r, c])
                end
            end
        end
    end

    # Weak L2 penalty on slopes B and loadings Λ
    pen = 0.5 * obj.lambda2 * (sum(abs2, B) + sum(abs2, Λ))
    if G !== nothing
        @inbounds for j in 1:S
            G[j] = -g_α[j]
        end
        @inbounds for j in 1:S, k in 1:p
            G[lay.off_beta + (j - 1) * p + k] = -(g_B[k, j] - obj.lambda2 * B[k, j])
        end
        idx = lay.off_lam
        @inbounds for r in 1:q, j in r:S
            idx += 1
            G[idx] = -(g_Λ[j, r] - obj.lambda2 * Λ[j, r])
        end
    end
    return -(elbo - pen)
end

struct _JSDMF
    obj::_JSDMVaObjective
end
(f::_JSDMF)(θ::Vector{Float64}) = _jsdm_elbo_and_grad!(nothing, f.obj, θ)

struct _JSDMG!
    obj::_JSDMVaObjective
end
function (g::_JSDMG!)(G::Vector{Float64}, θ::Vector{Float64})
    _jsdm_elbo_and_grad!(G, g.obj, θ)
    return G
end

function _jsdm_init(
        Y::Matrix{Float64}, X::Matrix{Float64}, family::Symbol, link::Symbol,
        lay::_JSDMLayout, rng::AbstractRNG
    )
    n, S, p, q = lay.n, lay.S, lay.p, lay.q
    θ0 = zeros(Float64, lay.total)
    R = zeros(Float64, n, S)
    # 1. Per-species intercept + environmental slopes
    for j in 1:S
        yj = view(Y, :, j)
        if family === :poisson
            μj = mean(yj)
            αj = log(max(μj, 0.1))
            θ0[j] = αj
            # Quick ridge-stabilised log-linear slope initialisation if p > 0
            if p > 0
                z = log.(yj .+ 0.5) .- mean(log.(yj .+ 0.5))
                X_aug = hcat(ones(n), X)
                reg = Diagonal(vcat([0.0], fill(1.0, p)))
                b = (X_aug' * X_aug + reg) \ (X_aug' * log.(yj .+ 0.5))
                θ0[j] = b[1]
                for k in 1:p
                    θ0[lay.off_beta + (j - 1) * p + k] = b[k + 1]
                end
                η = clamp.(X_aug * b, -10.0, 10.0)
                μ_hat = exp.(η)
                R[:, j] .= clamp.((yj .- μ_hat) ./ sqrt.(μ_hat .+ 1.0), -3.0, 3.0)
            else
                R[:, j] .= clamp.(
                    (yj .- max(μj, 0.1)) ./ sqrt(max(μj, 0.1) + 1.0), -3.0,
                    3.0
                )
            end
        else
            pj = clamp(mean(yj), 0.05, 0.95)
            αj = link === :logit ? logit(pj) : quantile(Normal(), pj)
            if p > 0
                X_aug = hcat(ones(n), X)
                reg = Diagonal(vcat([0.0], fill(2.0, p)))
                z_resp = [y > 0.5 ? 1.5 : -1.5 for y in yj]
                b = (X_aug' * X_aug + reg) \ (X_aug' * z_resp)
                θ0[j] = b[1]
                for k in 1:p
                    θ0[lay.off_beta + (j - 1) * p + k] = b[k + 1]
                end
                η = X_aug * b
                p_hat = link === :logit ? logistic.(η) : _norm_cdf.(η)
                R[:, j] .= clamp.(
                    (yj .- p_hat) ./ sqrt.(p_hat .* (1.0 .- p_hat) .+ 0.05),
                    -3.0, 3.0
                )
            else
                θ0[j] = αj
                R[:, j] .= clamp.((yj .- pj) ./ sqrt(pj * (1.0 - pj) + 0.05), -3.0, 3.0)
            end
        end
    end

    if q > 0
        # 2. Rank-q SVD of residual matrix rotated to lower-triangular loadings
        F = svd(R)
        k_use = min(q, length(F.S))
        U0 = zeros(Float64, n, q)
        Λ0 = zeros(Float64, S, q)
        for r in 1:k_use
            s_val = sqrt(max(F.S[r], 1.0e-4) / sqrt(Float64(n * S)))
            U0[:, r] .= F.U[:, r] .* sqrt(Float64(n))
            Λ0[:, r] .= F.V[:, r] .* (F.S[r] / sqrt(Float64(n)))
        end
        if k_use < q
            for r in (k_use + 1):q
                U0[:, r] .= 0.1 .* randn(rng, n)
                Λ0[:, r] .= 0.1 .* randn(rng, S)
            end
        end
        # Rotate top q x q block of Λ0 to lower triangular via QR on transpose
        top_t = Matrix(Λ0[1:q, :]')
        Q_rot = Matrix(qr(top_t).Q)
        Λ_rot = Λ0 * Q_rot
        U_rot = U0 * Q_rot
        for r in 1:q
            if Λ_rot[r, r] < 0.0
                Λ_rot[:, r] .*= -1.0
                U_rot[:, r] .*= -1.0
            end
            # Ensure strictly zero upper triangle
            for j in 1:(r - 1)
                Λ_rot[j, r] = 0.0
            end
        end
        idx = lay.off_lam
        for r in 1:q, j in r:S
            idx += 1
            θ0[idx] = clamp(Λ_rot[j, r], -2.0, 2.0)
        end
        for r in 1:q, i in 1:n
            θ0[lay.off_a + (r - 1) * n + i] = clamp(U_rot[i, r], -2.0, 2.0)
        end
        # Initialise L_i = 0.5 * I_q => log diag = log(0.5)
        log_half = log(0.5)
        for i in 1:n
            idx_L = lay.off_L + (i - 1) * lay.n_L_site
            for c in 1:q
                idx_L += 1
                θ0[idx_L] = log_half
                idx_L += (q - c)
            end
        end
    end
    return θ0
end

"""
    fit_jsdm(Y::AbstractMatrix, X::Union{Nothing,AbstractMatrix}=nothing;
             n_latent=2, family=:bernoulli,
             link=(family === :poisson ? :log : :probit),
             species_names=nothing, covariate_names=nothing,
             lambda=1e-4, max_iter=800, rng=Xoshiro(1)) -> JSDMModel
    fit_jsdm(data::OccurrenceDataset; kwargs...) -> JSDMModel

Fit a Joint Species Distribution Model (Generalized Linear Latent Variable Model) to an
`n × S` site-by-species community matrix `Y` and optional `n × p` environmental covariate
matrix `X` with `n_latent` latent factors ``u_i \\sim \\mathcal{N}(0, I_q)``.

Supports:
- `family = :bernoulli` with `link = :probit` (default) or `link = :logit` (evaluated via
  15-point Gauss–Hermite quadrature inside the Gaussian variational lower bound), and
- `family = :poisson` with `link = :log` (exact closed-form Gaussian variational lower
  bound, following Hui et al. 2017).

Returns an immutable [`JSDMModel`](@ref).
"""
function fit_jsdm(
        Y::AbstractMatrix,
        X::Union{Nothing, AbstractMatrix} = nothing;
        n_latent::Integer = 2, family::Symbol = :bernoulli,
        link::Symbol = (family === :poisson ? :log : :probit),
        species_names = nothing, covariate_names = nothing,
        lambda::Real = 1.0e-4, max_iter::Integer = 800,
        rng::AbstractRNG = Xoshiro(1)
    )
    family in (:bernoulli, :poisson) ||
        throw(ArgumentError("family must be :bernoulli or :poisson, got :$family"))
    if family === :poisson
        link === :log ||
            throw(ArgumentError("poisson JSDM requires link = :log, got :$link"))
    else
        link in (:probit, :logit) ||
            throw(ArgumentError("bernoulli JSDM requires link = :probit or :logit, got :$link"))
    end
    Yf = _check_finite_matrix(Y, :Y)
    n, S = size(Yf)
    (n >= 2 && S >= 2) ||
        throw(ArgumentError("JSDM requires at least 2 sites and 2 species, got ($n, $S)"))
    if family === :bernoulli
        all(v -> v == 0.0 || v == 1.0, Yf) ||
            throw(ArgumentError("bernoulli JSDM requires 0/1 community entries"))
    else
        all(v -> v >= 0.0 && isinteger(v), Yf) ||
            throw(ArgumentError("poisson JSDM requires nonnegative integer counts"))
    end
    q = Int(n_latent)
    (0 <= q < S) ||
        throw(ArgumentError("n_latent must satisfy 0 <= n_latent < n_species ($S), got $q"))
    Xf = X === nothing ? zeros(Float64, n, 0) : _check_finite_matrix(X, :X)
    size(Xf, 1) == n ||
        throw(ArgumentError("X rows ($(size(Xf, 1))) must match Y sites ($n)"))
    p = size(Xf, 2)
    lam = Float64(lambda)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))

    snames = _clean_names(species_names, S, "sp")
    cnames = p == 0 ? Symbol[] : _clean_names(covariate_names, p, "x")
    lay = _jsdm_layout(n, S, p, q)
    log_fact_Y = family === :poisson ? sum(loggamma(y + 1.0) for y in Yf) : 0.0
    obj = _JSDMVaObjective(Yf, log_fact_Y, Xf, family, link, lay, lam)
    θ0 = _jsdm_init(Yf, Xf, family, link, lay, rng)

    f_fn = _JSDMF(obj)
    g_fn = _JSDMG!(obj)
    opts = Optim.Options(;
        iterations = Int(max_iter), g_tol = 1.0e-6, f_reltol = 1.0e-11,
        allow_f_increases = true
    )
    res = Optim.optimize(f_fn, g_fn, θ0, Optim.LBFGS(), opts)
    θ_hat = Vector{Float64}(Optim.minimizer(res))
    conv = Optim.converged(res)

    # Unpenalised variational marginal log-likelihood (ELBO)
    unpen_obj = _JSDMVaObjective(Yf, log_fact_Y, Xf, family, link, lay, 0.0)
    ll = -_jsdm_elbo_and_grad!(nothing, unpen_obj, θ_hat)

    α_hat = copy(θ_hat[1:S])
    B_hat = p > 0 ? copy(reshape(θ_hat[(lay.off_beta + 1):(lay.off_beta + p * S)], p, S)) :
        zeros(Float64, 0, S)
    Λ_hat = zeros(Float64, S, q)
    q > 0 && _jsdm_unpack_loadings!(Λ_hat, θ_hat, lay)
    A_hat = q > 0 ? copy(reshape(θ_hat[(lay.off_a + 1):(lay.off_a + n * q)], n, q)) :
        zeros(Float64, n, 0)
    A_sd = zeros(Float64, n, q)
    if q > 0
        L_tmp = zeros(Float64, q, q)
        for i in 1:n
            _jsdm_unpack_L!(L_tmp, θ_hat, lay, i)
            for r in 1:q
                s2 = 0.0
                for c in 1:r
                    s2 += L_tmp[r, c]^2
                end
                A_sd[i, r] = sqrt(s2)
            end
        end
        # Sign convention: diagonal Λ[r, r] >= 0
        for r in 1:q
            if Λ_hat[r, r] < 0.0
                Λ_hat[:, r] .*= -1.0
                A_hat[:, r] .*= -1.0
            end
        end
    end

    n_params = S + p * S + lay.n_lam
    aic_val = -2.0 * ll + 2.0 * n_params
    aicc_val = _aicc(ll, n_params, n * S)
    bic_val = -2.0 * ll + n_params * log(Float64(n * S))
    return JSDMModel(
        family, link, n, S, p, q, α_hat, B_hat, Λ_hat, A_hat, A_sd, snames,
        cnames, ll, aic_val, aicc_val, bic_val, n_params, lam, conv
    )
end

function fit_jsdm(data::OccurrenceDataset; kwargs...)
    data.kind === :community ||
        throw(ArgumentError("fit_jsdm requires a :community dataset, got :$(data.kind)"))
    return fit_jsdm(
        data.response::Matrix{Float64}, data.covariates;
        species_names = data.species_names,
        covariate_names = data.covariate_names, kwargs...
    )
end

function _cov2cor_safe(Σ::Matrix{Float64})
    S = size(Σ, 1)
    R = zeros(Float64, S, S)
    d = [sqrt(max(Σ[j, j], 0.0)) for j in 1:S]
    for j in 1:S, i in 1:S
        if i == j
            R[i, j] = 1.0
        elseif d[i] > 1.0e-12 && d[j] > 1.0e-12
            R[i, j] = clamp(Σ[i, j] / (d[i] * d[j]), -1.0, 1.0)
        else
            R[i, j] = 0.0
        end
    end
    return R
end

"""
    environmental_correlation(jsdm::JSDMModel, X::AbstractMatrix) -> Matrix{Float64}

Compute the `S × S` species-by-species abiotic environmental response correlation matrix
``R_{\\mathrm{env}} = \\operatorname{cor}(X B)`` induced by shared responses to observed
environmental covariates `X`.
"""
function environmental_correlation(jsdm::JSDMModel, X::AbstractMatrix)
    Xf = _check_finite_matrix(X, :X)
    size(Xf, 2) == jsdm.n_covariates ||
        throw(
        ExtrapolationError(
            :X, size(Xf, 2),
            "expected $(jsdm.n_covariates) covariates, got $(size(Xf, 2))"
        )
    )
    jsdm.n_covariates == 0 && return Matrix{Float64}(I, jsdm.n_species, jsdm.n_species)
    E = Xf * jsdm.beta
    Σ = cov(E; dims = 1)
    return _cov2cor_safe(Matrix{Float64}(Σ))
end

"""
    residual_correlation(jsdm::JSDMModel; include_error=false) -> Matrix{Float64}

Compute the `S × S` species-by-species residual correlation matrix ``R_{\\mathrm{res}}``
from the fitted latent factor loadings ``\\Lambda``.

- `include_error = false` (default, matching `gllvm::getResidualCor` latent-scale
  correlations): returns ``\\operatorname{cov2cor}(\\Lambda \\Lambda^\\top)``.
- `include_error = true`: adds the link-scale error variance (``1`` for `:probit`,
  ``\\pi^2 / 3`` for `:logit`, ``1`` for `:poisson`) to the diagonal, returning
  ``\\operatorname{cov2cor}(\\Lambda \\Lambda^\\top + \\sigma_e^2 I_S)`` (total latent
  probit/logit correlation, as in Ovaskainen et al. 2017).
"""
function residual_correlation(jsdm::JSDMModel; include_error::Bool = false)
    S = jsdm.n_species
    jsdm.n_latent == 0 && return Matrix{Float64}(I, S, S)
    Σ = jsdm.loadings * jsdm.loadings'
    if include_error
        σ2 = jsdm.link === :logit ? (pi^2 / 3.0) : 1.0
        for j in 1:S
            Σ[j, j] += σ2
        end
    end
    return _cov2cor_safe(Σ)
end

"""
    species_richness_predict(jsdm::JSDMModel, X_new::AbstractMatrix;
                             n_draws=500, rng=Xoshiro(1))

Predict marginal species occurrence probabilities (and abundances for `:poisson`),
expected site-level species richness, and richness predictive standard deviation at new
environmental sites `X_new` by integrating over latent factors ``u \\sim \\mathcal{N}(0, I_q)``.

Returns a `NamedTuple` containing:
- `species_prob`: `n_new × S` matrix of marginal occurrence probabilities ``P(Y_{ij} \\ge 1 \\mid x_i)``,
- `expected_richness`: length-`n_new` vector of expected species counts ``\\sum_j P(Y_{ij} \\ge 1 \\mid x_i)``,
- `richness_sd`: length-`n_new` vector of predictive richness standard deviations accounting
  for latent biotic co-occurrence across species, and
- `expected_abundance`: `n_new × S` matrix of expected counts (for `:poisson`, else `species_prob`).
"""
function species_richness_predict(
        jsdm::JSDMModel, X_new::AbstractMatrix;
        n_draws::Integer = 500, rng::AbstractRNG = Xoshiro(1)
    )
    Xf = _check_finite_matrix(X_new, :X_new)
    size(Xf, 2) == jsdm.n_covariates ||
        throw(
        ExtrapolationError(
            :X_new, size(Xf, 2),
            "expected $(jsdm.n_covariates) covariates, got $(size(Xf, 2))"
        )
    )
    nd = Int(n_draws)
    nd >= 10 || throw(ArgumentError("n_draws must be >= 10, got $n_draws"))
    n_new = size(Xf, 1)
    S = jsdm.n_species
    q = jsdm.n_latent
    base = repeat(jsdm.alpha', n_new, 1)
    if jsdm.n_covariates > 0
        base .+= Xf * jsdm.beta
    end
    sp_prob = zeros(Float64, n_new, S)
    exp_ab = zeros(Float64, n_new, S)
    rich_sd = zeros(Float64, n_new)

    if q == 0
        for j in 1:S, i in 1:n_new
            η = base[i, j]
            if jsdm.family === :poisson
                λ = exp(clamp(η, -40.0, 40.0))
                exp_ab[i, j] = λ
                sp_prob[i, j] = -expm1(-λ)
            elseif jsdm.link === :logit
                p = logistic(η)
                sp_prob[i, j] = p
                exp_ab[i, j] = p
            else
                p = _norm_cdf(η)
                sp_prob[i, j] = p
                exp_ab[i, j] = p
            end
        end
        for i in 1:n_new
            rich_sd[i] = sqrt(sum(sp_prob[i, j] * (1.0 - sp_prob[i, j]) for j in 1:S))
        end
        return (;
            species_prob = sp_prob, expected_richness = vec(sum(sp_prob; dims = 2)),
            richness_sd = rich_sd, expected_abundance = exp_ab,
        )
    end

    # Monte Carlo integration over u ~ N(0, I_q) captures full co-occurrence covariance in richness SD
    U_mc = randn(rng, nd, q)
    UL = U_mc * jsdm.loadings'  # nd x S
    row_rich = Vector{Float64}(undef, nd)
    row_var = Vector{Float64}(undef, nd)
    @inbounds for i in 1:n_new
        for d in 1:nd
            r_sum = 0.0
            v_sum = 0.0
            for j in 1:S
                η = base[i, j] + UL[d, j]
                if jsdm.family === :poisson
                    λ = exp(clamp(η, -35.0, 35.0))
                    p_occ = -expm1(-λ)
                    exp_ab[i, j] += λ
                elseif jsdm.link === :logit
                    p_occ = logistic(η)
                    exp_ab[i, j] += p_occ
                else
                    p_occ = _norm_cdf(η)
                    exp_ab[i, j] += p_occ
                end
                sp_prob[i, j] += p_occ
                r_sum += p_occ
                v_sum += p_occ * (1.0 - p_occ)
            end
            row_rich[d] = r_sum
            row_var[d] = v_sum
        end
        # Law of total variance: Var(R) = E[Var(R | u)] + Var(E[R | u])
        rich_sd[i] = sqrt(max(mean(row_var) + var(row_rich), 0.0))
    end
    sp_prob ./= nd
    exp_ab ./= nd
    return (;
        species_prob = sp_prob, expected_richness = vec(sum(sp_prob; dims = 2)),
        richness_sd = rich_sd, expected_abundance = exp_ab,
    )
end

"""
    cooccurrence_summary(jsdm::JSDMModel, X::AbstractMatrix;
                         threshold=0.3, include_error=false)

Summarise pairwise species associations into a `Tables.jl`-compatible vector of
`NamedTuple`s separating abiotic environmental correlations (`r_env`) from residual biotic
co-occurrence (`r_res`).

Pairs with `|r_env| >= threshold` or `|r_res| >= threshold` are classified as
`:abiotic_and_biotic`, `:abiotic_only`, `:biotic_only`, or `:weak`.
"""
function cooccurrence_summary(
        jsdm::JSDMModel, X::AbstractMatrix;
        threshold::Real = 0.3, include_error::Bool = false
    )
    thr = Float64(threshold)
    (isfinite(thr) && 0.0 <= thr <= 1.0) ||
        throw(ArgumentError("threshold must lie in [0, 1], got $threshold"))
    R_env = environmental_correlation(jsdm, X)
    R_res = residual_correlation(jsdm; include_error)
    S = jsdm.n_species
    rows = NamedTuple{
        (:species_a, :species_b, :r_env, :r_res, :classification),
        Tuple{Symbol, Symbol, Float64, Float64, Symbol},
    }[]
    for j in 1:(S - 1), k in (j + 1):S
        re = R_env[j, k]
        rr = R_res[j, k]
        ae = abs(re) >= thr
        ar = abs(rr) >= thr
        cls = if ae && ar
            :abiotic_and_biotic
        elseif ae
            :abiotic_only
        elseif ar
            :biotic_only
        else
            :weak
        end
        push!(
            rows,
            (;
                species_a = jsdm.species_names[j], species_b = jsdm.species_names[k],
                r_env = re, r_res = rr, classification = cls,
            )
        )
    end
    return rows
end

"""
    simulate_jsdm(X::AbstractMatrix, alpha::AbstractVector, beta::AbstractMatrix,
                  loadings::AbstractMatrix; family=:bernoulli,
                  link=(family === :poisson ? :log : :probit), rng=Xoshiro(1))

Simulate a multi-species community matrix `Y` (`n × S`) from a Generalized Linear Latent
Variable Model with covariates `X` (`n × p`), intercepts `alpha` (`S`), environmental
slopes `beta` (`p × S`), and latent factor loadings `loadings` (`S × q`).

Returns `(; Y, U, eta, R_env, R_res)`.
"""
function simulate_jsdm(
        X::AbstractMatrix, alpha::AbstractVector{<:Real},
        beta::AbstractMatrix{<:Real}, loadings::AbstractMatrix{<:Real};
        family::Symbol = :bernoulli,
        link::Symbol = (family === :poisson ? :log : :probit),
        rng::AbstractRNG = Xoshiro(1)
    )
    family in (:bernoulli, :poisson) ||
        throw(ArgumentError("family must be :bernoulli or :poisson, got :$family"))
    Xf = _check_finite_matrix(X, :X)
    n, p = size(Xf)
    α = Float64.(collect(alpha))
    B = Matrix{Float64}(beta)
    Λ = Matrix{Float64}(loadings)
    S = length(α)
    size(B) == (p, S) ||
        throw(ArgumentError("beta size $(size(B)) must be ($p, $S)"))
    size(Λ, 1) == S ||
        throw(ArgumentError("loadings rows ($(size(Λ, 1))) must match $S species"))
    q = size(Λ, 2)
    U = randn(rng, n, q)
    η = repeat(α', n, 1) .+ Xf * B .+ U * Λ'
    Y = zeros(Float64, n, S)
    for j in 1:S, i in 1:n
        if family === :poisson
            Y[i, j] = Float64(rand(rng, Poisson(exp(clamp(η[i, j], -30.0, 12.0)))))
        elseif link === :logit
            Y[i, j] = rand(rng) < logistic(η[i, j]) ? 1.0 : 0.0
        else
            Y[i, j] = rand(rng) < _norm_cdf(η[i, j]) ? 1.0 : 0.0
        end
    end
    R_env = p > 0 ? _cov2cor_safe(Matrix{Float64}(cov(Xf * B; dims = 1))) :
        Matrix{Float64}(I, S, S)
    R_res = q > 0 ? _cov2cor_safe(Λ * Λ') : Matrix{Float64}(I, S, S)
    return (; Y, U, eta = η, R_env, R_res)
end
