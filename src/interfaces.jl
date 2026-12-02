# StatsAPI, EcologicalInterfaces, SpatialManagementProblem, weak-dependency extension
# stubs (zero precompilation method overwrites), Tables.jl row access, and Base.show.

# ==============================================================================
# 1. StatsAPI implementations
# ==============================================================================

function StatsAPI.coef(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        }
    )
    return copy(m.coef)
end
function StatsAPI.vcov(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        }
    )
    return copy(m.vcov)
end
function StatsAPI.stderror(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        }
    )
    return copy(m.se)
end
function StatsAPI.loglikelihood(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM,
            IntegratedSDM,
            OccupancySDM, JSDMModel,
        }
    )
    return m.loglik
end
function StatsAPI.aic(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM, JSDMModel,
        }
    )
    return m.aic
end
function StatsAPI.aicc(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM, JSDMModel,
        }
    )
    return m.aicc
end
StatsAPI.nobs(m::IPPPModel) = m.n_presences
StatsAPI.nobs(m::MaxEntModel) = m.n_presences
StatsAPI.nobs(m::PresenceAbsenceSDM) = m.n_obs
StatsAPI.nobs(m::IntegratedSDM) = m.n_po + m.n_pa
StatsAPI.nobs(m::OccupancySDM) = m.n_sites
StatsAPI.nobs(m::JSDMModel) = m.n_sites * m.n_species
function StatsAPI.predict(m::AbstractSDM, X::AbstractMatrix; kwargs...)
    return predict_suitability(m, X; kwargs...)
end

function StatsAPI.confint(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        }; level::Real = 0.95
    )
    (0.0 < level < 1.0) || throw(ArgumentError("level must lie in (0, 1), got $level"))
    z = quantile(Normal(), 0.5 + 0.5 * Float64(level))
    return hcat(m.coef .- z .* m.se, m.coef .+ z .* m.se)
end

# ==============================================================================
# 2. EcologicalInterfaces: parameter_draws & draw_weights
# ==============================================================================

function EcologicalInterfaces.draw_weights(::AbstractSDM; n_draws::Integer = 1000)
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / nd, nd)
end

function EcologicalInterfaces.parameter_draws(
        m::Union{
            IPPPModel, MaxEntModel,
            PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        };
        n_draws::Integer = 1000, seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), m.coef, m.vcov, nd)
    syms = Tuple(m.param_names)
    cols = Tuple(Vector{Float64}(vec(view(Z, j, :))) for j in eachindex(m.param_names))
    return NamedTuple{syms}(cols)
end

# Helper to rebuild a fitted parametric SDM with a drawn coefficient vector (immutably)
function _model_with_coef(m::IPPPModel, θ::Vector{Float64})
    return IPPPModel(
        θ[1], copy(θ[2:end]), copy(θ), m.se, m.vcov, m.param_names,
        m.feature_spec, m.loglik, m.aic, m.aicc, m.n_presences,
        m.n_background, m.lambda2, m.domain_area, m.log_Z, m.eta_offset,
        m.entropy, m.converged
    )
end

function _model_with_coef(m::MaxEntModel, θ::Vector{Float64})
    return MaxEntModel(
        copy(θ), copy(θ), m.se, m.vcov, m.param_names, m.feature_spec,
        m.loglik, m.objective, m.aic, m.aicc, m.n_presences,
        m.n_background, m.lambda2, m.domain_area, m.log_Z, m.eta_offset,
        m.entropy, m.converged
    )
end

function _model_with_coef(m::PresenceAbsenceSDM, θ::Vector{Float64})
    return PresenceAbsenceSDM(
        m.link, θ[1], copy(θ[2:end]), copy(θ), m.se, m.vcov,
        m.param_names, m.feature_spec, m.loglik, m.deviance,
        m.null_deviance, m.aic, m.aicc, m.n_obs, m.lambda2,
        m.converged
    )
end

function _model_with_coef(m::IntegratedSDM, θ::Vector{Float64})
    p_env = length(m.beta)
    return IntegratedSDM(
        θ[1], θ[2], copy(θ[3:(2 + p_env)]), copy(θ[(3 + p_env):end]),
        copy(θ), m.se, m.vcov, m.param_names, m.env_names, m.bias_names,
        m.loglik, m.loglik_po, m.loglik_pa, m.aic, m.aicc, m.n_po, m.n_pa,
        m.n_background, m.lambda2, m.converged
    )
end

function _model_with_coef(m::OccupancySDM, θ::Vector{Float64})
    p_occ = length(m.beta_occ)
    return OccupancySDM(
        θ[1], copy(θ[2:(1 + p_occ)]), θ[2 + p_occ],
        copy(θ[(3 + p_occ):end]), copy(θ), m.se, m.vcov, m.param_names,
        m.occ_names, m.det_names, m.loglik, m.aic, m.aicc, m.n_sites,
        m.n_visits, m.naive_occupancy, m.mean_psi, m.mean_p, m.lambda2,
        m.converged
    )
end

function _apply_param_draw(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        }, θ::NamedTuple
    )
    c = copy(m.coef)
    for (j, nm) in enumerate(m.param_names)
        if hasproperty(θ, nm)
            c[j] = Float64(getproperty(θ, nm))
        end
    end
    return _model_with_coef(m, c)
end

_apply_param_draw(m::AbstractSDM, ::NamedTuple) = m

# ==============================================================================
# 3. EcologicalInterfaces: SpatialManagementProblem
# ==============================================================================

"""
    SpatialManagementProblem(model::AbstractSDM, grid::EnvironmentalGrid;
                             action_effect=(grid, action) -> grid,
                             prediction_type=:cloglog, threshold=0.5,
                             action=no_intervention, parameters=NamedTuple())

Immutable spatial conservation-decision problem wrapping a fitted SDM and an
[`EnvironmentalGrid`](@ref), implementing the four `EcologicalInterfaces` simulation
adapter verbs (`with_parameters`, `apply_action`, `simulate`, and `outcome`).

- `action_effect(grid, action)` returns either a modified [`EnvironmentalGrid`](@ref) or a
  `(grid_new, multiplier_matrix)` tuple describing how management `action` (such as
  `:protect_corridor`, `:restore_habitat`, `:assisted_migration`, or `no_intervention`)
  alters landscape covariates or cell-level persistence multipliers.
- `simulate(prob; rng)` projects suitability under `(prob.model, prob.action)` and draws a
  reproducible spatial occupancy realisation using `rng` (aligned for common random numbers
  across actions).
- `outcome(prob, sol)` returns `(; expected_occupied_area, mean_suitability,
  realized_occupied_area, persisted)`.
"""
struct SpatialManagementProblem{M <: AbstractSDM, F, A, P <: NamedTuple}
    model::M
    grid::EnvironmentalGrid
    action_effect::F
    prediction_type::Symbol
    threshold::Float64
    action::A
    parameters::P
    function SpatialManagementProblem(
            model::M, grid::EnvironmentalGrid;
            action_effect::F = (g, _) -> g,
            prediction_type::Symbol = :cloglog,
            threshold::Real = 0.5,
            action::A = no_intervention,
            parameters::P = NamedTuple()
        ) where {
            M <: AbstractSDM, F,
            A, P <: NamedTuple,
        }
        return new{M, F, A, P}(
            model, grid, action_effect, prediction_type, Float64(threshold),
            action, parameters
        )
    end
end

function EcologicalInterfaces.with_parameters(prob::SpatialManagementProblem, θ::NamedTuple)
    m_new = _apply_param_draw(prob.model, θ)
    return SpatialManagementProblem(
        m_new, prob.grid; action_effect = prob.action_effect,
        prediction_type = prob.prediction_type,
        threshold = prob.threshold, action = prob.action,
        parameters = merge(prob.parameters, θ)
    )
end

function EcologicalInterfaces.apply_action(prob::SpatialManagementProblem, ::NoIntervention)
    return prob
end

function EcologicalInterfaces.apply_action(prob::SpatialManagementProblem, action)
    return SpatialManagementProblem(
        prob.model, prob.grid;
        action_effect = prob.action_effect,
        prediction_type = prob.prediction_type,
        threshold = prob.threshold, action = action,
        parameters = prob.parameters
    )
end

function EcologicalInterfaces.simulate(
        prob::SpatialManagementProblem;
        rng::AbstractRNG = Xoshiro(1)
    )
    eff = prob.action === no_intervention ? prob.grid :
        prob.action_effect(prob.grid, prob.action)
    g_use, mult = eff isa Tuple ? (eff[1]::EnvironmentalGrid, eff[2]::AbstractMatrix) :
        (eff::EnvironmentalGrid, nothing)
    pred = spatial_predict(prob.model, g_use; type = prob.prediction_type)
    vals = copy(pred.values)
    if mult !== nothing
        size(mult) == size(vals) ||
            throw(
            SpatialDomainError(
                :multiplier, size(mult),
                "action multiplier size $(size(mult)) != $(size(vals))"
            )
        )
        @inbounds for idx in eachindex(vals)
            if isfinite(vals[idx])
                vals[idx] = clamp(vals[idx] * Float64(mult[idx]), 0.0, 1.0)
            end
        end
    end
    xe = _cell_edges(g_use.xs)
    ye = _cell_edges(g_use.ys)
    dx = diff(xe)
    dy = diff(ye)
    ny, nx = length(g_use.ys), length(g_use.xs)
    exp_area = 0.0
    real_area = 0.0
    suit_sum = 0.0
    n_valid = 0
    for j in 1:nx, i in 1:ny
        u = rand(rng)  # draw per cell unconditionally so CRN aligns across masks/actions
        g_use.mask[i, j] || continue
        v = vals[i, j]
        isfinite(v) || continue
        p_cell = clamp(v, 0.0, 1.0)
        a = dx[j] * dy[i]
        exp_area += p_cell * a
        suit_sum += p_cell
        n_valid += 1
        u < p_cell && (real_area += a)
    end
    mean_suit = n_valid > 0 ? suit_sum / n_valid : 0.0
    return (;
        prediction = SpatialPrediction(g_use, vals, pred.se, pred.scale, pred.model_type),
        expected_occupied_area = exp_area, mean_suitability = mean_suit,
        realized_occupied_area = real_area, persisted = real_area > 0.0 ? 1.0 : 0.0,
        action = prob.action,
    )
end

function EcologicalInterfaces.outcome(::SpatialManagementProblem, sol::NamedTuple)
    return (;
        expected_occupied_area = sol.expected_occupied_area,
        mean_suitability = sol.mean_suitability,
        realized_occupied_area = sol.realized_occupied_area,
        persisted = sol.persisted,
    )
end

# ==============================================================================
# 4. Weak-Dependency Extension Stubs (Base.get_extension — zero overwrites!)
# ==============================================================================

"""
    fit_gam_sdm(X::AbstractMatrix, y::AbstractVector; covariate_names=nothing,
                link=:logit, k=10, method=:REML, bs=:tp, weights=nothing,
                offset=nothing) -> GAMSDM

Fit a penalised-spline Generalised Additive Species Distribution Model using `GAM.gam`
with binomial family and `:logit` or `:cloglog` link.

Requires `using GAM` (extension `EcologicalDistributionModelsGAMExt`).
"""
function fit_gam_sdm(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalDistributionModels,
        :EcologicalDistributionModelsGAMExt
    )
    ext === nothing && throw(MissingSDMExtensionError(:fit_gam_sdm, :GAM))
    return ext._fit_gam_sdm(args...; kwargs...)
end

"""
    fit_bart_sdm(X::AbstractMatrix, y::AbstractVector; covariate_names=nothing,
                 link=:probit, ntrees=50, nburn=200, nsave=200, nthin=1,
                 nchains=1, seed=1, kwargs...) -> BARTSDM

Fit a Bayesian Additive Regression Trees Species Distribution Model using
`BayesianAdditiveRegressionTrees` (`:probit`, `:logit`, or `:cloglog` link), yielding full
posterior mean and standard-deviation suitability surfaces.

Requires `using BayesianAdditiveRegressionTrees` (extension
`EcologicalDistributionModelsBARTExt`).
"""
function fit_bart_sdm(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalDistributionModels,
        :EcologicalDistributionModelsBARTExt
    )
    ext === nothing &&
        throw(MissingSDMExtensionError(:fit_bart_sdm, :BayesianAdditiveRegressionTrees))
    return ext._fit_bart_sdm(args...; kwargs...)
end

"""
    spatial_outcome_table(model_or_problem, args...; kwargs...) -> OutcomeTable

Propagate posterior parameter draws from a fitted SDM (or [`SpatialManagementProblem`](@ref)
or [`SDMEnsemble`](@ref)) across spatial management actions using common random numbers
and return a `DecisionAnalysis.OutcomeTable`.

Requires `using DecisionAnalysis` (extension
`EcologicalDistributionModelsDecisionAnalysisExt`).
"""
function spatial_outcome_table(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalDistributionModels,
        :EcologicalDistributionModelsDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingSDMExtensionError(:spatial_outcome_table, :DecisionAnalysis))
    return ext._spatial_outcome_table(args...; kwargs...)
end

"""
    sdm_decision_problem(model_or_problem, args...; kwargs...) -> DecisionProblem

Build a `DecisionAnalysis.DecisionProblem` over posterior SDM draws and spatial management
actions, ready for `DecisionAnalysis.decide`, `evpi`, `evppi`, and `DecisionReport`.

Requires `using DecisionAnalysis` (extension
`EcologicalDistributionModelsDecisionAnalysisExt`).
"""
function sdm_decision_problem(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalDistributionModels,
        :EcologicalDistributionModelsDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingSDMExtensionError(:sdm_decision_problem, :DecisionAnalysis))
    return ext._sdm_decision_problem(args...; kwargs...)
end

"""
    from_raster_stack(rs; crs=nothing) -> EnvironmentalGrid

Convert a `Rasters.RasterStack` or `Rasters.Raster` into an [`EnvironmentalGrid`](@ref).

Requires `using Rasters` (extension `EcologicalDistributionModelsRastersExt`).
"""
function from_raster_stack(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalDistributionModels,
        :EcologicalDistributionModelsRastersExt
    )
    ext === nothing && throw(MissingSDMExtensionError(:from_raster_stack, :Rasters))
    return ext._from_raster_stack(args...; kwargs...)
end

"""
    to_raster_stack(obj) -> RasterStack | Raster

Convert an [`EnvironmentalGrid`](@ref) or [`SpatialPrediction`](@ref) into a
`Rasters.RasterStack` or `Rasters.Raster`.

Requires `using Rasters` (extension `EcologicalDistributionModelsRastersExt`).
"""
function to_raster_stack(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalDistributionModels,
        :EcologicalDistributionModelsRastersExt
    )
    ext === nothing && throw(MissingSDMExtensionError(:to_raster_stack, :Rasters))
    return ext._to_raster_stack(args...; kwargs...)
end

# ==============================================================================
# 5. Tables.jl Interfaces
# ==============================================================================

Tables.istable(::Type{EnvironmentalGrid}) = true
Tables.columnaccess(::Type{EnvironmentalGrid}) = true
Tables.columns(g::EnvironmentalGrid) = grid_to_table(g; masked_only = true)

Tables.istable(::Type{SpatialPrediction}) = true
Tables.rowaccess(::Type{SpatialPrediction}) = true
function Tables.rows(p::SpatialPrediction)
    g = p.grid
    ny, nx = length(g.ys), length(g.xs)
    rows = NamedTuple[]
    for j in 1:nx, i in 1:ny
        g.mask[i, j] || continue
        if p.se === nothing
            push!(rows, (; x = g.xs[j], y = g.ys[i], value = p.values[i, j]))
        else
            push!(rows, (; x = g.xs[j], y = g.ys[i], value = p.values[i, j], se = p.se[i, j]))
        end
    end
    return rows
end

function Tables.istable(
        ::Type{
            <:Union{
                IPPPModel, MaxEntModel, PresenceAbsenceSDM,
                IntegratedSDM,
                OccupancySDM,
            },
        }
    )
    return true
end
function Tables.rowaccess(
        ::Type{
            <:Union{
                IPPPModel, MaxEntModel, PresenceAbsenceSDM,
                IntegratedSDM,
                OccupancySDM,
            },
        }
    )
    return true
end
function Tables.rows(
        m::Union{
            IPPPModel, MaxEntModel, PresenceAbsenceSDM, IntegratedSDM,
            OccupancySDM,
        }
    )
    ci = StatsAPI.confint(m)
    return [
        (;
            parameter = m.param_names[i], estimate = m.coef[i], se = m.se[i],
            lower_95 = ci[i, 1], upper_95 = ci[i, 2],
        ) for i in eachindex(m.coef)
    ]
end

Tables.istable(::Type{CVResult}) = true
Tables.rowaccess(::Type{CVResult}) = true
Tables.rows(r::CVResult) = r.fold_metrics

Tables.istable(::Type{SDMEnsemble}) = true
Tables.rowaccess(::Type{SDMEnsemble}) = true
function Tables.rows(e::SDMEnsemble)
    return [
        (;
            model = e.model_names[i], type = nameof(typeof(e.models[i])),
            weight = e.weights[i],
        ) for i in eachindex(e.models)
    ]
end

# ==============================================================================
# 6. Plain-Text Base.show Formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function _print_table(io::IO, headers::Vector{String}, rows::Vector{Vector{String}})
    ncol = length(headers)
    widths = [length(h) for h in headers]
    for r in rows, j in 1:ncol
        widths[j] = max(widths[j], length(r[j]))
    end
    print(io, "  ", rpad(headers[1], widths[1]))
    for j in 2:ncol
        print(io, "  ", lpad(headers[j], widths[j]))
    end
    println(io)
    print(io, "  ", repeat("-", widths[1]))
    for j in 2:ncol
        print(io, "  ", repeat("-", widths[j]))
    end
    for r in rows
        println(io)
        print(io, "  ", rpad(r[1], widths[1]))
        for j in 2:ncol
            print(io, "  ", lpad(r[j], widths[j]))
        end
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", g::EnvironmentalGrid)
    ny, nx = length(g.ys), length(g.xs)
    ext = EcologicalInterfaces.spatial_extent(g)
    res = EcologicalInterfaces.spatial_resolution(g)
    println(
        io, "EnvironmentalGrid (", ny, " x ", nx, " cells, ", count(g.mask),
        " valid; crs=", g.crs === nothing ? "none" : g.crs, ")"
    )
    println(
        io, "  extent: x in [", _fmt_num(ext.xmin; digits = 3), ", ",
        _fmt_num(ext.xmax; digits = 3), "], y in [", _fmt_num(ext.ymin; digits = 3), ", ",
        _fmt_num(ext.ymax; digits = 3), "] (dx=", _fmt_num(res.dx; digits = 3), ", dy=",
        _fmt_num(res.dy; digits = 3), ")"
    )
    print(
        io, "  layers (", length(g.layer_names), "): ",
        join(string.(g.layer_names), ", ")
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::SpatialPrediction)
    ny, nx = size(p.values)
    valid = filter(isfinite, vec(p.values))
    lo, hi = isempty(valid) ? (NaN, NaN) : extrema(valid)
    println(
        io, "SpatialPrediction (model=:", p.model_type, ", scale=:", p.scale, ", ",
        ny, " x ", nx, " grid, ", length(valid), " valid cells)"
    )
    print(
        io, "  range: [", _fmt_num(lo; digits = 4), ", ", _fmt_num(hi; digits = 4), "], ",
        "mean = ", isempty(valid) ? "NaN" : _fmt_num(mean(valid); digits = 4),
        p.se === nothing ? "" : " (SE available)"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::IPPPModel)
    println(
        io, "IPPPModel (m=", m.n_presences, " presences, Q=", m.n_background,
        " quadrature points; converged=", m.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(m.loglik; digits = 3), ", AIC = ",
        _fmt_num(m.aic; digits = 2), ", AICc = ", _fmt_num(m.aicc; digits = 2),
        ", lambda = ", _fmt_num(m.lambda2; digits = 4)
    )
    rows = [
        [String(m.param_names[i]), _fmt_num(m.coef[i]), _fmt_num(m.se[i])]
            for i in eachindex(m.coef)
    ]
    _print_table(io, ["parameter", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::MaxEntModel)
    println(
        io, "MaxEntModel (m=", m.n_presences, " presences, Q=", m.n_background,
        " background; entropy=", _fmt_num(m.entropy; digits = 3), ", converged=",
        m.converged, ")"
    )
    println(
        io, "  objective = ", _fmt_num(m.objective; digits = 4), ", logLik = ",
        _fmt_num(m.loglik; digits = 3), ", AIC = ", _fmt_num(m.aic; digits = 2)
    )
    rows = [
        [String(m.param_names[i]), _fmt_num(m.coef[i]), _fmt_num(m.se[i])]
            for i in eachindex(m.coef)
    ]
    _print_table(io, ["feature", "beta", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::PresenceAbsenceSDM)
    println(
        io, "PresenceAbsenceSDM (link=:", m.link, ", n=", m.n_obs,
        "; converged=", m.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(m.loglik; digits = 3), ", deviance = ",
        _fmt_num(m.deviance; digits = 2), " (null ", _fmt_num(m.null_deviance; digits = 2),
        "), AIC = ", _fmt_num(m.aic; digits = 2)
    )
    rows = [
        [String(m.param_names[i]), _fmt_num(m.coef[i]), _fmt_num(m.se[i])]
            for i in eachindex(m.coef)
    ]
    _print_table(io, ["parameter", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::IntegratedSDM)
    println(
        io, "IntegratedSDM (m_po=", m.n_po, ", n_pa=", m.n_pa, ", Q=",
        m.n_background, "; converged=", m.converged, ")"
    )
    println(
        io, "  joint logLik = ", _fmt_num(m.loglik; digits = 2), " (PO=",
        _fmt_num(m.loglik_po; digits = 2), ", PA=", _fmt_num(m.loglik_pa; digits = 2),
        "), AIC = ", _fmt_num(m.aic; digits = 2)
    )
    rows = [
        [String(m.param_names[i]), _fmt_num(m.coef[i]), _fmt_num(m.se[i])]
            for i in eachindex(m.coef)
    ]
    _print_table(io, ["parameter", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::OccupancySDM)
    println(
        io, "OccupancySDM (", m.n_sites, " sites x ", m.n_visits,
        " visits; converged=", m.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(m.loglik; digits = 3), ", AIC = ",
        _fmt_num(m.aic; digits = 2), ", naive = ", _fmt_num(m.naive_occupancy; digits = 3),
        ", mean psi = ", _fmt_num(m.mean_psi; digits = 3), ", mean p = ",
        _fmt_num(m.mean_p; digits = 3)
    )
    rows = [
        [String(m.param_names[i]), _fmt_num(m.coef[i]), _fmt_num(m.se[i])]
            for i in eachindex(m.coef)
    ]
    _print_table(io, ["parameter (logit)", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::JSDMModel)
    println(
        io, "JSDMModel (:", m.family, "/", m.link, ", ", m.n_sites, " sites x ",
        m.n_species, " species, p=", m.n_covariates, ", q=", m.n_latent,
        " latent factors; converged=", m.converged, ")"
    )
    print(
        io, "  VA logLik = ", _fmt_num(m.loglik; digits = 2), ", k = ", m.n_params,
        ", AIC = ", _fmt_num(m.aic; digits = 2), ", BIC = ", _fmt_num(m.bic; digits = 2)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::CVResult)
    println(
        io, "CVResult (", length(r.fold_metrics), " folds, n=",
        length(r.oof_predictions), ")"
    )
    println(
        io, "  pooled AUC = ", _fmt_num(r.auc; digits = 4), ", PR-AUC = ",
        _fmt_num(r.pr_auc; digits = 4), ", TSS = ", _fmt_num(r.tss; digits = 4),
        " (thr=", _fmt_num(r.tss_threshold; digits = 3), "), Brier = ",
        _fmt_num(r.brier; digits = 4)
    )
    print(
        io, "  mean fold AUC = ", _fmt_num(r.mean_fold_auc; digits = 4), " (SD ",
        _fmt_num(r.sd_fold_auc; digits = 4), "), calib slope = ",
        _fmt_num(r.calibration.slope; digits = 3)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::SDMEnsemble)
    println(io, "SDMEnsemble (", length(e.models), " models, weighting=:", e.method, ")")
    rows = [
        [
            String(e.model_names[i]), String(nameof(typeof(e.models[i]))),
            _fmt_num(e.weights[i]; digits = 4),
        ] for i in eachindex(e.models)
    ]
    _print_table(io, ["name", "model", "weight"], rows)
    return nothing
end
