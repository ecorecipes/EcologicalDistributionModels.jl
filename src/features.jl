# MaxEnt / IPPP feature engineering with frozen training standardisation & hinge knots.

const _VALID_FEATURE_CLASSES = (:linear, :quadratic, :product, :hinge)

"""
    FeatureSpec

Immutable feature-engineering specification fitted on training covariates so that novel or
future environmental grids can be transformed with the exact training hinge knots and
standardisation statistics.

Supported feature classes:
- `:linear`: raw predictors ``x_j``.
- `:quadratic`: squared terms ``x_j^2``.
- `:product`: pairwise interactions ``x_j x_k`` (``j < k``).
- `:hinge`: forward hinge basis functions ``\\max(0, x_j - t_{jk})`` placed at `n_hinges`
  interior training quantiles per covariate.

Construct via [`build_feature_spec`](@ref) and apply via [`transform_features`](@ref).
"""
struct FeatureSpec
    covariate_names::Vector{Symbol}
    classes::Vector{Symbol}
    hinge_knots::Vector{Vector{Float64}}
    standardize::Bool
    means::Vector{Float64}
    scales::Vector{Float64}
    out_names::Vector{Symbol}
end

"""
    feature_names(spec::FeatureSpec) -> Vector{Symbol}

Return the ordered output column names produced by [`transform_features`](@ref)`(spec, X)`.
"""
feature_names(spec::FeatureSpec) = copy(spec.out_names)

function _raw_feature_matrix(X::Matrix{Float64}, classes::Vector{Symbol},
                             hinge_knots::Vector{Vector{Float64}})
    n, p = size(X)
    cols = Vector{Float64}[]
    if :linear in classes
        for j in 1:p
            push!(cols, copy(view(X, :, j)))
        end
    end
    if :quadratic in classes
        for j in 1:p
            push!(cols, [X[i, j] * X[i, j] for i in 1:n])
        end
    end
    if :product in classes
        for j in 1:(p - 1), k in (j + 1):p
            push!(cols, [X[i, j] * X[i, k] for i in 1:n])
        end
    end
    if :hinge in classes
        for j in 1:p
            for t in hinge_knots[j]
                push!(cols, [max(0.0, X[i, j] - t) for i in 1:n])
            end
        end
    end
    d = length(cols)
    Φ = Matrix{Float64}(undef, n, d)
    @inbounds for j in 1:d
        Φ[:, j] .= cols[j]
    end
    return Φ
end

"""
    build_feature_spec(X::AbstractMatrix; covariate_names=nothing,
                       classes=[:linear], n_hinges=4, standardize=true) -> FeatureSpec

Fit a [`FeatureSpec`](@ref) on reference covariate matrix `X` (`n × p`), recording interior
hinge quantiles and feature means/standard deviations for out-of-sample projection.
"""
function build_feature_spec(X::AbstractMatrix; covariate_names=nothing,
                            classes::AbstractVector{Symbol}=Symbol[:linear],
                            n_hinges::Integer=4, standardize::Bool=true)
    Xf = _check_finite_matrix(X, :X)
    n, p = size(Xf)
    n >= 1 && p >= 1 || throw(ArgumentError("X must be non-empty, got size $(size(Xf))"))
    cls = unique(Symbol[Symbol(c) for c in classes])
    isempty(cls) && throw(ArgumentError("classes must contain at least one feature class"))
    for c in cls
        c in _VALID_FEATURE_CLASSES ||
            throw(ArgumentError("unknown feature class :$c; expected one of $_VALID_FEATURE_CLASSES"))
    end
    nh = Int(n_hinges)
    nh >= 1 || throw(ArgumentError("n_hinges must be >= 1, got $n_hinges"))
    cnames = _clean_names(covariate_names, p, "x")
    hinge_knots = Vector{Vector{Float64}}(undef, p)
    for j in 1:p
        if :hinge in cls
            probs = [k / (nh + 1) for k in 1:nh]
            ks = unique(Float64[quantile(view(Xf, :, j), pr) for pr in probs])
            hinge_knots[j] = ks
        else
            hinge_knots[j] = Float64[]
        end
    end
    out_names = Symbol[]
    if :linear in cls
        for j in 1:p
            push!(out_names, cnames[j])
        end
    end
    if :quadratic in cls
        for j in 1:p
            push!(out_names, Symbol(cnames[j], :_sq))
        end
    end
    if :product in cls
        for j in 1:(p - 1), k in (j + 1):p
            push!(out_names, Symbol(cnames[j], :_x_, cnames[k]))
        end
    end
    if :hinge in cls
        for j in 1:p
            for (k, _) in enumerate(hinge_knots[j])
                push!(out_names, Symbol(cnames[j], :_h, k))
            end
        end
    end
    isempty(out_names) &&
        throw(ArgumentError("selected feature classes $(cls) produced zero features for $p covariates"))
    Φ = _raw_feature_matrix(Xf, cls, hinge_knots)
    d = size(Φ, 2)
    means = zeros(d)
    scales = ones(d)
    if standardize
        for j in 1:d
            col = view(Φ, :, j)
            μ = mean(col)
            σ = length(col) > 1 ? std(col; corrected=false) : 1.0
            means[j] = μ
            scales[j] = σ > 1e-12 ? σ : 1.0
        end
    end
    return FeatureSpec(cnames, cls, hinge_knots, standardize, means, scales, out_names)
end

"""
    transform_features(spec::FeatureSpec, X::AbstractMatrix) -> Matrix{Float64}

Transform covariate matrix `X` (`n × p`) into the derived feature matrix using the knots
and standardisation statistics frozen inside `spec`.
"""
function transform_features(spec::FeatureSpec, X::AbstractMatrix)
    Xf = _check_finite_matrix(X, :X)
    p = length(spec.covariate_names)
    size(Xf, 2) == p ||
        throw(ExtrapolationError(:X, size(Xf, 2),
                                 "expected $p covariates matching FeatureSpec, got $(size(Xf, 2))"))
    Φ = _raw_feature_matrix(Xf, spec.classes, spec.hinge_knots)
    if spec.standardize
        @inbounds for j in axes(Φ, 2)
            μ = spec.means[j]
            inv_s = 1.0 / spec.scales[j]
            for i in axes(Φ, 1)
                Φ[i, j] = (Φ[i, j] - μ) * inv_s
            end
        end
    end
    return Φ
end
