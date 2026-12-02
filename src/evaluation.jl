# Model evaluation, spatial/environmental block cross-validation (Roberts et al. 2017),
# MESS & Mahalanobis extrapolation novelty (Elith et al. 2010), niche overlap (Schoener D,
# Warren I), range dynamics (centroid, AOO, convex-hull EOO), permutation importance,
# response curves, and weighted/BMA SDM ensembles.

# ==============================================================================
# 1. Discrimination & Calibration Metrics
# ==============================================================================

"""
    roc_auc(y::AbstractVector, pred::AbstractVector) -> Float64

Compute the exact Receiver Operating Characteristic Area Under the Curve (ROC-AUC) via
midrank Mann–Whitney U statistics (handling tied predictions exactly, matching
`pROC::auc`).
"""
function roc_auc(y::AbstractVector, pred::AbstractVector)
    yf = _check_finite_vector(y, :y)
    pf = _check_finite_vector(pred, :pred)
    n = length(yf)
    length(pf) == n ||
        throw(ArgumentError("y ($n) and pred ($(length(pf))) must have equal length"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only 0 and 1"))
    n_pos = count(==(1.0), yf)
    n_neg = n - n_pos
    (n_pos > 0 && n_neg > 0) ||
        throw(ArgumentError("roc_auc requires at least one presence (1) and one absence (0)"))
    ranks = tiedrank(pf)
    sum_pos_ranks = 0.0
    @inbounds for i in 1:n
        yf[i] == 1.0 && (sum_pos_ranks += ranks[i])
    end
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u / (Float64(n_pos) * Float64(n_neg))
end

"""
    pr_auc(y::AbstractVector, pred::AbstractVector) -> Float64

Compute the Precision–Recall Area Under the Curve (average precision
``\\sum_k (R_k - R_{k-1}) P_k`` evaluated across distinct sorted score thresholds, without
spurious linear interpolation in precision–recall space).
"""
function pr_auc(y::AbstractVector, pred::AbstractVector)
    yf = _check_finite_vector(y, :y)
    pf = _check_finite_vector(pred, :pred)
    n = length(yf)
    length(pf) == n ||
        throw(ArgumentError("y ($n) and pred ($(length(pf))) must have equal length"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only 0 and 1"))
    n_pos = count(==(1.0), yf)
    n_pos > 0 || throw(ArgumentError("pr_auc requires at least one presence (1)"))
    ord = sortperm(pf; rev = true)
    tp = 0.0
    fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    i = 1
    @inbounds while i <= n
        score = pf[ord[i]]
        # Group exact ties at the same threshold
        while i <= n && pf[ord[i]] == score
            if yf[ord[i]] == 1.0
                tp += 1.0
            else
                fp += 1.0
            end
            i += 1
        end
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    end
    return ap
end

"""
    tss(y::AbstractVector, pred::AbstractVector; threshold=nothing)
        -> (; tss, threshold, sensitivity, specificity)

Compute the True Skill Statistic (``\\mathrm{TSS} = \\mathrm{sensitivity} +
\\mathrm{specificity} - 1 \\in [-1, 1]``; Allouche et al. 2006).

When `threshold === nothing` (default), searches all unique prediction thresholds to find
the threshold maximising TSS.
"""
function tss(
        y::AbstractVector, pred::AbstractVector;
        threshold::Union{Nothing, Real} = nothing
    )
    yf = _check_finite_vector(y, :y)
    pf = _check_finite_vector(pred, :pred)
    n = length(yf)
    length(pf) == n ||
        throw(ArgumentError("y ($n) and pred ($(length(pf))) must have equal length"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only 0 and 1"))
    n_pos = count(==(1.0), yf)
    n_neg = n - n_pos
    (n_pos > 0 && n_neg > 0) ||
        throw(ArgumentError("tss requires both presences (1) and absences (0)"))

    if threshold !== nothing
        thr = Float64(threshold)
        tp = count(i -> yf[i] == 1.0 && pf[i] >= thr, 1:n)
        tn = count(i -> yf[i] == 0.0 && pf[i] < thr, 1:n)
        sens = tp / n_pos
        spec = tn / n_neg
        return (; tss = sens + spec - 1.0, threshold = thr, sensitivity = sens, specificity = spec)
    end

    ord = sortperm(pf; rev = true)
    best_tss = -Inf
    best_thr = pf[ord[1]]
    best_sens = 0.0
    best_spec = 1.0
    tp = 0
    fp = 0
    i = 1
    @inbounds while i <= n
        score = pf[ord[i]]
        while i <= n && pf[ord[i]] == score
            if yf[ord[i]] == 1.0
                tp += 1
            else
                fp += 1
            end
            i += 1
        end
        sens = tp / n_pos
        spec = (n_neg - fp) / n_neg
        cur = sens + spec - 1.0
        if cur > best_tss
            best_tss = cur
            best_thr = score
            best_sens = sens
            best_spec = spec
        end
    end
    return (;
        tss = best_tss, threshold = best_thr, sensitivity = best_sens,
        specificity = best_spec,
    )
end

"""
    brier_score(y::AbstractVector, pred::AbstractVector) -> Float64

Compute the Brier proper scoring rule ``\\frac{1}{n} \\sum_{i=1}^n (y_i - \\hat{p}_i)^2``.
"""
function brier_score(y::AbstractVector, pred::AbstractVector)
    yf = _check_finite_vector(y, :y)
    pf = _check_finite_vector(pred, :pred)
    length(yf) == length(pf) ||
        throw(ArgumentError("y and pred must have equal length"))
    isempty(yf) && throw(ArgumentError("y must not be empty"))
    return mean((yf .- pf) .^ 2)
end

"""
    continuous_boyce_index(fit_vals::AbstractVector, obs_vals::AbstractVector;
                           window_width=nothing, n_steps=100, rm_duplicate=true)
        -> (; cbi, hs, pe_ratio, n_windows)

Compute the Continuous Boyce Index (Hirzel et al. 2006), a presence-only calibration and
discrimination metric defined as the Spearman rank correlation between habitat suitability
window midpoints (`hs`) and the predicted-to-expected frequency ratio `P_k / E_k`
(`pe_ratio`) across `n_steps` moving windows of width `window_width` (defaulting to 10% of
the range of `fit_vals`).

Matches the convention of `ecospat::ecospat.boyce`.
"""
function continuous_boyce_index(
        fit_vals::AbstractVector, obs_vals::AbstractVector;
        window_width::Union{Nothing, Real} = nothing,
        n_steps::Integer = 100, rm_duplicate::Bool = true
    )
    ff = _check_finite_vector(fit_vals, :fit_vals)
    of = _check_finite_vector(obs_vals, :obs_vals)
    isempty(ff) && throw(ArgumentError("fit_vals must not be empty"))
    isempty(of) && throw(ArgumentError("obs_vals must not be empty"))
    ns = Int(n_steps)
    ns >= 3 || throw(ArgumentError("n_steps must be >= 3, got $n_steps"))

    lo, hi = extrema(ff)
    span = hi - lo
    span > 0.0 ||
        throw(ArgumentError("fit_vals has zero range ($lo); cannot compute Boyce index"))
    w = window_width === nothing ? 0.1 * span : Float64(window_width)
    (isfinite(w) && 0.0 < w < span) ||
        throw(ArgumentError("window_width ($w) must satisfy 0 < window_width < range(fit_vals) ($span)"))

    starts = collect(range(lo, hi - w; length = ns))
    n_fit = Float64(length(ff))
    n_obs = Float64(length(of))
    hs_raw = Float64[]
    pe_raw = Float64[]
    for k in 1:ns
        a = starts[k]
        b = a + w
        # Include right endpoint on the final window (and standard closed window when a == b)
        e_cnt = 0
        p_cnt = 0
        if k == ns
            @inbounds for x in ff
                (a <= x <= b) && (e_cnt += 1)
            end
            @inbounds for x in of
                (a <= x <= b) && (p_cnt += 1)
            end
        else
            @inbounds for x in ff
                (a <= x < b) && (e_cnt += 1)
            end
            @inbounds for x in of
                (a <= x < b) && (p_cnt += 1)
            end
        end
        if e_cnt > 0
            push!(hs_raw, 0.5 * (a + b))
            push!(pe_raw, (p_cnt / n_obs) / (e_cnt / n_fit))
        end
    end

    hs_use = hs_raw
    pe_use = pe_raw
    if rm_duplicate && length(pe_raw) > 1
        # Match Hirzel et al. (2006) / ecospat: drop consecutive duplicate P/E values
        keep = trues(length(pe_raw))
        for k in 2:length(pe_raw)
            if pe_raw[k] == pe_raw[k - 1]
                keep[k] = false
            end
        end
        # Also drop trailing/leading zero plateaus if duplicated
        hs_use = hs_raw[keep]
        pe_use = pe_raw[keep]
    end
    cbi = (length(hs_use) >= 2 && std(pe_use) > 0.0 && std(hs_use) > 0.0) ?
        Float64(corspearman(hs_use, pe_use)) : NaN
    return (; cbi, hs = hs_raw, pe_ratio = pe_raw, n_windows = length(hs_use))
end

struct _CalibNegLogLik
    y::Vector{Float64}
    lp::Vector{Float64}
end

function (obj::_CalibNegLogLik)(θ::AbstractVector)
    a, b = θ[1], θ[2]
    ll = zero(eltype(θ))
    @inbounds for i in eachindex(obj.y)
        η = a + b * obj.lp[i]
        yi = obj.y[i]
        ll += yi * _log_logistic(η) + (1.0 - yi) * _log1m_logistic(η)
    end
    return -ll
end

"""
    calibration_slope(y::AbstractVector, pred::AbstractVector)
        -> (; intercept, slope, se_intercept, se_slope)

Fit the logistic recalibration model
``\\operatorname{logit} P(Y = 1) = a + b \\operatorname{logit}(\\hat{p})`` to assess
calibration-in-the-large (`intercept`, ideally `0`) and spread (`slope`, ideally `1`).
"""
function calibration_slope(y::AbstractVector, pred::AbstractVector)
    yf = _check_finite_vector(y, :y)
    pf = _check_finite_vector(pred, :pred)
    length(yf) == length(pf) ||
        throw(ArgumentError("y and pred must have equal length"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain only 0 and 1"))
    lp = [logit(clamp(p, 1.0e-12, 1.0 - 1.0e-12)) for p in pf]
    obj = _CalibNegLogLik(yf, lp)
    θ_hat, _, _, H = _optimize_mle(
        obj, [0.0, 1.0]; model_name = :calibration_slope,
        max_iter = 300
    )
    _, se, _ = _hessian_vcov(H)
    return (; intercept = θ_hat[1], slope = θ_hat[2], se_intercept = se[1], se_slope = se[2])
end

# ==============================================================================
# 2. Spatial & Environmental Block Cross-Validation (Roberts et al. 2017)
# ==============================================================================

"""
    spatial_block_folds(coords::AbstractMatrix, nx::Integer, ny::Integer;
                        nfolds=5, rng=Xoshiro(1)) -> Vector{Int}

Assign observations at `coords` (`n × 2`) to `nfolds` spatial-block cross-validation folds
by tiling the spatial bounding box into an `nx × ny` grid of blocks and allocating
non-empty blocks across folds in a size-balanced seeded order (Roberts et al. 2017).
"""
function spatial_block_folds(
        coords::AbstractMatrix, nx::Integer, ny::Integer;
        nfolds::Integer = 5, rng::AbstractRNG = Xoshiro(1)
    )
    C = _check_finite_matrix(coords, :coords)
    size(C, 2) == 2 ||
        throw(SpatialDomainError(:coords, size(C), "coords must have 2 columns [x y]"))
    n = size(C, 1)
    nx_i, ny_i, kf = Int(nx), Int(ny), Int(nfolds)
    (nx_i >= 1 && ny_i >= 1) ||
        throw(ArgumentError("nx and ny must be >= 1, got ($nx, $ny)"))
    kf >= 2 || throw(ArgumentError("nfolds must be >= 2, got $nfolds"))
    xmin, xmax = extrema(view(C, :, 1))
    ymin, ymax = extrema(view(C, :, 2))
    dx = xmax > xmin ? (xmax - xmin) / nx_i : 1.0
    dy = ymax > ymin ? (ymax - ymin) / ny_i : 1.0

    # Group observation indices by spatial block
    blocks = Dict{Tuple{Int, Int}, Vector{Int}}()
    for i in 1:n
        bx = clamp(floor(Int, (C[i, 1] - xmin) / dx) + 1, 1, nx_i)
        by = clamp(floor(Int, (C[i, 2] - ymin) / dy) + 1, 1, ny_i)
        key = (bx, by)
        if !haskey(blocks, key)
            blocks[key] = Int[]
        end
        push!(blocks[key], i)
    end
    keys_sorted = sort!(collect(keys(blocks)))
    length(keys_sorted) >= kf ||
        throw(ArgumentError("only $(length(keys_sorted)) non-empty spatial blocks for $kf folds; increase (nx, ny) or reduce nfolds"))

    # Seeded shuffle among equal-sized blocks, then greedy longest-processing-time balancing
    perm = randperm(rng, length(keys_sorted))
    shuf_keys = keys_sorted[perm]
    sort!(shuf_keys; by = k -> length(blocks[k]), rev = true)
    fold_counts = zeros(Int, kf)
    folds = Vector{Int}(undef, n)
    for key in shuf_keys
        f = argmin(fold_counts)
        idxs = blocks[key]
        for idx in idxs
            folds[idx] = f
        end
        fold_counts[f] += length(idxs)
    end
    return folds
end

"""
    environmental_block_folds(X::AbstractMatrix, nfolds::Integer;
                              rng=Xoshiro(1), max_iter=100) -> Vector{Int}

Assign observations to `nfolds` environmental-block cross-validation folds via seeded
k-means++ clustering in standardised environmental covariate space (Roberts et al. 2017).
"""
function environmental_block_folds(
        X::AbstractMatrix, nfolds::Integer;
        rng::AbstractRNG = Xoshiro(1), max_iter::Integer = 100
    )
    Xf = _check_finite_matrix(X, :X)
    n, p = size(Xf)
    k = Int(nfolds)
    (2 <= k <= n) ||
        throw(ArgumentError("nfolds must satisfy 2 <= nfolds <= n ($n), got $nfolds"))
    # Standardise columns
    Z = copy(Xf)
    for j in 1:p
        col = view(Z, :, j)
        μ = mean(col)
        σ = std(col; corrected = false)
        s = σ > 1.0e-12 ? σ : 1.0
        for i in 1:n
            Z[i, j] = (Z[i, j] - μ) / s
        end
    end

    # Seeded k-means++ initialisation
    centres = Matrix{Float64}(undef, k, p)
    first_idx = rand(rng, 1:n)
    centres[1, :] .= view(Z, first_idx, :)
    min_d2 = fill(Inf, n)
    for c in 2:k
        for i in 1:n
            d2 = 0.0
            for j in 1:p
                diff_ij = Z[i, j] - centres[c - 1, j]
                d2 += diff_ij * diff_ij
            end
            d2 < min_d2[i] && (min_d2[i] = d2)
        end
        tot = sum(min_d2)
        if tot <= 0.0
            pick = rand(rng, 1:n)
        else
            u = rand(rng) * tot
            acc = 0.0
            pick = n
            for i in 1:n
                acc += min_d2[i]
                if acc >= u
                    pick = i
                    break
                end
            end
        end
        centres[c, :] .= view(Z, pick, :)
    end

    # Lloyd iterations
    assign = ones(Int, n)
    for _ in 1:Int(max_iter)
        changed = false
        for i in 1:n
            best_c = 1
            best_d2 = Inf
            for c in 1:k
                d2 = 0.0
                for j in 1:p
                    diff_ij = Z[i, j] - centres[c, j]
                    d2 += diff_ij * diff_ij
                end
                if d2 < best_d2
                    best_d2 = d2
                    best_c = c
                end
            end
            if assign[i] != best_c
                assign[i] = best_c
                changed = true
            end
        end
        changed || break
        counts = zeros(Int, k)
        fill!(centres, 0.0)
        for i in 1:n
            c = assign[i]
            counts[c] += 1
            for j in 1:p
                centres[c, j] += Z[i, j]
            end
        end
        for c in 1:k
            if counts[c] > 0
                centres[c, :] ./= counts[c]
            else
                pick = rand(rng, 1:n)
                centres[c, :] .= view(Z, pick, :)
            end
        end
    end
    return assign
end

"""
    buffered_loo_folds(coords::AbstractMatrix, radius::Real)
        -> Vector{NamedTuple{(:train, :test), Tuple{Vector{Int}, Vector{Int}}}}

Construct spatially buffered leave-one-out cross-validation splits (Roberts et al. 2017):
for each observation `i`, `test = [i]` and `train` contains all observations at Euclidean
distance strictly greater than `radius` from `coords[i, :]`.
"""
function buffered_loo_folds(coords::AbstractMatrix, radius::Real)
    C = _check_finite_matrix(coords, :coords)
    size(C, 2) == 2 ||
        throw(SpatialDomainError(:coords, size(C), "coords must have 2 columns [x y]"))
    r = Float64(radius)
    (isfinite(r) && r >= 0.0) ||
        throw(SpatialDomainError(:radius, radius, "radius must be finite and >= 0"))
    r2 = r * r
    n = size(C, 1)
    splits = Vector{NamedTuple{(:train, :test), Tuple{Vector{Int}, Vector{Int}}}}(undef, n)
    @inbounds for i in 1:n
        xi, yi = C[i, 1], C[i, 2]
        tr = Int[]
        for j in 1:n
            j == i && continue
            dx = xi - C[j, 1]
            dy = yi - C[j, 2]
            if dx * dx + dy * dy > r2
                push!(tr, j)
            end
        end
        splits[i] = (; train = tr, test = Int[i])
    end
    return splits
end

"""
    CVResult

Immutable cross-validation summary returned by [`cross_validate_sdm`](@ref).

Fields:
- `oof_predictions::Vector{Float64}`: pooled out-of-fold predictions.
- `fold_metrics::Vector{NamedTuple}`: per-fold `(; fold, n_train, n_test, auc, pr_auc, tss, brier)`.
- `auc::Float64`, `pr_auc::Float64`, `tss::Float64`, `tss_threshold::Float64`, `brier::Float64`:
  metrics on pooled out-of-fold predictions.
- `calibration::NamedTuple`: logistic recalibration `(; intercept, slope, se_intercept, se_slope)`.
- `mean_fold_auc::Float64`, `sd_fold_auc::Float64`: summary across valid multi-class folds.
"""
struct CVResult
    oof_predictions::Vector{Float64}
    fold_metrics::Vector{
        NamedTuple{
            (:fold, :n_train, :n_test, :auc, :pr_auc, :tss, :brier),
            Tuple{Int, Int, Int, Float64, Float64, Float64, Float64},
        },
    }
    auc::Float64
    pr_auc::Float64
    tss::Float64
    tss_threshold::Float64
    brier::Float64
    calibration::NamedTuple{
        (:intercept, :slope, :se_intercept, :se_slope),
        Tuple{Float64, Float64, Float64, Float64},
    }
    mean_fold_auc::Float64
    sd_fold_auc::Float64
end

function _normalize_cv_splits(folds, n::Int)
    if folds isa AbstractVector{<:Integer}
        length(folds) == n ||
            throw(ArgumentError("folds length ($(length(folds))) must match n ($n)"))
        uniq = sort!(unique(Int.(folds)))
        length(uniq) >= 2 ||
            throw(ArgumentError("folds must contain at least 2 distinct fold labels"))
        return [(; train = findall(!=(f), folds), test = findall(==(f), folds)) for f in uniq]
    elseif folds isa AbstractVector{<:NamedTuple}
        return [(; train = collect(Int, s.train), test = collect(Int, s.test)) for s in folds]
    else
        throw(ArgumentError("folds must be a Vector{Int} of fold labels or a vector of (; train, test) splits"))
    end
end

"""
    cross_validate_sdm(fit_fn, coords, X, y, folds;
                       predict_fn=predict_suitability, pass_coords=false) -> CVResult

Evaluate a presence–absence SDM workflow under K-fold, spatial-block
([`spatial_block_folds`](@ref)), environmental-block ([`environmental_block_folds`](@ref)),
or buffered leave-one-out ([`buffered_loo_folds`](@ref)) cross-validation.

- `fit_fn`: callable `fit_fn(X_train, y_train)` (or `fit_fn(coords_train, X_train, y_train)`
  when `pass_coords = true`) returning a fitted model.
- `predict_fn`: callable `predict_fn(model, X_test)` returning predicted probabilities
  (default: [`predict_suitability`](@ref)).
"""
function cross_validate_sdm(
        fit_fn, coords::AbstractMatrix, X::AbstractMatrix,
        y::AbstractVector, folds;
        predict_fn = predict_suitability, pass_coords::Bool = false
    )
    C = _check_finite_matrix(coords, :coords)
    Xf = _check_finite_matrix(X, :X)
    yf = _check_finite_vector(y, :y)
    n = length(yf)
    (size(C, 1) == n && size(Xf, 1) == n) ||
        throw(ArgumentError("coords, X, and y must have matching row counts"))
    all(v -> v == 0.0 || v == 1.0, yf) ||
        throw(ArgumentError("y must contain binary 0/1 observations"))
    splits = _normalize_cv_splits(folds, n)

    oof = fill(NaN, n)
    fmetrics = NamedTuple{
        (:fold, :n_train, :n_test, :auc, :pr_auc, :tss, :brier),
        Tuple{Int, Int, Int, Float64, Float64, Float64, Float64},
    }[]
    for (k, sp) in enumerate(splits)
        tr = sp.train
        te = sp.test
        (isempty(tr) || isempty(te)) && continue
        y_tr = yf[tr]
        # Skip degenerate single-class training split gracefully
        if all(==(y_tr[1]), y_tr)
            preds = fill(y_tr[1], length(te))
        else
            m = pass_coords ? fit_fn(C[tr, :], Xf[tr, :], y_tr) : fit_fn(Xf[tr, :], y_tr)
            preds = Float64.(predict_fn(m, Xf[te, :]))
        end
        oof[te] .= preds
        y_te = yf[te]
        both = any(==(1.0), y_te) && any(==(0.0), y_te)
        f_auc = both ? roc_auc(y_te, preds) : NaN
        f_pr = any(==(1.0), y_te) ? pr_auc(y_te, preds) : NaN
        f_tss = both ? tss(y_te, preds).tss : NaN
        f_br = brier_score(y_te, preds)
        push!(
            fmetrics,
            (;
                fold = k, n_train = length(tr), n_test = length(te), auc = f_auc,
                pr_auc = f_pr, tss = f_tss, brier = f_br,
            )
        )
    end
    valid = findall(isfinite, oof)
    isempty(valid) &&
        throw(
        FittingError(
            :cross_validate_sdm,
            "no valid out-of-fold predictions were produced"
        )
    )
    y_v = yf[valid]
    p_v = oof[valid]
    all_auc = roc_auc(y_v, p_v)
    all_pr = pr_auc(y_v, p_v)
    t_res = tss(y_v, p_v)
    all_br = brier_score(y_v, p_v)
    cal = calibration_slope(y_v, p_v)
    valid_aucs = Float64[fm.auc for fm in fmetrics if isfinite(fm.auc)]
    m_auc = isempty(valid_aucs) ? NaN : mean(valid_aucs)
    s_auc = length(valid_aucs) > 1 ? std(valid_aucs) : NaN
    return CVResult(
        oof, fmetrics, all_auc, all_pr, t_res.tss, t_res.threshold, all_br,
        cal, m_auc, s_auc
    )
end

# ==============================================================================
# 3. Extrapolation & Novelty Surfaces (MESS, Mahalanobis)
# ==============================================================================

"""
    MESSResult

Multivariate Environmental Similarity Surface (Elith et al. 2010) returned by
[`mess_surface`](@ref).

Fields:
- `mess`: vector (matrix input) or `ny × nx` matrix (grid input) of minimum per-variable
  similarities; negative values indicate novel climate/extrapolation outside the training
  range.
- `most_dissimilar`: variable name (`Symbol`, or `:none` outside mask) achieving the
  minimum similarity at each point.
- `similarities`: `n × p` matrix (matrix input) or `Dict{Symbol,Matrix{Float64}}` (grid
  input) of per-variable similarities.
- `var_names::Vector{Symbol}`: environmental variable names.
- `fraction_novel::Float64`: fraction of valid points with `mess < 0`.
"""
struct MESSResult{M, D, S}
    mess::M
    most_dissimilar::D
    similarities::S
    var_names::Vector{Symbol}
    fraction_novel::Float64
end

function _mess_matrix(
        ref::Matrix{Float64}, proj::Matrix{Float64},
        vnames::Vector{Symbol}
    )
    n_ref, p = size(ref)
    n_proj = size(proj, 1)
    size(proj, 2) == p ||
        throw(
        ExtrapolationError(
            :proj, size(proj, 2),
            "projection matrix has $(size(proj, 2)) columns, expected $p"
        )
    )
    n_ref >= 2 || throw(ArgumentError("reference matrix must have at least 2 rows"))
    sims = Matrix{Float64}(undef, n_proj, p)
    for j in 1:p
        rcol = sort(view(ref, :, j))
        vmin = rcol[1]
        vmax = rcol[end]
        span = vmax - vmin
        span > 0.0 ||
            throw(
            ExtrapolationError(
                vnames[j], vmin,
                "reference variable :$(vnames[j]) has zero range"
            )
        )
        inv_span = 100.0 / span
        inv_n = 100.0 / n_ref
        @inbounds for i in 1:n_proj
            val = proj[i, j]
            if val < vmin
                sims[i, j] = (val - vmin) * inv_span
            elseif val > vmax
                sims[i, j] = (vmax - val) * inv_span
            else
                # Empirical CDF percentage f = 100 * #{r <= val} / n_ref (Elith et al. 2010 / dismo::mess)
                cnt = searchsortedlast(rcol, val)
                f = cnt * inv_n
                sims[i, j] = f <= 50.0 ? (2.0 * f) : (2.0 * (100.0 - f))
            end
        end
    end
    mess_vec = Vector{Float64}(undef, n_proj)
    mod_vec = Vector{Symbol}(undef, n_proj)
    novel_cnt = 0
    @inbounds for i in 1:n_proj
        best_v = sims[i, 1]
        best_j = 1
        for j in 2:p
            if sims[i, j] < best_v
                best_v = sims[i, j]
                best_j = j
            end
        end
        mess_vec[i] = best_v
        mod_vec[i] = vnames[best_j]
        best_v < 0.0 && (novel_cnt += 1)
    end
    return mess_vec, mod_vec, sims, novel_cnt / n_proj
end

"""
    mess_surface(ref::AbstractMatrix, proj::AbstractMatrix; var_names=nothing) -> MESSResult
    mess_surface(ref_grid::EnvironmentalGrid, proj_grid::EnvironmentalGrid;
                 layers=ref_grid.layer_names) -> MESSResult

Compute the exact Elith et al. (2010) Multivariate Environmental Similarity Surface
(MESS), matching `dismo::mess`. Negative MESS values mark regions requiring environmental
extrapolation beyond the training envelope, and `most_dissimilar` identifies the driving
covariate at each location.
"""
function mess_surface(ref::AbstractMatrix, proj::AbstractMatrix; var_names = nothing)
    Rf = _check_finite_matrix(ref, :ref)
    Pf = _check_finite_matrix(proj, :proj)
    vnames = _clean_names(var_names, size(Rf, 2), "x")
    mess_v, mod_v, sims, frac = _mess_matrix(Rf, Pf, vnames)
    return MESSResult(mess_v, mod_v, sims, vnames, frac)
end

function mess_surface(
        ref_grid::EnvironmentalGrid, proj_grid::EnvironmentalGrid;
        layers::AbstractVector{Symbol} = ref_grid.layer_names
    )
    q_ref = background_quadrature(ref_grid; layers)
    q_proj = background_quadrature(proj_grid; layers)
    vnames = collect(Symbol, layers)
    mess_v, mod_v, sims, frac = _mess_matrix(q_ref.covariates, q_proj.covariates, vnames)
    ny, nx = length(proj_grid.ys), length(proj_grid.xs)
    mess_mat = fill(NaN, ny, nx)
    mod_mat = fill(:none, ny, nx)
    sim_dict = Dict{Symbol, Matrix{Float64}}(s => fill(NaN, ny, nx) for s in vnames)
    @inbounds for q in eachindex(q_proj.indices)
        ci = q_proj.indices[q]
        mess_mat[ci] = mess_v[q]
        mod_mat[ci] = mod_v[q]
        for (j, s) in enumerate(vnames)
            sim_dict[s][ci] = sims[q, j]
        end
    end
    return MESSResult(mess_mat, mod_mat, sim_dict, vnames, frac)
end

"""
    mahalanobis_novelty(ref::AbstractMatrix, proj::AbstractMatrix; ridge=1e-10)
    mahalanobis_novelty(ref_grid::EnvironmentalGrid, proj_grid::EnvironmentalGrid;
                        layers=ref_grid.layer_names, ridge=1e-10)

Compute multivariate Mahalanobis distance ``d_M(x) = \\sqrt{(x - \\mu)^\\top \\Sigma^{-1}
(x - \\mu)}`` and corresponding ``\\chi^2_p`` upper-tail novelty p-value for each projected
point or grid cell relative to the reference distribution.
"""
function mahalanobis_novelty(ref::AbstractMatrix, proj::AbstractMatrix; ridge::Real = 1.0e-10)
    Rf = _check_finite_matrix(ref, :ref)
    Pf = _check_finite_matrix(proj, :proj)
    n_ref, p = size(Rf)
    size(Pf, 2) == p ||
        throw(
        ExtrapolationError(
            :proj, size(Pf, 2),
            "projection matrix has $(size(Pf, 2)) columns, expected $p"
        )
    )
    n_ref > p ||
        throw(ArgumentError("mahalanobis_novelty requires more reference rows ($n_ref) than variables ($p)"))
    μ = vec(mean(Rf; dims = 1))
    Σ = Matrix{Float64}(cov(Rf; dims = 1))
    Σ_reg = Matrix{Float64}(0.5 .* (Σ .+ Σ')) + Float64(ridge) * I
    Σ_inv = inv(Symmetric(Σ_reg))
    n_proj = size(Pf, 1)
    dist = Vector{Float64}(undef, n_proj)
    pval = Vector{Float64}(undef, n_proj)
    chi = Chisq(p)
    diff_v = Vector{Float64}(undef, p)
    @inbounds for i in 1:n_proj
        for j in 1:p
            diff_v[j] = Pf[i, j] - μ[j]
        end
        d2 = max(dot(diff_v, Σ_inv * diff_v), 0.0)
        dist[i] = sqrt(d2)
        pval[i] = ccdf(chi, d2)
    end
    return (; distance = dist, p_value = pval, mean_ref = μ, cov_ref = Σ)
end

function mahalanobis_novelty(
        ref_grid::EnvironmentalGrid, proj_grid::EnvironmentalGrid;
        layers::AbstractVector{Symbol} = ref_grid.layer_names,
        ridge::Real = 1.0e-10
    )
    q_ref = background_quadrature(ref_grid; layers)
    q_proj = background_quadrature(proj_grid; layers)
    res = mahalanobis_novelty(q_ref.covariates, q_proj.covariates; ridge)
    ny, nx = length(proj_grid.ys), length(proj_grid.xs)
    d_mat = fill(NaN, ny, nx)
    p_mat = fill(NaN, ny, nx)
    @inbounds for q in eachindex(q_proj.indices)
        ci = q_proj.indices[q]
        d_mat[ci] = res.distance[q]
        p_mat[ci] = res.p_value[q]
    end
    return (; distance = d_mat, p_value = p_mat, mean_ref = res.mean_ref, cov_ref = res.cov_ref)
end

# ==============================================================================
# 4. Niche Overlap & Range Dynamics
# ==============================================================================

"""
    niche_overlap(p::AbstractArray, q::AbstractArray; mask=nothing)
        -> (; D, I, hellinger)
    niche_overlap(p::SpatialPrediction, q::SpatialPrediction)
        -> (; D, I, hellinger)

Compute geographic niche overlap metrics between two nonnegative suitability distributions
(normalised internally to sum to 1 over valid cells):

- **Schoener's `D`**: ``1 - \\frac{1}{2} \\sum_i |p_i - q_i| \\in [0, 1]``.
- **Warren's `I`** (Warren et al. 2008; 2010 erratum):
  ``1 - \\frac{1}{2} \\sum_i (\\sqrt{p_i} - \\sqrt{q_i})^2 = \\sum_i \\sqrt{p_i q_i} \\in [0, 1]``.
- **`hellinger`**: Hellinger distance ``\\sqrt{\\sum_i (\\sqrt{p_i} - \\sqrt{q_i})^2}``.
"""
function niche_overlap(
        p::AbstractArray{<:Real}, q::AbstractArray{<:Real};
        mask::Union{Nothing, AbstractArray{Bool}} = nothing
    )
    size(p) == size(q) ||
        throw(ArgumentError("p ($(size(p))) and q ($(size(q))) must have equal size"))
    pv = Float64[]
    qv = Float64[]
    for idx in eachindex(p, q)
        if mask !== nothing && !mask[idx]
            continue
        end
        pi = Float64(p[idx])
        qi = Float64(q[idx])
        if isfinite(pi) && isfinite(qi)
            (pi >= 0.0 && qi >= 0.0) ||
                throw(ArgumentError("suitability values for niche_overlap must be nonnegative"))
            push!(pv, pi)
            push!(qv, qi)
        end
    end
    isempty(pv) && throw(ArgumentError("no valid overlapping cells found"))
    sp = sum(pv)
    sq = sum(qv)
    (sp > 0.0 && sq > 0.0) ||
        throw(ArgumentError("both suitability distributions must have positive total mass"))
    pv ./= sp
    qv ./= sq
    l1 = 0.0
    h2 = 0.0
    @inbounds for i in eachindex(pv)
        l1 += abs(pv[i] - qv[i])
        d = sqrt(pv[i]) - sqrt(qv[i])
        h2 += d * d
    end
    D = clamp(1.0 - 0.5 * l1, 0.0, 1.0)
    I_val = clamp(1.0 - 0.5 * h2, 0.0, 1.0)
    return (; D, I = I_val, hellinger = sqrt(max(h2, 0.0)))
end

function niche_overlap(p::SpatialPrediction, q::SpatialPrediction)
    size(p.values) == size(q.values) ||
        throw(
        SpatialDomainError(
            :grid, (size(p.values), size(q.values)),
            "predictions must have matching grid dimensions"
        )
    )
    m = p.grid.mask .& q.grid.mask
    return niche_overlap(p.values, q.values; mask = m)
end

# Exact 2D convex hull area (Extent of Occurrence, EOO) via Andrew's monotone chain + shoelace
function _cross2d(
        o::Tuple{Float64, Float64}, a::Tuple{Float64, Float64},
        b::Tuple{Float64, Float64}
    )
    return (a[1] - o[1]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[1] - o[1])
end

function _convex_hull_area(pts::Vector{Tuple{Float64, Float64}})
    n = length(pts)
    n < 3 && return 0.0
    sorted = sort(unique(pts))
    length(sorted) < 3 && return 0.0
    lower = Tuple{Float64, Float64}[]
    for p in sorted
        while length(lower) >= 2 && _cross2d(lower[end - 1], lower[end], p) <= 0.0
            pop!(lower)
        end
        push!(lower, p)
    end
    upper = Tuple{Float64, Float64}[]
    for p in Iterators.reverse(sorted)
        while length(upper) >= 2 && _cross2d(upper[end - 1], upper[end], p) <= 0.0
            pop!(upper)
        end
        push!(upper, p)
    end
    pop!(lower)
    pop!(upper)
    hull = vcat(lower, upper)
    m = length(hull)
    m < 3 && return 0.0
    area2 = 0.0
    @inbounds for i in 1:m
        j = i == m ? 1 : (i + 1)
        area2 += hull[i][1] * hull[j][2] - hull[j][1] * hull[i][2]
    end
    return 0.5 * abs(area2)
end

"""
    range_metrics(pred::SpatialPrediction; threshold=0.5)
    range_metrics(grid::EnvironmentalGrid, suitability::AbstractMatrix; threshold=0.5)
    range_metrics(pred_current::SpatialPrediction, pred_future::SpatialPrediction;
                  threshold=0.5)

Compute geographic range metrics for a predicted suitability surface:

- `centroid`: suitability-weighted spatial centroid `(x, y)` over unmasked habitat cells.
- `binary_centroid`: centroid of cells with suitability `>= threshold`.
- `aoo`: Area of Occupancy (total cell area with suitability `>= threshold`).
- `expected_area`: probability-weighted expected occupied area ``\\sum_q w_q p_q``.
- `eoo`: Extent of Occurrence (exact area of the 2D convex hull of occupied cell centres).
- `occupied_cells`, `total_cells`, `prevalence`.

When called with two [`SpatialPrediction`](@ref)s `(pred_current, pred_future)`, also
computes `centroid_shift_distance`, `centroid_shift_bearing` (degrees clockwise from
North), `aoo_change`, `aoo_ratio`, `eoo_change`, `gained_area`, `lost_area`, `stable_area`,
and `overlap` ([`niche_overlap`](@ref)).
"""
function range_metrics(
        grid::EnvironmentalGrid, suitability::AbstractMatrix{<:Real};
        threshold::Real = 0.5
    )
    ny, nx = length(grid.ys), length(grid.xs)
    size(suitability) == (ny, nx) ||
        throw(
        SpatialDomainError(
            :suitability, size(suitability),
            "suitability matrix size $(size(suitability)) != ($ny, $nx)"
        )
    )
    thr = Float64(threshold)
    xe = _cell_edges(grid.xs)
    ye = _cell_edges(grid.ys)
    dx = diff(xe)
    dy = diff(ye)

    w_sum = 0.0
    wx = 0.0
    wy = 0.0
    b_sum = 0.0
    bx = 0.0
    by = 0.0
    aoo = 0.0
    exp_area = 0.0
    occ_pts = Tuple{Float64, Float64}[]
    tot_cells = 0
    for j in 1:nx, i in 1:ny
        grid.mask[i, j] || continue
        v = Float64(suitability[i, j])
        isfinite(v) || continue
        tot_cells += 1
        a = dx[j] * dy[i]
        wt = max(v, 0.0) * a
        w_sum += wt
        wx += wt * grid.xs[j]
        wy += wt * grid.ys[i]
        exp_area += wt
        if v >= thr
            aoo += a
            b_sum += a
            bx += a * grid.xs[j]
            by += a * grid.ys[i]
            push!(occ_pts, (grid.xs[j], grid.ys[i]))
        end
    end
    centroid = w_sum > 0.0 ? (wx / w_sum, wy / w_sum) : (NaN, NaN)
    bin_centroid = b_sum > 0.0 ? (bx / b_sum, by / b_sum) : (NaN, NaN)
    eoo = _convex_hull_area(occ_pts)
    n_occ = length(occ_pts)
    prev = tot_cells > 0 ? n_occ / tot_cells : NaN
    return (;
        centroid, binary_centroid = bin_centroid, aoo, expected_area = exp_area, eoo,
        occupied_cells = n_occ, total_cells = tot_cells, prevalence = prev,
    )
end

function range_metrics(pred::SpatialPrediction; threshold::Real = 0.5)
    return range_metrics(pred.grid, pred.values; threshold)
end

function range_metrics(
        pred_current::SpatialPrediction, pred_future::SpatialPrediction;
        threshold::Real = 0.5
    )
    size(pred_current.values) == size(pred_future.values) ||
        throw(
        SpatialDomainError(
            :grid,
            (size(pred_current.values), size(pred_future.values)),
            "current and future predictions must share grid dimensions"
        )
    )
    r1 = range_metrics(pred_current; threshold)
    r2 = range_metrics(pred_future; threshold)
    dx_c = r2.centroid[1] - r1.centroid[1]
    dy_c = r2.centroid[2] - r1.centroid[2]
    dist = hypot(dx_c, dy_c)
    # Bearing in degrees clockwise from North (+y)
    bearing = dist > 0.0 ? mod(rad2deg(atan(dx_c, dy_c)), 360.0) : NaN
    thr = Float64(threshold)
    grid = pred_current.grid
    xe = _cell_edges(grid.xs)
    ye = _cell_edges(grid.ys)
    dx = diff(xe)
    dy = diff(ye)
    gained = 0.0
    lost = 0.0
    stable = 0.0
    ny, nx = length(grid.ys), length(grid.xs)
    for j in 1:nx, i in 1:ny
        (grid.mask[i, j] && pred_future.grid.mask[i, j]) || continue
        v1 = pred_current.values[i, j]
        v2 = pred_future.values[i, j]
        (isfinite(v1) && isfinite(v2)) || continue
        a = dx[j] * dy[i]
        o1 = v1 >= thr
        o2 = v2 >= thr
        if o1 && o2
            stable += a
        elseif !o1 && o2
            gained += a
        elseif o1 && !o2
            lost += a
        end
    end
    ov = niche_overlap(pred_current, pred_future)
    aoo_ratio = r1.aoo > 0.0 ? r2.aoo / r1.aoo : NaN
    return (;
        current = r1, future = r2, centroid_shift_distance = dist,
        centroid_shift_bearing = bearing, aoo_change = r2.aoo - r1.aoo, aoo_ratio,
        eoo_change = r2.eoo - r1.eoo, gained_area = gained, lost_area = lost,
        stable_area = stable, overlap = ov,
    )
end

# ==============================================================================
# 5. Permutation Importance, Response Curves & SDM Ensembles
# ==============================================================================

"""
    permutation_importance(model, X::AbstractMatrix, y::AbstractVector;
                           metric=roc_auc, n_perm=20, rng=Xoshiro(1),
                           predict_fn=predict_suitability, covariate_names=nothing)
        -> (; names, baseline, raw_drop, normalized, se)

Estimate permutation variable importance for `model` by randomly shuffling each covariate
column `n_perm` times (with seeded `rng`) and measuring the drop in `metric(y, pred)`.
"""
function permutation_importance(
        model, X::AbstractMatrix, y::AbstractVector;
        metric = roc_auc, n_perm::Integer = 20,
        rng::AbstractRNG = Xoshiro(1),
        predict_fn = predict_suitability,
        covariate_names = nothing
    )
    Xf = _check_finite_matrix(X, :X)
    yf = _check_finite_vector(y, :y)
    n, p = size(Xf)
    np = Int(n_perm)
    np >= 1 || throw(ArgumentError("n_perm must be >= 1, got $n_perm"))
    names = if covariate_names !== nothing
        _clean_names(covariate_names, p, "x")
    elseif model isa AbstractSDM && hasmethod(_model_covariate_names, Tuple{typeof(model)})
        _model_covariate_names(model)
    else
        _clean_names(nothing, p, "x")
    end
    base_pred = Float64.(predict_fn(model, Xf))
    base_score = Float64(metric(yf, base_pred))
    drops = Vector{Float64}(undef, p)
    ses = Vector{Float64}(undef, p)
    X_work = copy(Xf)
    vals = Vector{Float64}(undef, np)
    for j in 1:p
        orig = copy(view(Xf, :, j))
        for r in 1:np
            perm = randperm(rng, n)
            @inbounds for i in 1:n
                X_work[i, j] = orig[perm[i]]
            end
            sc = Float64(metric(yf, Float64.(predict_fn(model, X_work))))
            vals[r] = base_score - sc
        end
        X_work[:, j] .= orig
        drops[j] = mean(vals)
        ses[j] = np > 1 ? std(vals) / sqrt(np) : 0.0
    end
    pos_drops = max.(drops, 0.0)
    tot = sum(pos_drops)
    normed = tot > 0.0 ? pos_drops ./ tot : zeros(p)
    return (; names, baseline = base_score, raw_drop = drops, normalized = normed, se = ses)
end

"""
    response_curve(model, X::AbstractMatrix, var;
                   n_grid=50, fixed=:mean, predict_fn=predict_suitability,
                   covariate_names=nothing) -> (; variable, grid, response)

Evaluate the marginal response curve of `model` across `n_grid` evenly spaced values of
covariate `var` (column index `Int` or `Symbol`) while holding all other covariates fixed
at their training `:mean` or `:median`.
"""
function response_curve(
        model, X::AbstractMatrix, var::Union{Integer, Symbol};
        n_grid::Integer = 50, fixed::Symbol = :mean,
        predict_fn = predict_suitability, covariate_names = nothing
    )
    fixed in (:mean, :median) ||
        throw(ArgumentError("fixed must be :mean or :median, got :$fixed"))
    Xf = _check_finite_matrix(X, :X)
    ng = Int(n_grid)
    ng >= 2 || throw(ArgumentError("n_grid must be >= 2, got $n_grid"))
    p = size(Xf, 2)
    names = if covariate_names !== nothing
        _clean_names(covariate_names, p, "x")
    elseif model isa AbstractSDM && hasmethod(_model_covariate_names, Tuple{typeof(model)})
        _model_covariate_names(model)
    else
        _clean_names(nothing, p, "x")
    end
    j = if var isa Integer
        idx = Int(var)
        (1 <= idx <= p) || throw(ArgumentError("var index $idx out of bounds 1:$p"))
        idx
    else
        idx = findfirst(==(var), names)
        idx === nothing &&
            throw(ArgumentError("variable :$var not found among $(names)"))
        idx
    end
    base_row = [
        fixed === :mean ? mean(view(Xf, :, k)) : median(view(Xf, :, k))
            for k in 1:p
    ]
    lo, hi = extrema(view(Xf, :, j))
    grid_vals = collect(range(lo, hi; length = ng))
    X_new = repeat(base_row', ng, 1)
    X_new[:, j] .= grid_vals
    resp = Float64.(predict_fn(model, X_new))
    return (; variable = names[j], grid = grid_vals, response = resp)
end

"""
    SDMEnsemble(models; weights=nothing, method=:uniform, names=nothing)

Weighted or Akaike/Bayesian model-averaged (BMA) ensemble of fitted species distribution
models.

- `method = :uniform` (default when `weights === nothing`): equal weights `1 / M`.
- `method = :aic` or `:aicc`: Akaike weights
  ``w_m \\propto \\exp(-\\frac{1}{2} \\Delta \\mathrm{AIC}_m)`` computed from `StatsAPI.aic`
  or `StatsAPI.aicc` of each member.
- Explicit nonnegative `weights` are normalised to sum to 1.

Supports [`predict_suitability`](@ref)`(ens, X; return_sd=false)` and
[`spatial_predict`](@ref)`(ens, grid)` returning both ensemble mean and weighted
across-model standard deviation (stored in `SpatialPrediction.se`).
"""
struct SDMEnsemble <: AbstractSDM
    models::Vector{AbstractSDM}
    weights::Vector{Float64}
    model_names::Vector{Symbol}
    method::Symbol
    function SDMEnsemble(
            models::AbstractVector{<:AbstractSDM};
            weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
            method::Symbol = (weights === nothing ? :uniform : :custom),
            names = nothing
        )
        M = length(models)
        M >= 1 || throw(ArgumentError("SDMEnsemble requires at least one model"))
        mvec = AbstractSDM[m for m in models]
        mnames = if names === nothing
            Symbol[Symbol(nameof(typeof(mvec[i])), :_, i) for i in 1:M]
        else
            _clean_names(names, M, "model")
        end
        w = if weights !== nothing
            wf = _check_finite_vector(weights, :weights)
            length(wf) == M ||
                throw(ArgumentError("weights length ($(length(wf))) must match $M models"))
            all(>=(0.0), wf) && sum(wf) > 0.0 ||
                throw(ArgumentError("weights must be nonnegative with positive sum"))
            wf ./ sum(wf)
        elseif method === :uniform
            fill(1.0 / M, M)
        elseif method === :aic || method === :aicc
            scores = Float64[
                method === :aic ? Float64(StatsAPI.aic(m)) :
                    Float64(StatsAPI.aicc(m)) for m in mvec
            ]
            all(isfinite, scores) ||
                throw(ArgumentError("all models must have finite :$method values for BMA weighting"))
            d = scores .- minimum(scores)
            raw = exp.(-0.5 .* d)
            raw ./ sum(raw)
        else
            throw(ArgumentError("method must be :uniform, :aic, :aicc, or :custom; got :$method"))
        end
        return new(mvec, w, mnames, weights === nothing ? method : :custom)
    end
end

_model_covariate_names(ens::SDMEnsemble) = _model_covariate_names(ens.models[1])

function predict_suitability(
        ens::SDMEnsemble, X::AbstractMatrix;
        return_sd::Bool = false, se::Bool = false, kwargs...
    )
    want_sd = return_sd || se
    M = length(ens.models)
    preds = [Float64.(predict_suitability(m, X; kwargs...)) for m in ens.models]
    n = length(preds[1])
    μ = zeros(Float64, n)
    for k in 1:M
        w = ens.weights[k]
        pk = preds[k]
        @inbounds for i in 1:n
            μ[i] += w * pk[i]
        end
    end
    want_sd || return μ
    v = zeros(Float64, n)
    for k in 1:M
        w = ens.weights[k]
        pk = preds[k]
        @inbounds for i in 1:n
            d = pk[i] - μ[i]
            v[i] += w * d * d
        end
    end
    return μ, sqrt.(max.(v, 0.0))
end

function spatial_predict(
        ens::SDMEnsemble, grid::EnvironmentalGrid;
        type::Symbol = :cloglog,
        layers::Union{Nothing, AbstractVector{Symbol}} = nothing,
        kwargs...
    )
    req_layers = layers === nothing ? _model_covariate_names(ens) : collect(Symbol, layers)
    quad = background_quadrature(grid; layers = req_layers)
    μ, σ = predict_suitability(ens, quad.covariates; return_sd = true, type, kwargs...)
    ny, nx = length(grid.ys), length(grid.xs)
    V = fill(NaN, ny, nx)
    S = fill(NaN, ny, nx)
    @inbounds for q in eachindex(quad.indices)
        ci = quad.indices[q]
        V[ci] = μ[q]
        S[ci] = σ[q]
    end
    return SpatialPrediction(grid, V, S, type, :SDMEnsemble)
end
