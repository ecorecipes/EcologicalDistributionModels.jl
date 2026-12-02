# Spatial domain grids, covariate extraction, quadrature,
# occurrence datasets, and spatial prediction containers.

"""
    EnvironmentalGrid(xs, ys, layers; mask=nothing, crs=nothing)

Immutable 2D raster-like environmental covariate grid implementing
`EcologicalInterfaces.AbstractSpatialDomain`.

- `xs::Vector{Float64}`: strictly increasing cell-centre x-coordinates (length `nx`).
- `ys::Vector{Float64}`: strictly increasing cell-centre y-coordinates (length `ny`).
- `layers::Dict{Symbol,Matrix{Float64}}`: environmental layers, each of size `(ny, nx)`
  where `layer[iy, ix]` gives the value at `(xs[ix], ys[iy])`.
- `mask::BitMatrix`: size `(ny, nx)`, `true` for valid habitat cells included in quadrature
  and spatial predictions. Defaults to cells where every layer is finite.
- `crs::Union{Nothing,String}`: optional coordinate reference system string (e.g.
  `"EPSG:4326"`).
- `layer_names::Vector{Symbol}`: canonical ordered list of layer names.

Supports `EcologicalInterfaces.spatial_crs`, `spatial_extent`, `spatial_resolution`, and
`spatial_orientation` (always `:south_up`, since row `1` corresponds to minimum `y` and `ys`
is strictly increasing), together with [`extract_covariates`](@ref), [`restrict_grid`](@ref),
[`coarsen_grid`](@ref), [`grid_to_table`](@ref), and [`background_quadrature`](@ref).
"""
struct EnvironmentalGrid <: EcologicalInterfaces.AbstractSpatialDomain
    xs::Vector{Float64}
    ys::Vector{Float64}
    layers::Dict{Symbol, Matrix{Float64}}
    mask::BitMatrix
    crs::Union{Nothing, String}
    layer_names::Vector{Symbol}
    function EnvironmentalGrid(
            xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real},
            layers::Union{AbstractDict, NamedTuple};
            mask::Union{Nothing, AbstractMatrix{Bool}} = nothing,
            crs::Union{Nothing, AbstractString} = nothing
        )
        xv = Float64.(collect(xs))
        yv = Float64.(collect(ys))
        isempty(xv) &&
            throw(SpatialDomainError(:xs, xv, "xs must contain at least one coordinate"))
        isempty(yv) &&
            throw(SpatialDomainError(:ys, yv, "ys must contain at least one coordinate"))
        all(isfinite, xv) ||
            throw(SpatialDomainError(:xs, xv, "xs must contain only finite coordinates"))
        all(isfinite, yv) ||
            throw(SpatialDomainError(:ys, yv, "ys must contain only finite coordinates"))
        length(xv) > 1 && !all(>(0.0), diff(xv)) &&
            throw(SpatialDomainError(:xs, xv, "xs must be strictly increasing"))
        length(yv) > 1 && !all(>(0.0), diff(yv)) &&
            throw(SpatialDomainError(:ys, yv, "ys must be strictly increasing"))
        ny, nx = length(yv), length(xv)
        dict = Dict{Symbol, Matrix{Float64}}()
        names = Symbol[]
        for (k, v) in pairs(layers)
            sym = Symbol(k)
            mat = Matrix{Float64}(v)
            size(mat) == (ny, nx) ||
                throw(
                SpatialDomainError(
                    sym, size(mat),
                    "layer :$sym has size $(size(mat)), expected ($ny, $nx)"
                )
            )
            dict[sym] = copy(mat)
            push!(names, sym)
        end
        isempty(dict) &&
            throw(
            SpatialDomainError(
                :layers, names,
                "at least one environmental layer is required"
            )
        )
        if layers isa AbstractDict
            sort!(names)
        end
        m = if mask === nothing
            bm = trues(ny, nx)
            for sym in names
                mat = dict[sym]
                @inbounds for j in 1:nx, i in 1:ny
                    isfinite(mat[i, j]) || (bm[i, j] = false)
                end
            end
            bm
        else
            size(mask) == (ny, nx) ||
                throw(
                SpatialDomainError(
                    :mask, size(mask),
                    "mask has size $(size(mask)), expected ($ny, $nx)"
                )
            )
            BitMatrix(mask)
        end
        # Ensure every unmasked cell has finite values across all layers
        for sym in names
            mat = dict[sym]
            @inbounds for j in 1:nx, i in 1:ny
                if m[i, j] && !isfinite(mat[i, j])
                    throw(
                        SpatialDomainError(
                            sym, (i, j),
                            "unmasked cell ($i, $j) has non-finite value in layer :$sym"
                        )
                    )
                end
            end
        end
        crs_str = crs === nothing ? nothing : String(crs)
        return new(xv, yv, dict, m, crs_str, names)
    end
end

function Base.:(==)(a::EnvironmentalGrid, b::EnvironmentalGrid)
    a.xs == b.xs && a.ys == b.ys && a.mask == b.mask && a.crs == b.crs &&
        a.layer_names == b.layer_names || return false
    for sym in a.layer_names
        isequal(a.layers[sym], b.layers[sym]) || return false
    end
    return true
end

function Base.hash(g::EnvironmentalGrid, h::UInt)
    h = hash(g.crs, hash(g.mask, hash(g.ys, hash(g.xs, hash(g.layer_names, h)))))
    for sym in g.layer_names
        h = hash(g.layers[sym], h)
    end
    return h
end

function _cell_edges(coords::Vector{Float64})
    n = length(coords)
    edges = Vector{Float64}(undef, n + 1)
    if n == 1
        edges[1] = coords[1] - 0.5
        edges[2] = coords[1] + 0.5
        return edges
    end
    edges[1] = coords[1] - 0.5 * (coords[2] - coords[1])
    for i in 2:n
        edges[i] = 0.5 * (coords[i - 1] + coords[i])
    end
    edges[n + 1] = coords[n] + 0.5 * (coords[n] - coords[n - 1])
    return edges
end

EcologicalInterfaces.spatial_crs(g::EnvironmentalGrid) = g.crs

function EcologicalInterfaces.spatial_extent(g::EnvironmentalGrid)
    xe = _cell_edges(g.xs)
    ye = _cell_edges(g.ys)
    return (; xmin = xe[1], xmax = xe[end], ymin = ye[1], ymax = ye[end])
end

function EcologicalInterfaces.spatial_resolution(g::EnvironmentalGrid)
    dx = length(g.xs) > 1 ? mean(diff(g.xs)) : 1.0
    dy = length(g.ys) > 1 ? mean(diff(g.ys)) : 1.0
    return (; dx, dy)
end

EcologicalInterfaces.spatial_orientation(::EnvironmentalGrid) = :south_up

function _nearest_index(v::Vector{Float64}, x::Float64)
    n = length(v)
    n == 1 && return 1
    idx = searchsortedfirst(v, x)
    idx == 1 && return 1
    idx > n && return n
    return abs(x - v[idx - 1]) <= abs(v[idx] - x) ? (idx - 1) : idx
end

function _interp_bracket(v::Vector{Float64}, x::Float64)
    n = length(v)
    if n == 1 || x <= v[1]
        return 1, 1, 0.0
    elseif x >= v[n]
        return n, n, 0.0
    end
    hi = searchsortedfirst(v, x)
    lo = hi - 1
    t = (x - v[lo]) / (v[hi] - v[lo])
    return lo, hi, t
end

"""
    extract_covariates(grid::EnvironmentalGrid, coords::AbstractMatrix;
                       method=:bilinear, layers=grid.layer_names, oob=:error) -> Matrix{Float64}

Extract environmental covariate values from `grid` at an `n × 2` matrix of spatial
coordinates `[x y]`.

- `method = :bilinear` (default) performs bilinear interpolation across surrounding cell
  centres (clamping cleanly inside the outer half-cell rim); `method = :nearest` snaps to
  the nearest cell centre.
- `layers` specifies the ordered subset of layer names to extract.
- `oob = :error` throws [`SpatialDomainError`](@ref) for coordinates outside
  `spatial_extent(grid)`; `oob = :nan` fills out-of-bounds rows with `NaN`.
"""
function extract_covariates(
        grid::EnvironmentalGrid, coords::AbstractMatrix;
        method::Symbol = :bilinear,
        layers::AbstractVector{Symbol} = grid.layer_names,
        oob::Symbol = :error
    )
    method in (:nearest, :bilinear) ||
        throw(ArgumentError("method must be :nearest or :bilinear, got :$method"))
    oob in (:error, :nan) ||
        throw(ArgumentError("oob must be :error or :nan, got :$oob"))
    size(coords, 2) == 2 ||
        throw(SpatialDomainError(:coords, size(coords), "coords must be an n x 2 matrix"))
    for sym in layers
        haskey(grid.layers, sym) ||
            throw(SpatialDomainError(:layers, sym, "layer :$sym not found in grid"))
    end
    ext = EcologicalInterfaces.spatial_extent(grid)
    n = size(coords, 1)
    p = length(layers)
    out = Matrix{Float64}(undef, n, p)
    mats = Matrix{Float64}[grid.layers[sym] for sym in layers]
    @inbounds for k in 1:n
        x = Float64(coords[k, 1])
        y = Float64(coords[k, 2])
        if !(isfinite(x) && isfinite(y)) ||
                x < ext.xmin || x > ext.xmax || y < ext.ymin || y > ext.ymax
            if oob === :error
                throw(
                    SpatialDomainError(
                        :coords, (x, y),
                        "coordinate ($x, $y) lies outside grid extent $(ext)"
                    )
                )
            else
                for j in 1:p
                    out[k, j] = NaN
                end
                continue
            end
        end
        if method === :nearest
            ix = _nearest_index(grid.xs, x)
            iy = _nearest_index(grid.ys, y)
            for j in 1:p
                out[k, j] = grid.mask[iy, ix] ? mats[j][iy, ix] : NaN
            end
        else
            ix0, ix1, tx = _interp_bracket(grid.xs, x)
            iy0, iy1, ty = _interp_bracket(grid.ys, y)
            m00 = grid.mask[iy0, ix0]
            m01 = grid.mask[iy0, ix1]
            m10 = grid.mask[iy1, ix0]
            m11 = grid.mask[iy1, ix1]
            w00 = m00 ? (1.0 - tx) * (1.0 - ty) : 0.0
            w01 = m01 ? tx * (1.0 - ty) : 0.0
            w10 = m10 ? (1.0 - tx) * ty : 0.0
            w11 = m11 ? tx * ty : 0.0
            wsum = w00 + w01 + w10 + w11
            if wsum == 0.0
                for j in 1:p
                    out[k, j] = NaN
                end
            else
                invw = 1.0 / wsum
                for j in 1:p
                    M = mats[j]
                    val = (w00 > 0.0 ? w00 * M[iy0, ix0] : 0.0) +
                        (w01 > 0.0 ? w01 * M[iy0, ix1] : 0.0) +
                        (w10 > 0.0 ? w10 * M[iy1, ix0] : 0.0) +
                        (w11 > 0.0 ? w11 * M[iy1, ix1] : 0.0)
                    out[k, j] = val * invw
                end
            end
        end
    end
    return out
end

"""
    restrict_grid(grid::EnvironmentalGrid, x_bounds::Tuple{Real,Real},
                  y_bounds::Tuple{Real,Real}) -> EnvironmentalGrid

Restrict `grid` to the rectangular sub-domain `[x_bounds[1], x_bounds[2]] × [y_bounds[1],
y_bounds[2]]` (selecting cell centres inside the closed bounds).

Restricting to the full grid returns an equal grid, and nested restrictions compose
associatively. Throws
[`SpatialDomainError`](@ref) if the sub-domain contains no grid cells.
"""
function restrict_grid(
        grid::EnvironmentalGrid, x_bounds::Tuple{Real, Real},
        y_bounds::Tuple{Real, Real}
    )
    xmin, xmax = Float64(x_bounds[1]), Float64(x_bounds[2])
    ymin, ymax = Float64(y_bounds[1]), Float64(y_bounds[2])
    xmin <= xmax ||
        throw(SpatialDomainError(:x_bounds, x_bounds, "x_bounds[1] must be <= x_bounds[2]"))
    ymin <= ymax ||
        throw(SpatialDomainError(:y_bounds, y_bounds, "y_bounds[1] must be <= y_bounds[2]"))
    ix = findall(x -> xmin <= x <= xmax, grid.xs)
    iy = findall(y -> ymin <= y <= ymax, grid.ys)
    (isempty(ix) || isempty(iy)) &&
        throw(
        SpatialDomainError(
            :bounds, (x_bounds, y_bounds),
            "restriction window contains no grid cell centres"
        )
    )
    new_layers = NamedTuple{Tuple(grid.layer_names)}(
        Tuple(
            grid.layers[s][iy, ix]
                for s in grid.layer_names
        )
    )
    return EnvironmentalGrid(
        grid.xs[ix], grid.ys[iy], new_layers;
        mask = grid.mask[iy, ix], crs = grid.crs
    )
end

"""
    coarsen_grid(grid::EnvironmentalGrid, factor::Integer) -> EnvironmentalGrid

Upscale `grid` by aggregating non-overlapping `factor × factor` cell blocks using the mean
of unmasked cells in each block.

Requires `factor >= 1` and `factor <= min(length(grid.xs), length(grid.ys))`. A coarsened
cell is unmasked if at least one fine cell inside its block is unmasked.
"""
function coarsen_grid(grid::EnvironmentalGrid, factor::Integer)
    f = Int(factor)
    ny, nx = length(grid.ys), length(grid.xs)
    f >= 1 || throw(SpatialDomainError(:factor, factor, "factor must be >= 1"))
    f == 1 && return grid
    (f <= ny && f <= nx) ||
        throw(
        SpatialDomainError(
            :factor, factor,
            "factor $f exceeds grid dimensions ($ny, $nx)"
        )
    )
    ny_c = fld(ny, f)
    nx_c = fld(nx, f)
    xs_c = Vector{Float64}(undef, nx_c)
    ys_c = Vector{Float64}(undef, ny_c)
    for j in 1:nx_c
        cols = ((j - 1) * f + 1):(j * f)
        xs_c[j] = mean(view(grid.xs, cols))
    end
    for i in 1:ny_c
        rows = ((i - 1) * f + 1):(i * f)
        ys_c[i] = mean(view(grid.ys, rows))
    end
    mask_c = falses(ny_c, nx_c)
    mats_c = Dict{Symbol, Matrix{Float64}}()
    for sym in grid.layer_names
        mats_c[sym] = fill(NaN, ny_c, nx_c)
    end
    @inbounds for j in 1:nx_c, i in 1:ny_c
        rows = ((i - 1) * f + 1):(i * f)
        cols = ((j - 1) * f + 1):(j * f)
        cnt = 0
        for c in cols, r in rows
            grid.mask[r, c] && (cnt += 1)
        end
        if cnt > 0
            mask_c[i, j] = true
            invc = 1.0 / cnt
            for sym in grid.layer_names
                M = grid.layers[sym]
                s = 0.0
                for c in cols, r in rows
                    grid.mask[r, c] && (s += M[r, c])
                end
                mats_c[sym][i, j] = s * invc
            end
        end
    end
    ordered = NamedTuple{Tuple(grid.layer_names)}(Tuple(mats_c[s] for s in grid.layer_names))
    return EnvironmentalGrid(xs_c, ys_c, ordered; mask = mask_c, crs = grid.crs)
end

"""
    background_quadrature(grid::EnvironmentalGrid; layers=grid.layer_names)

Extract background quadrature coordinates, covariate matrix, exact cell areas `weights`,
grid cell `indices`, and `layer_names` over all valid (`grid.mask == true`) cells of
`grid`.

Cell areas equal `Δx_j * Δy_i` from the midpoint cell edges, so `sum(weights)` equals the
exact unmasked habitat area of `grid`.
"""
function background_quadrature(
        grid::EnvironmentalGrid;
        layers::AbstractVector{Symbol} = grid.layer_names
    )
    for sym in layers
        haskey(grid.layers, sym) ||
            throw(SpatialDomainError(:layers, sym, "layer :$sym not found in grid"))
    end
    xe = _cell_edges(grid.xs)
    ye = _cell_edges(grid.ys)
    dx = diff(xe)
    dy = diff(ye)
    ny, nx = length(grid.ys), length(grid.xs)
    idx = CartesianIndex{2}[]
    sizehint!(idx, count(grid.mask))
    for j in 1:nx, i in 1:ny
        grid.mask[i, j] && push!(idx, CartesianIndex(i, j))
    end
    Q = length(idx)
    Q > 0 || throw(SpatialDomainError(:mask, 0, "grid mask contains zero valid cells"))
    p = length(layers)
    coords = Matrix{Float64}(undef, Q, 2)
    covs = Matrix{Float64}(undef, Q, p)
    weights = Vector{Float64}(undef, Q)
    mats = Matrix{Float64}[grid.layers[sym] for sym in layers]
    @inbounds for q in 1:Q
        ci = idx[q]
        i, j = ci[1], ci[2]
        coords[q, 1] = grid.xs[j]
        coords[q, 2] = grid.ys[i]
        weights[q] = dx[j] * dy[i]
        for l in 1:p
            covs[q, l] = mats[l][i, j]
        end
    end
    return (;
        coords, covariates = covs, weights, indices = idx,
        layer_names = collect(Symbol, layers),
    )
end

"""
    grid_to_table(grid::EnvironmentalGrid; masked_only=true) -> NamedTuple

Convert `grid` into a `Tables.jl`-compatible column table `(; x, y, area, <layers>...)`.
When `masked_only=true` (default), only cells where `grid.mask` is `true` are included.
"""
function grid_to_table(grid::EnvironmentalGrid; masked_only::Bool = true)
    xe = _cell_edges(grid.xs)
    ye = _cell_edges(grid.ys)
    dx = diff(xe)
    dy = diff(ye)
    ny, nx = length(grid.ys), length(grid.xs)
    x_col = Float64[]
    y_col = Float64[]
    a_col = Float64[]
    layer_cols = [Float64[] for _ in grid.layer_names]
    mats = [grid.layers[s] for s in grid.layer_names]
    for j in 1:nx, i in 1:ny
        if masked_only && !grid.mask[i, j]
            continue
        end
        push!(x_col, grid.xs[j])
        push!(y_col, grid.ys[i])
        push!(a_col, dx[j] * dy[i])
        for l in eachindex(mats)
            push!(layer_cols[l], mats[l][i, j])
        end
    end
    syms = Tuple(vcat([:x, :y, :area], grid.layer_names))
    vals = Tuple(vcat(Any[x_col, y_col, a_col], layer_cols))
    return NamedTuple{syms}(vals)
end

"""
    OccurrenceDataset(kind, coords, covariates; response=nothing, covariate_names=nothing,
                      species_names=nothing, effort=ones(size(coords, 1)))

Immutable ecological occurrence dataset supporting four sampling designs (`kind`):
- `:presence_only`: `response === nothing` (point locations of detections).
- `:presence_absence`: `response::Vector{Float64}` of binary `0`/`1` observations.
- `:abundance`: `response::Vector{Float64}` of nonnegative counts or abundances.
- `:community`: `response::Matrix{Float64}` (`n_sites × n_species`) for joint species
  distribution modelling.
"""
struct OccurrenceDataset
    kind::Symbol
    coords::Matrix{Float64}
    covariates::Matrix{Float64}
    covariate_names::Vector{Symbol}
    response::Union{Nothing, Vector{Float64}, Matrix{Float64}}
    species_names::Vector{Symbol}
    effort::Vector{Float64}
    function OccurrenceDataset(
            kind::Symbol, coords::AbstractMatrix,
            covariates::AbstractMatrix;
            response = nothing,
            covariate_names = nothing,
            species_names = nothing,
            effort::AbstractVector{<:Real} = ones(size(coords, 1))
        )
        kind in (:presence_only, :presence_absence, :abundance, :community) ||
            throw(
            ArgumentError(
                "kind must be :presence_only, :presence_absence, " *
                    ":abundance, or :community; got :$kind"
            )
        )
        C = _check_finite_matrix(coords, :coords)
        X = _check_finite_matrix(covariates, :covariates)
        size(C, 2) == 2 ||
            throw(SpatialDomainError(:coords, size(C), "coords must have 2 columns [x y]"))
        n = size(C, 1)
        size(X, 1) == n ||
            throw(ArgumentError("coords ($n rows) and covariates ($(size(X, 1)) rows) must have matching row counts"))
        n >= 1 || throw(ArgumentError("dataset must contain at least one record"))
        eff = _check_finite_vector(effort, :effort)
        length(eff) == n ||
            throw(ArgumentError("effort length $(length(eff)) must match $n records"))
        all(>(0.0), eff) ||
            throw(
            SpatialDomainError(
                :effort, minimum(eff),
                "all effort values must be positive"
            )
        )
        cnames = _clean_names(covariate_names, size(X, 2), "x")
        if kind === :presence_only
            response === nothing ||
                throw(ArgumentError("presence_only dataset must have response = nothing"))
            snames = species_names === nothing ? Symbol[:species] :
                _clean_names(species_names, 1, "sp")
            return new(kind, copy(C), copy(X), cnames, nothing, snames, copy(eff))
        elseif kind === :presence_absence
            response isa AbstractVector ||
                throw(ArgumentError("presence_absence dataset requires a response vector"))
            y = _check_finite_vector(response, :response)
            length(y) == n ||
                throw(ArgumentError("response length $(length(y)) must match $n records"))
            all(v -> v == 0.0 || v == 1.0, y) ||
                throw(ArgumentError("presence_absence response must contain only 0 and 1"))
            snames = species_names === nothing ? Symbol[:species] :
                _clean_names(species_names, 1, "sp")
            return new(kind, copy(C), copy(X), cnames, copy(y), snames, copy(eff))
        elseif kind === :abundance
            response isa AbstractVector ||
                throw(ArgumentError("abundance dataset requires a response vector"))
            y = _check_finite_vector(response, :response)
            length(y) == n ||
                throw(ArgumentError("response length $(length(y)) must match $n records"))
            all(>=(0.0), y) ||
                throw(ArgumentError("abundance response must be nonnegative"))
            snames = species_names === nothing ? Symbol[:species] :
                _clean_names(species_names, 1, "sp")
            return new(kind, copy(C), copy(X), cnames, copy(y), snames, copy(eff))
        else
            response isa AbstractMatrix ||
                throw(ArgumentError("community dataset requires a site x species response matrix"))
            Y = _check_finite_matrix(response, :response)
            size(Y, 1) == n ||
                throw(ArgumentError("community response rows ($(size(Y, 1))) must match $n sites"))
            all(>=(0.0), Y) ||
                throw(ArgumentError("community response entries must be nonnegative"))
            snames = _clean_names(species_names, size(Y, 2), "sp")
            return new(kind, copy(C), copy(X), cnames, copy(Y), snames, copy(eff))
        end
    end
end

"""
    spatial_thin(coords::AbstractMatrix, min_dist::Real; rng=Xoshiro(1)) -> Vector{Int}

Spatially thin an `n × 2` coordinate matrix so that every pair of retained locations is
separated by Euclidean distance at least `min_dist`.

Uses a seeded `Xoshiro` random visiting order and returns sorted retained row indices.
"""
function spatial_thin(
        coords::AbstractMatrix, min_dist::Real;
        rng::AbstractRNG = Xoshiro(1)
    )
    C = _check_finite_matrix(coords, :coords)
    size(C, 2) == 2 ||
        throw(SpatialDomainError(:coords, size(C), "coords must have 2 columns [x y]"))
    dmin = Float64(min_dist)
    (isfinite(dmin) && dmin >= 0.0) ||
        throw(SpatialDomainError(:min_dist, min_dist, "min_dist must be finite and >= 0"))
    n = size(C, 1)
    dmin == 0.0 && return collect(1:n)
    d2 = dmin * dmin
    order = randperm(rng, n)
    kept = Int[]
    @inbounds for idx in order
        x = C[idx, 1]
        y = C[idx, 2]
        ok = true
        for k in kept
            dx = x - C[k, 1]
            dy = y - C[k, 2]
            if dx * dx + dy * dy < d2
                ok = false
                break
            end
        end
        ok && push!(kept, idx)
    end
    sort!(kept)
    return kept
end

"""
    SpatialPrediction

Immutable spatial prediction surface mapped onto an [`EnvironmentalGrid`](@ref).

Fields:
- `grid::EnvironmentalGrid`: underlying spatial domain.
- `values::Matrix{Float64}`: predicted values (`ny × nx`), `NaN` outside `grid.mask`.
- `se::Union{Nothing,Matrix{Float64}}`: optional pointwise standard errors or posterior SDs.
- `scale::Symbol`: prediction scale (e.g. `:cloglog`, `:logistic`, `:response`, `:intensity`,
  `:relative`, `:raw`, `:richness`).
- `model_type::Symbol`: name of the model that produced the prediction.

Supports `EcologicalInterfaces.spatial_orientation`, delegating to `grid` (`:south_up`).
"""
struct SpatialPrediction
    grid::EnvironmentalGrid
    values::Matrix{Float64}
    se::Union{Nothing, Matrix{Float64}}
    scale::Symbol
    model_type::Symbol
    function SpatialPrediction(
            grid::EnvironmentalGrid, values::AbstractMatrix{<:Real},
            se::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
            scale::Symbol = :cloglog, model_type::Symbol = :sdm
        )
        ny, nx = length(grid.ys), length(grid.xs)
        V = Matrix{Float64}(values)
        size(V) == (ny, nx) ||
            throw(
            SpatialDomainError(
                :values, size(V),
                "prediction matrix size $(size(V)) != ($ny, $nx)"
            )
        )
        S = if se === nothing
            nothing
        else
            Sm = Matrix{Float64}(se)
            size(Sm) == (ny, nx) ||
                throw(
                SpatialDomainError(
                    :se, size(Sm),
                    "SE matrix size $(size(Sm)) != ($ny, $nx)"
                )
            )
            copy(Sm)
        end
        return new(grid, copy(V), S, scale, model_type)
    end
end

function EcologicalInterfaces.spatial_orientation(p::SpatialPrediction)
    return EcologicalInterfaces.spatial_orientation(p.grid)
end
