"""
    EcologicalDistributionModelsRastersExt

Weak-dependency extension converting between `Rasters.jl` (`RasterStack`, `Raster`) and
`EcologicalDistributionModels.jl` (`EnvironmentalGrid`, `SpatialPrediction`).
"""
module EcologicalDistributionModelsRastersExt

using EcologicalDistributionModels: EnvironmentalGrid, SpatialDomainError,
                                    SpatialPrediction
using Rasters: Rasters

function _extract_xy_axes(obj)
    xdim = Rasters.dims(obj, Rasters.X)
    ydim = Rasters.dims(obj, Rasters.Y)
    (xdim === nothing || ydim === nothing) &&
        throw(SpatialDomainError(:dims, Rasters.dims(obj),
                                 "Raster object must carry both X and Y dimensions"))
    xs = Float64.(collect(Rasters.lookup(xdim)))
    ys = Float64.(collect(Rasters.lookup(ydim)))
    return xs, ys
end

function _orient_layer_matrix(A, xs::Vector{Float64}, ys::Vector{Float64})
    ny, nx = length(ys), length(xs)
    raw = Array(A)
    mat = if size(raw) == (nx, ny)
        permutedims(Float64.(replace(raw, missing => NaN)), (2, 1))
    elseif size(raw) == (ny, nx)
        Float64.(replace(raw, missing => NaN))
    else
        throw(SpatialDomainError(:size, size(raw),
                                 "layer array size $(size(raw)) does not match ($ny, $nx)"))
    end
    # Ensure strictly ascending coordinate order
    if length(xs) > 1 && xs[1] > xs[end]
        mat = reverse(mat; dims=2)
    end
    if length(ys) > 1 && ys[1] > ys[end]
        mat = reverse(mat; dims=1)
    end
    return mat
end

function _from_raster_stack(rs::Rasters.AbstractRasterStack;
                            crs::Union{Nothing,AbstractString}=nothing)
    xs0, ys0 = _extract_xy_axes(rs)
    xs = length(xs0) > 1 && xs0[1] > xs0[end] ? reverse(xs0) : xs0
    ys = length(ys0) > 1 && ys0[1] > ys0[end] ? reverse(ys0) : ys0
    names = Tuple(Symbol(k) for k in keys(rs))
    mats = Tuple(_orient_layer_matrix(rs[k], xs0, ys0) for k in keys(rs))
    crs_val = crs !== nothing ? String(crs) :
              (Rasters.crs(rs) === nothing ? nothing : string(Rasters.crs(rs)))
    return EnvironmentalGrid(xs, ys, NamedTuple{names}(mats); crs=crs_val)
end

function _from_raster_stack(r::Rasters.AbstractRaster; name::Symbol=:layer,
                            crs::Union{Nothing,AbstractString}=nothing)
    xs0, ys0 = _extract_xy_axes(r)
    xs = length(xs0) > 1 && xs0[1] > xs0[end] ? reverse(xs0) : xs0
    ys = length(ys0) > 1 && ys0[1] > ys0[end] ? reverse(ys0) : ys0
    mat = _orient_layer_matrix(r, xs0, ys0)
    crs_val = crs !== nothing ? String(crs) :
              (Rasters.crs(r) === nothing ? nothing : string(Rasters.crs(r)))
    return EnvironmentalGrid(xs, ys, NamedTuple{(name,)}((mat,)); crs=crs_val)
end

function _to_raster_stack(grid::EnvironmentalGrid)
    dims = (Rasters.X(grid.xs), Rasters.Y(grid.ys))
    layers = NamedTuple{Tuple(grid.layer_names)}(Tuple(begin
                                                           M = copy(grid.layers[s])
                                                           M[.!grid.mask] .= NaN
                                                           Rasters.Raster(permutedims(M,
                                                                                      (2,
                                                                                       1)),
                                                                          dims; name=s)
                                                       end
                                                       for s in grid.layer_names))
    return Rasters.RasterStack(layers)
end

function _to_raster_stack(pred::SpatialPrediction)
    dims = (Rasters.X(pred.grid.xs), Rasters.Y(pred.grid.ys))
    val_r = Rasters.Raster(permutedims(pred.values, (2, 1)), dims; name=pred.scale)
    if pred.se === nothing
        return val_r
    end
    se_r = Rasters.Raster(permutedims(pred.se, (2, 1)), dims; name=:se)
    return Rasters.RasterStack((; prediction=val_r, se=se_r))
end

end # module EcologicalDistributionModelsRastersExt
