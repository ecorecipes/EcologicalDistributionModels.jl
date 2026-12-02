# Typed exception hierarchy: every error carries the offending name/value.

"""
    DistributionModelError <: Exception

Abstract root exception for domain, extrapolation, optimisation, and extension errors raised
by `EcologicalDistributionModels.jl`.
"""
abstract type DistributionModelError <: Exception end

"""
    SpatialDomainError(field, value, detail) <: DistributionModelError

Thrown when a spatial grid, coordinate pair, bounding extent, or coarsening factor violates
geometric or domain requirements.
"""
struct SpatialDomainError <: DistributionModelError
    field::Symbol
    value::Any
    detail::String
end

function Base.showerror(io::IO, e::SpatialDomainError)
    print(
        io, "SpatialDomainError on `", e.field, "` (value=", repr(e.value), "): ",
        e.detail
    )
    return nothing
end

"""
    ExtrapolationError(variable, value, detail) <: DistributionModelError

Thrown when a projection or feature transformation encounters invalid or unsupported novel
environmental conditions (such as non-finite covariates or degenerate reference ranges).
"""
struct ExtrapolationError <: DistributionModelError
    variable::Symbol
    value::Any
    detail::String
end

function Base.showerror(io::IO, e::ExtrapolationError)
    print(
        io, "ExtrapolationError on `", e.variable, "` (value=", repr(e.value), "): ",
        e.detail
    )
    return nothing
end

"""
    FittingError(model, detail) <: DistributionModelError

Thrown when a species distribution model fails numerical optimisation, encounters a
non-finite objective, or cannot form a valid parameter estimate.
"""
struct FittingError <: DistributionModelError
    model::Symbol
    detail::String
end

function Base.showerror(io::IO, e::FittingError)
    print(io, "FittingError in `", e.model, "`: ", e.detail)
    return nothing
end

"""
    MissingSDMExtensionError(operation, package) <: DistributionModelError

Thrown when an optional weak-dependency extension operation (`operation`) is called before
its trigger `package` has been loaded with `using`.
"""
struct MissingSDMExtensionError <: DistributionModelError
    operation::Symbol
    package::Symbol
end

function Base.showerror(io::IO, e::MissingSDMExtensionError)
    print(
        io, "MissingSDMExtensionError: `", e.operation, "` requires `using ", e.package,
        "` to load its weak-dependency extension."
    )
    return nothing
end
