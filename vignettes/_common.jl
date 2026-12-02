# Shared presentation helpers for the vignettes: plot defaults, and a small Markdown
# table for summaries assembled by hand. Nothing here computes a statistical result;
# every number comes from EcologicalDistributionModels.jl and its sibling extensions.

using Markdown: Markdown
using Plots: Plots

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # GR without a display
Plots.default(;
    size = (680, 400), dpi = 200, legend = :outertopright, framestyle = :box,
    titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 9,
    left_margin = 4Plots.mm, bottom_margin = 4Plots.mm, linewidth = 2
)

"""
    fmt(x; digits=3)

Format a value for a Markdown table cell.
"""
fmt(x::Bool; digits = 3) = x ? "yes" : "-"
fmt(x::Integer; digits = 3) = string(x)
function fmt(x::Rational; digits = 3)
    return isone(denominator(x)) ? string(numerator(x)) : fmt(Float64(x); digits)
end
function fmt(x::AbstractFloat; digits = 3)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    if x != 0.0 && abs(x) < 10.0^(-digits)
        return string(round(x; sigdigits = 2))
    end
    r = round(x; digits)
    return r == round(r) && digits <= 2 ? string(Int(round(r))) : string(r)
end
fmt(x::Symbol; digits = 3) = "`" * String(x) * "`"
fmt(x::AbstractVector{Symbol}; digits = 3) = isempty(x) ? "none" : join(fmt.(x), ", ")
fmt(::Nothing; digits = 3) = "none"
fmt(x; digits = 3) = string(x)

"""
    md_table(header, rows; digits=3)

Build a Markdown table from a header vector and row vectors.
"""
function md_table(header, rows; digits = 3)
    cell(x) = replace(x isa AbstractString ? x : fmt(x; digits), "|" => "\\|")
    io = IOBuffer()
    println(io, "| ", join(cell.(header), " | "), " |")
    println(io, "|:--", repeat("|--:", length(header) - 1), "|")
    for r in rows
        println(io, "| ", join(cell.(r), " | "), " |")
    end
    return Markdown.parse(String(take!(io)))
end

"""
    labelled_table(corner, row_labels, column_labels, M; digits=3)

Build a Markdown table of matrix `M` with labelled rows and columns.
"""
function labelled_table(corner, row_labels, column_labels, M::AbstractMatrix; digits = 3)
    return md_table(
        vcat(corner, collect(column_labels)),
        [vcat(row_labels[i], collect(M[i, :])) for i in axes(M, 1)]; digits
    )
end

"""
    png_figure(plot)

Wrap a plot so Quarto writes a PNG image usable across Markdown, HTML, and PDF.
"""
struct PNGFigure{P}
    plot::P
end
png_figure(plot) = PNGFigure(plot)
Base.show(io::IO, m::MIME"image/png", f::PNGFigure) = show(io, m, f.plot)
Base.show(io::IO, ::MIME"text/plain", ::PNGFigure) = print(io, "figure")
