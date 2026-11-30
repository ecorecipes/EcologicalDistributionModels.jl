using Documenter
using EcologicalInterfaces
using EcologicalDistributionModels

DocMeta.setdocmeta!(EcologicalDistributionModels, :DocTestSetup,
                    :(using EcologicalDistributionModels); recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

in_field(field) = page -> occursin(Regex("/\\d+_" * field * "_"), "/" * last(page))

pages = Any["Home" => "index.md"]
all_tuts = tutorial_pages()
ecology = filter(in_field("ecology"), all_tuts)
tutorials = filter(p -> !(p in ecology), all_tuts)
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
isempty(ecology) || push!(pages, "Case studies" => ["Ecology" => ecology])

append!(pages,
        Any["Categorical blueprint" => "categorical.md",
            "API Reference" => ["Spatial grids, datasets & features" => "api/spatial.md",
                                "Point-process, PA, Integrated, Occupancy & Joint SDMs" => "api/models.md",
                                "Evaluation, spatial CV, extrapolation & ensembles" => "api/evaluation.md",
                                "Ecosystem adapters, extensions & exceptions" => "api/extensions.md"]])

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "EcologicalDistributionModels.jl"),
     remotes=ei_remotes)
else
    (; remotes=nothing)
end

makedocs(;
         remote_kw...,
         modules=[EcologicalDistributionModels, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="EcologicalDistributionModels.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/EcologicalDistributionModels.jl",
                                repolink="https://github.com/ecorecipes/EcologicalDistributionModels.jl",
                                edit_link="main"),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/EcologicalDistributionModels.jl.git",
                                    devbranch="main")
