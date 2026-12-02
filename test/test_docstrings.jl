function owned_undocumented(M; allow = Symbol[])
    return filter(
        n -> Base.which(M, n) === M && n ∉ allow,
        Base.Docs.undocumented_names(M)
    )
end

@testset "docstrings, ADR 0009 hygiene, and reserved names" begin
    undoc = owned_undocumented(EcologicalDistributionModels)
    @test isempty(undoc)
    isempty(undoc) || println("Undocumented exports: ", undoc)

    @test length(names(EcologicalDistributionModels)) > 55
    for reserved in (
            :regret, :regrets, :compose, :otimes, :id, :mcopy, :delete, :braid,
            :dom, :codom,
        )
        @test reserved ∉ names(EcologicalDistributionModels)
        @test !isdefined(EcologicalDistributionModels, reserved)
    end

    # Verify Catlab, GATlab, and ACSets do not appear anywhere in Project.toml
    proj_text = read(joinpath(@__DIR__, "..", "Project.toml"), String)
    for forbidden in ("Catlab", "GATlab", "ACSets")
        @test !occursin(forbidden, proj_text)
    end
end

@testset "no closure writes to a captured variable (zero Core.Box)" begin
    boxed = String[]
    for name in names(EcologicalDistributionModels; all = true)
        isdefined(EcologicalDistributionModels, name) || continue
        f = getfield(EcologicalDistributionModels, name)
        f isa Function || continue
        for method in methods(f)
            method.module === EcologicalDistributionModels || continue
            code = try
                Base.uncompressed_ir(method)
            catch
                continue
            end
            for statement in code.code
                statement isa Expr && statement.head === :(=) || continue
                target = statement.args[1]
                target isa Core.SlotNumber || continue
                occursin("Core.Box", string(statement.args[2])) || continue
                push!(
                    boxed,
                    string(
                        method.name, " (", basename(string(method.file)), ":",
                        method.line, "): ", code.slotnames[target.id]
                    )
                )
            end
        end
    end
    @test isempty(unique(boxed))
    isempty(boxed) || foreach(println, sort(unique(boxed)))
end
