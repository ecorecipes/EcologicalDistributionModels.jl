using JET
using EcologicalDistributionModels
using Test

@testset "JET static analysis" begin
    JET.test_package(
        EcologicalDistributionModels;
        target_modules = (EcologicalDistributionModels,),
        toplevel_logger = nothing,
    )
end
