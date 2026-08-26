using SHA
using TOML

@testset "legacy fixtures are complete" begin
    root = joinpath(@__DIR__, "fixtures")
    two_d = TOML.parsefile(joinpath(root, "legacy_2d", "core.toml"))
    three_d = TOML.parsefile(joinpath(root, "legacy_3d", "core.toml"))
    required = Set([
        "seed",
        "nearest_distance2",
        "nearest_coordinate",
        "push_path",
        "lineage_ids",
        "weighted_ji",
        "empty_union_ji",
    ])
    @test required ⊆ Set(keys(two_d))
    @test required ⊆ Set(keys(three_d))
    @test two_d["dimension"] == 2
    @test three_d["dimension"] == 3
end
