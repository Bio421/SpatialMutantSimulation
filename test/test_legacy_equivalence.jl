using SHA
using TOML
using Random

function canonical_integer_hash(values)
    return uppercase(bytes2hex(sha256(codeunits(join(vec(values), ",")))))
end

@testset "compact simulation fixtures are available" begin
    for dimension in (2, 3)
        fixture_path = joinpath(
            @__DIR__,
            "fixtures",
            "legacy_$(dimension)d",
            "simulation.toml",
        )
        @test isfile(fixture_path)
        fixture = TOML.parsefile(fixture_path)
        seed = UInt64(parse(Int, fixture["seed"]))
        config = dimension == 2 ? small_simulation_config(
            Val(2);
            end_population=fixture["end_population"],
            push_radius=fixture["push_radius"],
            target_fmut=0.7,
            mt_fitness=fixture["mt_fitness"],
            fmut_tolerance=0.02,
        ) : small_simulation_config(
            Val(3);
            end_population=fixture["end_population"],
            push_radius=fixture["push_radius"],
            target_fmut=0.5,
            mt_fitness=fixture["mt_fitness"],
            fmut_tolerance=0.5,
        )

        Random.seed!(UInt32(seed))
        result = run_simulation(config; rng=Random.default_rng(), seed=seed)
        @test string(result.status) == fixture["status"]
        @test result.population == fixture["population"]
        @test result.iterations == fixture["event_count"]
        @test result.state.primary_count == fixture["primary_count"]
        @test result.state.mutant_count == fixture["mutant_count"]
        @test result.state.division_count == fixture["division_count"]
        @test count(!iszero, result.state.lattice) == fixture["occupied_count"]
        @test result.realized_fmut == fixture["realized_fmut"]
        @test canonical_integer_hash(result.state.lattice) == fixture["lattice_sha256"]
        @test canonical_integer_hash(sort!(collect(result.state.mutant_ids))) ==
              fixture["mutant_ids_sha256"]
    end
end
