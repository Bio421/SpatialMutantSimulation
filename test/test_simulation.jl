using Random

@testset "small 2D simulation is reproducible" begin
    config = small_simulation_config(
        Val(2);
        end_population=400,
        push_radius=5,
        target_fmut=0.7,
    )
    a = run_simulation(
        config;
        rng=MersenneTwister(20260826),
        seed=UInt64(20260826),
    )
    b = run_simulation(
        config;
        rng=MersenneTwister(20260826),
        seed=UInt64(20260826),
    )
    @test a.status == b.status
    @test a.population == b.population
    @test a.iterations == b.iterations
    @test a.realized_fmut == b.realized_fmut
    @test a.state.lattice == b.state.lattice
end

@testset "extinction is an explicit terminal result" begin
    config = extinction_config(Val(3))
    extinct = run_simulation(config; rng=MersenneTwister(7), seed=UInt64(7))
    @test extinct.status == :extinct
    @test extinct.population == 0
    @test ismissing(extinct.realized_fmut)
    @test extinct.iterations == 1
    @test isempty(extinct.state.mutation_weights)
    @test count(!iszero, extinct.state.lattice) == 0
end

@testset "simulation failure and initialization are auditable" begin
    initial_config = small_simulation_config(
        Val(2);
        end_population=10,
        target_fmut=0.5,
        fmut_tolerance=0.5,
        max_events=1,
    )
    initial = initialize_tumour(initial_config)
    @test population(initial) == 1
    @test initial.primary_count == 1
    @test initial.mutant_count == 0
    @test initial.lattice[11, 11] == 1

    failed = run_simulation(
        initial_config;
        rng=MersenneTwister(9),
        seed=UInt64(9),
    )
    @test failed.status in (:simulation_failed, :extinct)
    if failed.status == :simulation_failed
        @test failed.reason == "maximum event count reached"
    end
end
