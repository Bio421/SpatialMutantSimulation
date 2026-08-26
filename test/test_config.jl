@testset "dimension presets" begin
    c2 = load_config(joinpath(@__DIR__, "..", "config", "presets", "2d.toml"))
    @test c2.simulation isa SimulationConfig{2}
    @test c2.simulation.end_population == 100_000
    @test c2.sampling.sample_shape == (10, 10)
    @test c2.sampling.random_sample_count == 100
    @test c2.sampling.methods == [:random, :grid, :margin]
    @test c2.sampling.mutation_filter === nothing
    @test c2.sampling.grid_line_counts == collect(2:16)

    c3 = load_config(joinpath(@__DIR__, "..", "config", "presets", "3d.toml"))
    @test c3.simulation isa SimulationConfig{3}
    @test c3.simulation.end_population == 300_000
    @test c3.sampling.sample_shape == (5, 5, 4)
    @test c3.sampling.random_sample_count == 300
    @test c3.sampling.methods == [:random, :grid, :margin]
    @test c3.sampling.mutation_filter === nothing
end

@testset "single-run parsing and validation" begin
    legacy3 = load_config(joinpath(@__DIR__, "..", "config", "presets", "legacy_3d.toml"))
    @test legacy3 isa RunConfig{3}
    @test_throws ArgumentError SamplingConfig{2}(
        [:random], (10, 10), 100, collect(2:16), 1.01, 20_000, nothing, 5.0,
    )
    @test_throws ArgumentError SamplingConfig{3}(
        [:random], (5, 5, 4), 300, collect(2:16), 0.90, 60_000, -0.1, 5.0,
    )
end

@testset "mutant introduction can be disabled beyond N" begin
    config = SimulationConfig{2}(
        1_000,
        1.0,
        0.0,
        1,
        1_001,
        10.0,
        0.5,
        0.0,
        0.01,
        :final,
        0.0,
        20,
        10_000,
    )
    @test config.mutant_start_population == 1_001
end
