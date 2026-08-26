@testset "tumour and method streams are stable" begin
    config = small_run_config(Val(2))
    growth = method_seed(config, 1, :growth)
    seeds = [method_seed(config, 1, method) for method in config.sampling.methods]
    @test length(unique([growth; seeds])) == 4
    @test seeds == [
        method_seed(config, 1, method) for method in (:random, :grid, :margin)
    ]
    @test method_seed(config, 1, :random) != method_seed(config, 2, :random)
end

@testset "one call returns one tumour" begin
    result = run_tumour(small_run_config(Val(2)); tumour_id=1)
    @test result.tumour_id == 1
    @test result isa RunResult{2}
    @test result.config isa RunConfig{2}
    if result.simulation.status == :complete
        @test Set(keys(result.sampling)) == Set([:random, :grid, :margin])
        @test length(result.sampling) == 3
    end
    @test !hasproperty(result, :tumours)
    @test !hasproperty(result, :attempts)
end

@testset "extinct tumour is not replaced or sampled" begin
    base = small_run_config(Val(3))
    config = RunConfig{3}(
        extinction_config(Val(3)),
        base.sampling,
        base.output,
        base.plotting,
        UInt64(7),
        :split,
    )
    result = run_tumour(config; tumour_id=1)
    @test result.simulation.status == :extinct
    @test isempty(result.sampling)
    @test result.tumour_id == 1
end
