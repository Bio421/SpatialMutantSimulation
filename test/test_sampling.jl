using Random

@testset "raw Euclidean distance only" begin
    @test euclidean_distance((1, 1), (4, 5)) == 5.0
    @test euclidean_distance((1, 1, 1), (3, 4, 7)) == 7.0
    @test :normalized_distance ∉ fieldnames(PairRecord{2})
    @test :normalized_distance ∉ fieldnames(PairRecord{3})
end

@testset "sample mutation filtering" begin
    state = synthetic_tumour_2d()
    indices = CartesianIndices((1:10, 1:10))
    no_filter = extract_sample(state, indices, nothing, 1, 1)
    filtered = extract_sample(state, indices, 0.50, 1, 1)
    @test 99 in no_filter.mutation_ids
    @test 99 ∉ filtered.mutation_ids
    @test no_filter.occupied == count(!iszero, state.lattice[1:10, 1:10])
end

@testset "confirmed random defaults" begin
    two_d = filled_state(Val(2), (120, 120))
    result2 = sample_tumour(
        two_d,
        :random,
        default_2d().sampling;
        rng=MersenneTwister(11),
        seed=UInt64(11),
    )
    @test result2.method == :random
    @test result2.requested == 100
    @test length(result2.samples) == 100
    @test all(sample -> Tuple(map(length, sample.indices.indices)) == (10, 10), result2.samples)
    @test all(sample -> sample.occupancy >= 0.90, result2.samples)
    @test all(
        !regions_overlap(result2.samples[i].indices, result2.samples[j].indices)
        for i in eachindex(result2.samples) for j in (i + 1):length(result2.samples)
    )

    repeat2 = sample_tumour(
        two_d,
        :random,
        default_2d().sampling;
        rng=MersenneTwister(11),
        seed=UInt64(11),
    )
    other2 = sample_tumour(
        two_d,
        :random,
        default_2d().sampling;
        rng=MersenneTwister(13),
        seed=UInt64(13),
    )
    @test getfield.(result2.samples, :center) == getfield.(repeat2.samples, :center)
    @test getfield.(result2.samples, :center) != getfield.(other2.samples, :center)

    three_d = filled_state(Val(3), (50, 50, 50))
    result3 = sample_tumour(
        three_d,
        :random,
        default_3d().sampling;
        rng=MersenneTwister(12),
        seed=UInt64(12),
    )
    @test result3.requested == 300
    @test length(result3.samples) == 300
    @test all(sample -> Tuple(map(length, sample.indices.indices)) == (5, 5, 4), result3.samples)
end

@testset "incomplete sampling is explicit and diagnostic only" begin
    state = filled_state(Val(2), (10, 10))
    config = SamplingConfig{2}(
        [:random],
        (10, 10),
        2,
        [2],
        0.90,
        5,
        nothing,
        5.0,
    )
    @test_throws IncompleteSamplingError sample_tumour(
        state, :random, config; rng=MersenneTwister(1), seed=UInt64(1),
    )
    result = sample_tumour(
        state,
        :random,
        config;
        rng=MersenneTwister(1),
        seed=UInt64(1),
        require_complete=false,
    )
    @test result.status == :sampling_incomplete
    @test length(result.samples) == 1
    @test result.reason !== nothing
end

@testset "grid and margin level requests" begin
    for level in 2:16
        nx2 = div(level, 2)
        ny2 = level - nx2
        @test grid_sample_count(Val(2), level) == (nx2 + 1) * (ny2 + 1)

        nx3 = div(level, 3)
        ny3 = div(level - nx3, 2)
        nz3 = level - nx3 - ny3
        @test grid_sample_count(Val(3), level) ==
              (nx3 + 1) * (ny3 + 1) * (nz3 + 1)
    end

    state = filled_state(Val(2), (80, 80))
    config = SamplingConfig{2}(
        [:grid, :margin],
        (6, 6),
        10,
        [2, 3, 4],
        0.90,
        20_000,
        nothing,
        5.0,
    )
    grid = sample_tumour(state, :grid, config; rng=MersenneTwister(2), seed=UInt64(2))
    margin = sample_tumour(state, :margin, config; rng=MersenneTwister(3), seed=UInt64(3))
    expected = sum(grid_sample_count(Val(2), level) for level in config.grid_line_counts)
    @test grid.requested == expected
    @test margin.requested == expected
    @test Set(getfield.(grid.samples, :level)) == Set(config.grid_line_counts)
    @test Set(getfield.(margin.samples, :level)) == Set(config.grid_line_counts)
end

@testset "pair records preserve true zero" begin
    regions = [CartesianIndices((1:2, 1:2)), CartesianIndices((5:6, 1:2))]
    samples = SampleRecord{2}[
        SampleRecord{2}(1, 2, (2, 2), regions[1], Set([1]), 0.0, 4, 1.0),
        SampleRecord{2}(2, 2, (6, 2), regions[2], Set([2]), 0.0, 4, 1.0),
    ]
    pairs = pair_records(samples, [2, 3])
    @test length(pairs) == 1
    @test pairs[1].ji == 0.0
    @test !pairs[1].empty_union
    @test pairs[1].distance == 4.0
end
