using Test
using Random
using SpatialTumorGrowth

if !isdefined(@__MODULE__, :filled_state)
    include("helpers.jl")
end

function sampling_counts_config(
    ::Val{D};
    shape::NTuple{D,Int}=ntuple(_ -> 2, D),
    methods=[:random, :grid, :margin],
    random_count::Int=12,
    levels=[2, 3, 4],
    occupancy::Float64=1.0,
    max_attempts::Int=20_000,
) where {D}
    return SamplingConfig{D}(
        collect(methods), shape, random_count, collect(levels), occupancy,
        max_attempts, nothing, 5.0,
    )
end

sampling_counts_region_key(region::CartesianIndices) =
    Tuple((first(axis), last(axis)) for axis in region.indices)

function sampling_counts_check_geometry(result, state::TumourState{D}, config, counts) where {D}
    @test result.status === :complete
    @test result.reason === nothing
    @test result.requested == sum(values(counts))
    @test length(result.samples) == result.requested
    @test getfield.(result.samples, :id) == collect(1:result.requested)
    @test Set(getfield.(result.samples, :level)) == Set(keys(counts))
    @test length(result.pairs) == sum(q * (q - 1) ÷ 2 for q in values(counts))
    for (level, expected) in counts
        samples = filter(sample -> sample.level == level, result.samples)
        @test length(samples) == expected
        @test length(unique(sampling_counts_region_key(sample.indices) for sample in samples)) == expected
        @test all(
            Tuple(length(axis) for axis in sample.indices.indices) == config.sample_shape
            for sample in samples
        )
        @test all(
            all(1 <= first(sample.indices.indices[d]) <=
                last(sample.indices.indices[d]) <= size(state.lattice, d) for d in 1:D)
            for sample in samples
        )
        @test all(
            sample.occupancy ==
            count(index -> !iszero(state.lattice[index]), sample.indices) / length(sample.indices)
            for sample in samples
        )
        @test all(sample.occupancy >= config.minimum_occupancy for sample in samples)
        @test all(
            !regions_overlap(samples[i].indices, samples[j].indices)
            for i in eachindex(samples) for j in (i + 1):length(samples)
        )
        @test count(pair -> pair.level == level, result.pairs) == expected * (expected - 1) ÷ 2
    end
    @test all(
        pair.level == result.samples[pair.sample_i].level == result.samples[pair.sample_j].level
        for pair in result.pairs
    )
end

# Compatibility oracle for the original successful placement paths. In
# particular this deliberately does not call the new whole-level recovery.
function sampling_counts_old_placements(state::TumourState{D}, method, config, rng) where {D}
    bounding_box = SpatialTumorGrowth.occupied_bounding_box(state.lattice)
    dimensions = size(state.lattice)
    output = NamedTuple[]
    if method === :random
        accepted = CartesianIndices{D}[]
        upper = ntuple(d -> bounding_box.upper[d] - config.sample_shape[d] + 1, D)
        attempts = 0
        while length(accepted) < config.random_sample_count && attempts < config.max_attempts
            attempts += 1
            start = ntuple(d -> rand(rng, bounding_box.lower[d]:upper[d]), D)
            region = SpatialTumorGrowth.region_from_start(start, config.sample_shape, dimensions)
            SpatialTumorGrowth.valid_region(
                state.lattice, region, accepted, config.minimum_occupancy,
            ) || continue
            push!(accepted, region)
        end
        append!(output, [(level=0, indices=region) for region in accepted])
        return output
    end

    fallbacks = SpatialTumorGrowth.tiling_regions(bounding_box, config.sample_shape, dimensions)
    for level in config.grid_line_counts
        targets = if method === :grid
            counts = SpatialTumorGrowth.grid_axis_counts(Val(D), level)
            axes = ntuple(
                d -> SpatialTumorGrowth.axis_centers(
                    bounding_box.lower[d], bounding_box.upper[d], config.sample_shape[d], counts[d],
                ),
                D,
            )
            vec(collect(Iterators.product(axes...)))
        else
            SpatialTumorGrowth.margin_targets(
                Val(D), bounding_box, config.sample_shape,
                grid_sample_count(Val(D), level), 2π * rand(rng),
            )
        end
        accepted = CartesianIndices{D}[]
        for target in targets
            region, _ = SpatialTumorGrowth.place_near_target(
                state.lattice, Tuple(target), config.sample_shape, dimensions,
                accepted, config.minimum_occupancy, fallbacks,
            )
            region === nothing || push!(accepted, region)
        end
        append!(output, [(level=level, indices=region) for region in accepted])
    end
    return output
end

@testset "exact per-level sampling counts and geometry" begin
    for (dimension, side, levels, expected) in (
        (2, 40, [11, 16], Dict(11 => 42, 16 => 81)),
        (3, 20, [3, 6, 10], Dict(3 => 8, 6 => 27, 10 => 80)),
    )
        state = filled_state(Val(dimension), ntuple(_ -> side, dimension))
        before = copy(state.lattice)
        config = sampling_counts_config(Val(dimension); levels=levels)
        for method in (:grid, :margin)
            result = sample_tumour(
                state, method, config;
                rng=MersenneTwister(100 + dimension), seed=UInt64(100 + dimension),
            )
            sampling_counts_check_geometry(result, state, config, expected)
            @test state.lattice == before
        end
    end
end

@testset "complete original paths preserve coordinates and RNG streams" begin
    for dimension in (2, 3)
        state = filled_state(Val(dimension), ntuple(_ -> 40, dimension))
        config = sampling_counts_config(Val(dimension); levels=[2, 3, 4])
        for method in (:random, :grid, :margin)
            reference_rng = MersenneTwister(400 + dimension)
            actual_rng = MersenneTwister(400 + dimension)
            reference = sampling_counts_old_placements(state, method, config, reference_rng)
            expected_count = method === :random ? config.random_sample_count :
                             sum(grid_sample_count(Val(dimension), level) for level in config.grid_line_counts)
            @test length(reference) == expected_count # Fixture must not need recovery.
            actual = sample_tumour(
                state, method, config; rng=actual_rng, seed=UInt64(400 + dimension),
            )
            @test [(sample.level, sampling_counts_region_key(sample.indices)) for sample in actual.samples] ==
                  [(item.level, sampling_counts_region_key(item.indices)) for item in reference]
            @test getfield.(actual.samples, :center) ==
                  [SpatialTumorGrowth.region_center(item.indices) for item in reference]
            @test rand(actual_rng, UInt64, 8) == rand(reference_rng, UInt64, 8)
        end
    end
end

@testset "publication-width blocks reach Q42 and Q81 in a rounded tumour" begin
    state = filled_state(Val(2), (380, 380))
    center = (190, 190)
    for index in CartesianIndices(state.lattice)
        state.lattice[index] = sum((index[d] - center[d])^2 for d in 1:2) <= 180^2 ? 1 : 0
    end
    state.primary_count = count(!iszero, state.lattice)
    config = sampling_counts_config(
        Val(2); shape=(10, 10), levels=[11, 16], occupancy=0.90,
    )
    for method in (:grid, :margin)
        result = sample_tumour(
            state, method, config; rng=MersenneTwister(42), seed=UInt64(42),
        )
        sampling_counts_check_geometry(result, state, config, Dict(11 => 42, 16 => 81))
    end
end

function sampling_counts_offset_state(::Val{D}) where {D}
    state = filled_state(Val(D), ntuple(_ -> 6, D))
    state.lattice .= 0
    for index in CartesianIndices(ntuple(_ -> 2:5, D))
        state.lattice[index] = 1
    end
    state.lattice[CartesianIndex(ntuple(_ -> 1, D))] = 1
    state.primary_count = count(!iszero, state.lattice)
    return state
end

@testset "misaligned occupied blocks recover through a shifted tiling" begin
    for dimension in (2, 3)
        state = sampling_counts_offset_state(Val(dimension))
        before = copy(state.lattice)
        requested = 2^dimension
        config = sampling_counts_config(
            Val(dimension); levels=[dimension], random_count=requested, max_attempts=1,
        )
        box = SpatialTumorGrowth.occupied_bounding_box(state.lattice)
        initial_tiling = SpatialTumorGrowth.tiling_regions(box, config.sample_shape, size(state.lattice))
        @test count(region -> SpatialTumorGrowth.region_occupancy(state.lattice, region) == 1.0,
                    initial_tiling) == 1
        for method in (:random, :grid, :margin)
            result = sample_tumour(
                state, method, config;
                rng=MersenneTwister(50 + dimension), seed=UInt64(50 + dimension),
            )
            counts = Dict((method === :random ? 0 : dimension) => requested)
            sampling_counts_check_geometry(result, state, config, counts)
            @test all(
                all(first(axis) >= 2 && last(axis) <= 5 for axis in sample.indices.indices)
                for sample in result.samples
            )
            @test state.lattice == before
        end
    end
end

@testset "margin recovery replaces a blocking central placement atomically" begin
    state = filled_state(Val(2), (10, 10))
    config = sampling_counts_config(Val(2); shape=(5, 5), levels=[2])
    old_rng = MersenneTwister(21)
    new_rng = MersenneTwister(21)
    partial = sampling_counts_old_placements(state, :margin, config, old_rng)
    @test length(partial) == 1
    @test sampling_counts_region_key(only(partial).indices) == ((5, 9), (5, 9))
    result = sample_tumour(state, :margin, config; rng=new_rng, seed=UInt64(21))
    sampling_counts_check_geometry(result, state, config, Dict(2 => 4))
    @test all(sample.indices != only(partial).indices for sample in result.samples)
    @test rand(new_rng, UInt64, 8) == rand(old_rng, UInt64, 8)
end

@testset "overlap is reset between distinct sampling levels" begin
    state = filled_state(Val(2), (4, 4))
    config = sampling_counts_config(Val(2); levels=[1, 2])
    for method in (:grid, :margin)
        result = sample_tumour(state, method, config; rng=MersenneTwister(23), seed=UInt64(23))
        sampling_counts_check_geometry(result, state, config, Dict(1 => 2, 2 => 4))
        # Six samples cannot be globally disjoint in this four-block lattice.
        @test any(
            a.level != b.level && regions_overlap(a.indices, b.indices)
            for a in result.samples for b in result.samples
        )
    end
end

@testset "insufficient capacity throws unless partial diagnostics are explicit" begin
    for dimension in (2, 3)
        state = filled_state(Val(dimension), ntuple(_ -> 4, dimension))
        before = copy(state.lattice)
        config = sampling_counts_config(
            Val(dimension); shape=ntuple(_ -> 4, dimension), levels=[1],
            random_count=2, max_attempts=2,
        )
        for method in (:random, :grid, :margin)
            failure = try
                sample_tumour(state, method, config; rng=MersenneTwister(7), seed=UInt64(7))
                nothing
            catch exception
                exception
            end
            @test failure isa IncompleteSamplingError
            if failure isa IncompleteSamplingError
                @test failure.method === method
                @test failure.requested == 2
                @test failure.placed == 1
                @test !isempty(failure.reason)
                @test occursin("2", sprint(showerror, failure))
            end
            partial = sample_tumour(
                state, method, config; rng=MersenneTwister(7), seed=UInt64(7),
                require_complete=false,
            )
            @test partial.status === :sampling_incomplete
            @test partial.requested == 2
            @test length(partial.samples) == 1
            @test isempty(partial.pairs)
            @test partial.reason !== nothing
            @test only(partial.samples).occupancy == 1.0
            @test state.lattice == before
        end
    end
end

@testset "occupancy threshold is inclusive and never relaxed" begin
    config = sampling_counts_config(
        Val(2); methods=[:random], shape=(10, 10), random_count=1,
        levels=[1], occupancy=0.90, max_attempts=1,
    )
    holes = collect(CartesianIndices((4:6, 4:7)))
    for (missing_cells, accepted) in ((10, true), (11, false))
        state = filled_state(Val(2), (10, 10))
        for index in Iterators.take(holes, missing_cells)
            state.lattice[index] = 0
        end
        state.primary_count = count(!iszero, state.lattice)
        if accepted
            result = sample_tumour(state, :random, config; rng=MersenneTwister(8), seed=UInt64(8))
            sampling_counts_check_geometry(result, state, config, Dict(0 => 1))
            @test only(result.samples).occupied == 90
            @test only(result.samples).occupancy == 0.90
        else
            @test_throws IncompleteSamplingError sample_tumour(
                state, :random, config; rng=MersenneTwister(8), seed=UInt64(8),
            )
            partial = sample_tumour(
                state, :random, config; rng=MersenneTwister(8), seed=UInt64(8),
                require_complete=false,
            )
            @test isempty(partial.samples)
            @test partial.status === :sampling_incomplete
        end
    end
end

@testset "empty and oversized sample requests fail explicitly" begin
    empty_state = filled_state(Val(2), (4, 4))
    empty_state.lattice .= 0
    empty_state.primary_count = 0
    for (state, shape) in ((empty_state, (2, 2)), (filled_state(Val(2), (4, 4)), (5, 5)))
        config = sampling_counts_config(Val(2); shape=shape, levels=[1], random_count=1, max_attempts=1)
        for method in (:random, :grid, :margin)
            @test_throws IncompleteSamplingError sample_tumour(
                state, method, config; rng=MersenneTwister(9), seed=UInt64(9),
            )
            partial = sample_tumour(
                state, method, config; rng=MersenneTwister(9), seed=UInt64(9),
                require_complete=false,
            )
            @test partial.status === :sampling_incomplete
            @test isempty(partial.samples)
            @test partial.reason !== nothing
        end
    end
end

@testset "duplicate sampling levels are rejected" begin
    for dimension in (2, 3)
        @test_throws ArgumentError sampling_counts_config(Val(dimension); levels=[2, 2])
    end
end

@testset "correct total cannot conceal incorrect per-level counts" begin
    config = sampling_counts_config(Val(2); methods=[:grid], levels=[1, 2])
    regions = [(level=level, indices=CartesianIndices((1:2, 1:2)))
               for level in (1, 1, 1, 2, 2, 2)]
    placement = (regions=regions, requested=6, complete=true, reason=nothing)
    @test length(regions) == placement.requested
    @test_throws IncompleteSamplingError SpatialTumorGrowth.require_complete_placement(
        placement, :grid, config,
    )
end

@testset "partial diagnostics cannot create or overwrite published results" begin
    state = filled_state(Val(2), (4, 4))
    config = sampling_counts_config(
        Val(2); shape=(4, 4), levels=[1], random_count=2, max_attempts=1,
    )
    partial = sample_tumour(
        state, :random, config; rng=MersenneTwister(31), seed=UInt64(31),
        require_complete=false,
    )
    base = synthetic_run_result_with_zero_ji()
    result = RunResult{2}(
        base.tumour_id, base.simulation,
        Dict{Symbol,SamplingResult{2}}(:random => partial), base.config,
    )
    mktempdir() do sandbox
        root = joinpath(sandbox, "must-not-be-created")
        output = OutputConfig(root, true, true, true, false, false)
        @test_throws IncompleteSamplingError save_results(result, output)
        @test !ispath(root)

        existing_root = joinpath(sandbox, "existing")
        overwrite = OutputConfig(existing_root, true, true, true, false, true)
        destination = condition_tumour_dir(result, overwrite)
        mkpath(destination)
        sentinel = joinpath(destination, "preserve.txt")
        write(sentinel, "existing result must survive")
        @test_throws IncompleteSamplingError save_results(result, overwrite)
        @test isfile(sentinel)
        @test read(sentinel, String) == "existing result must survive"
        @test readdir(destination) == ["preserve.txt"]
    end
end
