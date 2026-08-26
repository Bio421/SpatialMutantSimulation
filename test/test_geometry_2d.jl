using Random
using TOML

function reference_nearest_candidates(
    tissue::AbstractArray{<:Integer,D},
    origin::NTuple{D,Int},
    p::Int,
) where {D}
    candidates = Tuple{Int,NTuple{D,Int}}[]
    ranges = ntuple(_ -> -p:p, D)
    for offset in Iterators.product(ranges...)
        distance2 = sum(abs2, offset)
        (distance2 == 0 || distance2 > p^2) && continue
        coordinate = ntuple(index -> origin[index] + offset[index], D)
        checkbounds(Bool, tissue, coordinate...) || continue
        tissue[coordinate...] == 0 || continue
        push!(candidates, (distance2, coordinate))
    end
    isempty(candidates) && return (distance2=nothing, candidates=NTuple{D,Int}[])
    best = minimum(first, candidates)
    return (
        distance2=best,
        candidates=[coordinate for (distance, coordinate) in candidates if distance == best],
    )
end

@testset "2D nearest empty search" begin
    for p in (1, 5, 10, 50)
        side = 2p + 5
        origin = (p + 3, p + 3)
        tissue = fill(1, side, side)
        tissue[origin[1] + p, origin[2]] = 0
        expected = reference_nearest_candidates(tissue, origin, p)
        actual = nearest_empty_candidates(
            tissue,
            origin,
            build_euclidean_shells(Val(2), p),
        )
        @test Set(actual.candidates) == Set(expected.candidates)
        @test actual.distance2 == expected.distance2
    end

    boundary = fill(1, 5, 5)
    boundary[1, 2] = 0
    boundary_result = nearest_empty_candidates(
        boundary,
        (1, 1),
        build_euclidean_shells(Val(2), 1),
    )
    @test boundary_result.candidates == [(1, 2)]

    full = fill(1, 5, 5)
    no_space = nearest_empty_candidates(full, (3, 3), build_euclidean_shells(Val(2), 2))
    @test no_space.distance2 === nothing
    @test isempty(no_space.candidates)

    singleton = fill(1, 5, 5)
    singleton[4, 3] = 0
    a = MersenneTwister(1234)
    b = MersenneTwister(1234)
    @test choose_nearest_empty(
        singleton,
        (3, 3),
        build_euclidean_shells(Val(2), 1),
        a,
    ).coordinate == (4, 3)
    @test rand(a, UInt64) == rand(b, UInt64)
end

@testset "2D fixture path and movement" begin
    fixture = TOML.parsefile(joinpath(@__DIR__, "fixtures", "legacy_2d", "core.toml"))
    tissue = ones(Int, 11, 11)
    tissue[9, 10] = 0
    nearest = nearest_empty_candidates(
        tissue,
        (6, 6),
        build_euclidean_shells(Val(2), 5),
    )
    @test nearest.distance2 == fixture["nearest_distance2"]
    @test collect(only(nearest.candidates)) == fixture["nearest_coordinate"]

    Random.seed!(UInt64(20260826))
    path = build_push_path((6, 6), (9, 10), Random.default_rng())
    @test [collect(coordinate) for coordinate in path] == fixture["push_path"]

    movement = zeros(Int, 5, 5)
    movement[3, 3] = 1
    movement[3, 4] = 2
    movement_path = [(3, 4), (3, 5)]
    move_cells_along_path!(movement, movement_path)
    @test movement[3, 5] == 2
    @test movement_path == [(3, 5), (3, 4)]

    old = reshape(collect(1:16), 4, 4)
    expanded, side = expand_lattice(old)
    @test side == 5
    @test expanded[1:4, 1:4] == old
end

@testset "2D randomized nearest-site equivalence" begin
    rng = MersenneTwister(20260826)
    for p in (1, 5, 10)
        for _ in 1:5
            side = 2p + 5
            tissue = Int.(rand(rng, side, side) .> 0.15)
            origin = (p + 3, p + 3)
            tissue[origin...] = 1
            expected = reference_nearest_candidates(tissue, origin, p)
            actual = nearest_empty_candidates(
                tissue,
                origin,
                build_euclidean_shells(Val(2), p),
            )
            @test actual.distance2 == expected.distance2
            @test Set(actual.candidates) == Set(expected.candidates)
        end
    end
end
