using Random
using TOML

@testset "3D nearest empty search" begin
    for p in (1, 5, 10, 50)
        side = 2p + 5
        origin = (p + 3, p + 3, p + 3)
        tissue = fill(1, side, side, side)
        tissue[origin[1] + p, origin[2], origin[3]] = 0
        expected = reference_nearest_candidates(tissue, origin, p)
        actual = nearest_empty_candidates(
            tissue,
            origin,
            build_euclidean_shells(Val(3), p),
        )
        @test Set(actual.candidates) == Set(expected.candidates)
        @test actual.distance2 == expected.distance2
    end

    boundary = fill(1, 5, 5, 5)
    boundary[1, 1, 2] = 0
    boundary_result = nearest_empty_candidates(
        boundary,
        (1, 1, 1),
        build_euclidean_shells(Val(3), 1),
    )
    @test boundary_result.candidates == [(1, 1, 2)]

    full = fill(1, 5, 5, 5)
    no_space = nearest_empty_candidates(full, (3, 3, 3), build_euclidean_shells(Val(3), 2))
    @test no_space.distance2 === nothing
    @test isempty(no_space.candidates)

    singleton = fill(1, 5, 5, 5)
    singleton[4, 3, 3] = 0
    a = MersenneTwister(1234)
    b = MersenneTwister(1234)
    @test choose_nearest_empty(
        singleton,
        (3, 3, 3),
        build_euclidean_shells(Val(3), 1),
        a,
    ).coordinate == (4, 3, 3)
    @test rand(a, UInt64) == rand(b, UInt64)
end

@testset "3D p=50 tie order" begin
    p = 50
    side = 2p + 5
    origin = (p + 3, p + 3, p + 3)
    tissue = fill(1, side, side, side)
    offsets = [(0, 0, -50), (0, 0, 50), (30, 40, 0)]
    for offset in offsets
        coordinate = ntuple(index -> origin[index] + offset[index], 3)
        tissue[coordinate...] = 0
    end
    actual = nearest_empty_candidates(
        tissue,
        origin,
        build_euclidean_shells(Val(3), p),
    )
    expected_coordinates = [
        ntuple(index -> origin[index] + offset[index], 3) for offset in offsets
    ]
    @test actual.distance2 == 2500
    @test actual.candidates == expected_coordinates
    @test Set(actual.candidates) == Set(expected_coordinates)
end

@testset "3D fixture path and movement" begin
    fixture = TOML.parsefile(joinpath(@__DIR__, "fixtures", "legacy_3d", "core.toml"))
    tissue = ones(Int, 11, 11, 11)
    tissue[9, 10, 6] = 0
    nearest = nearest_empty_candidates(
        tissue,
        (6, 6, 6),
        build_euclidean_shells(Val(3), 5),
    )
    @test nearest.distance2 == fixture["nearest_distance2"]
    @test collect(only(nearest.candidates)) == fixture["nearest_coordinate"]

    Random.seed!(UInt64(20260826))
    path = build_push_path((6, 6, 6), (9, 10, 6), Random.default_rng())
    @test [collect(coordinate) for coordinate in path] == fixture["push_path"]

    movement = zeros(Int, 5, 5, 5)
    movement[3, 3, 3] = 1
    movement[3, 3, 4] = 2
    movement_path = [(3, 3, 4), (3, 3, 5)]
    move_cells_along_path!(movement, movement_path)
    @test movement[3, 3, 5] == 2
    @test movement_path == [(3, 3, 5), (3, 3, 4)]

    old = reshape(collect(1:64), 4, 4, 4)
    expanded, side = expand_lattice(old)
    @test side == 5
    @test expanded[1:4, 1:4, 1:4] == old
end

@testset "3D randomized nearest-site equivalence" begin
    rng = MersenneTwister(20260826)
    for p in (1, 5, 10)
        for _ in 1:5
            side = 2p + 5
            tissue = Int.(rand(rng, side, side, side) .> 0.08)
            origin = (p + 3, p + 3, p + 3)
            tissue[origin...] = 1
            expected = reference_nearest_candidates(tissue, origin, p)
            actual = nearest_empty_candidates(
                tissue,
                origin,
                build_euclidean_shells(Val(3), p),
            )
            @test actual.distance2 == expected.distance2
            @test Set(actual.candidates) == Set(expected.candidates)
        end
    end
end
