using Random
using SHA
using TOML

const WORKSPACE = normpath(joinpath(@__DIR__, "..", ".."))
const PROJECT = normpath(joinpath(@__DIR__, ".."))
const FIXTURE_SEED = UInt64(20260826)

function file_sha256(path::AbstractString)
    return uppercase(bytes2hex(sha256(read(path))))
end

function verify_baselines()
    checksum_file = joinpath(PROJECT, "test", "fixtures", "baseline-files.sha256")
    expected = Dict{String,String}()
    for line in eachline(checksum_file)
        isempty(strip(line)) && continue
        checksum, name = split(strip(line); limit=2)
        expected[strip(name)] = uppercase(checksum)
    end

    paths = Dict(
        "sampling.jl" => joinpath(PROJECT, "legacy", "sampling2d_legacy.jl"),
        "sampling3d.jl" => joinpath(WORKSPACE, "sampling3d.jl"),
        "sampling3d_core.jl" => joinpath(WORKSPACE, "sampling3d_core.jl"),
        "sampling3d_io.jl" => joinpath(WORKSPACE, "sampling3d_io.jl"),
        "run3d_batch.jl" => joinpath(WORKSPACE, "run3d_batch.jl"),
        "run3d_autopilot.ps1" => joinpath(WORKSPACE, "run3d_autopilot.ps1"),
        "sim3d_conditions.toml" => joinpath(WORKSPACE, "sim3d_conditions.toml"),
    )

    for (name, expected_hash) in expected
        path = paths[name]
        isfile(path) || error("Required baseline is missing: $path")
        actual_hash = file_sha256(path)
        actual_hash == expected_hash || error(
            "Baseline hash mismatch for $name: expected $expected_hash, got $actual_hash",
        )
    end
    return nothing
end

verify_baselines()

module Legacy2D
empty!(ARGS)
append!(ARGS, ["1", "5", "100", "10", "0.5", "10"])
include(joinpath(Main.PROJECT, "legacy", "sampling2d_legacy.jl"))
end

const LEGACY3D_OUTPUT = mktempdir()
ENV["SIM3D_OUTDIR"] = LEGACY3D_OUTPUT
ENV["SIM3D_SEED"] = string(FIXTURE_SEED)

module Legacy3D
empty!(ARGS)
append!(ARGS, ["1", "5", "100", "10", "0.0", "6"])
include(joinpath(Main.WORKSPACE, "sampling3d.jl"))
end

module Legacy3DCore
include(joinpath(Main.WORKSPACE, "sampling3d_core.jl"))
end

function weighted_ji(mutations_a, mutations_b, weights)
    intersection_ids = intersect(Set(mutations_a), Set(mutations_b))
    union_ids = union(Set(mutations_a), Set(mutations_b))
    isempty(union_ids) && return (missing, true)
    intersection_weight = sum(weights[collect(intersection_ids)]; init=0)
    union_weight = sum(weights[collect(union_ids)]; init=0)
    union_weight == 0 && return (missing, true)
    return (Float64(intersection_weight / union_weight), false)
end

function two_dimensional_fixture()
    tissue = ones(Int, 11, 11)
    tissue[6, 6] = 1
    tissue[9, 10] = 0

    Random.seed!(FIXTURE_SEED)
    coordinate, distance2, n_candidates =
        Legacy2D.find_nearest_empty_lattice_point(tissue, 6, 6, 5)
    if n_candidates > 1
        coordinate = collect(Legacy2D.choose_nearest_empty_lattice_point(
            tissue, 6, 6, 5, distance2,
        ))
    end

    Random.seed!(FIXTURE_SEED)
    push_path = Legacy2D.push_direction(6, 6, coordinate[1], coordinate[2])

    root = Legacy2D.Cell(UInt32(0))
    child = Legacy2D.Cell(root, UInt32(4))
    leaf = Legacy2D.Cell(child, UInt32(9))
    lineage_ids = Int.(Legacy2D.divition_ids(leaf))

    weights = [1, 2, 3, 4, 5]
    ji, empty_union = weighted_ji([1, 2, 3], [2, 3, 4], weights)
    empty_value, empty_flag = weighted_ji(Int[], Int[], weights)

    return Dict{String,Any}(
        "dimension" => 2,
        "seed" => string(FIXTURE_SEED),
        "nearest_distance2" => Int(distance2),
        "nearest_coordinate" => Int.(coordinate),
        "nearest_candidates" => n_candidates,
        "push_path" => [Int.(coordinate) for coordinate in push_path],
        "lineage_ids" => lineage_ids,
        "weighted_ji" => ji,
        "weighted_ji_empty_union" => empty_union,
        "empty_union_value" => ismissing(empty_value) ? "missing" : empty_value,
        "empty_union_ji" => empty_flag,
    )
end

function three_dimensional_fixture()
    tissue = ones(Int, 11, 11, 11)
    tissue[6, 6, 6] = 1
    tissue[9, 10, 6] = 0
    shells = Legacy3DCore.Sampling3DCore.build_euclidean_shells(5)

    nearest = Legacy3DCore.Sampling3DCore.choose_nearest_empty(
        tissue,
        (6, 6, 6),
        shells,
        Random.Xoshiro(FIXTURE_SEED),
    )
    coordinate = nearest.coordinate

    Random.seed!(FIXTURE_SEED)
    push_path = Legacy3D.push_direction(
        6, 6, 6, coordinate[1], coordinate[2], coordinate[3],
    )

    root = Legacy3D.Cell(UInt32(0))
    child = Legacy3D.Cell(root, UInt32(4))
    leaf = Legacy3D.Cell(child, UInt32(9))
    lineage_ids = Int.(Legacy3D.divition_ids(leaf))

    weights = [1, 2, 3, 4, 5]
    ji, empty_union = Legacy3DCore.Sampling3DCore.weighted_jaccard(
        Set([1, 2, 3]), Set([2, 3, 4]), weights,
    )
    empty_value, empty_flag = Legacy3DCore.Sampling3DCore.weighted_jaccard(
        Set{Int}(), Set{Int}(), weights,
    )

    return Dict{String,Any}(
        "dimension" => 3,
        "seed" => string(FIXTURE_SEED),
        "nearest_distance2" => nearest.distance2,
        "nearest_coordinate" => collect(coordinate),
        "nearest_candidates" => nearest.n_candidates,
        "push_path" => [Int.(coordinate) for coordinate in push_path],
        "lineage_ids" => lineage_ids,
        "weighted_ji" => ji,
        "weighted_ji_empty_union" => empty_union,
        "empty_union_value" => ismissing(empty_value) ? "missing" : empty_value,
        "empty_union_ji" => empty_flag,
    )
end

function write_fixture(path::AbstractString, values)
    mkpath(dirname(path))
    open(path, "w") do io
        TOML.print(io, values; sorted=true)
    end
    println("$(file_sha256(path))  $(relpath(path, PROJECT))")
end

canonical_integer_hash(values) =
    uppercase(bytes2hex(sha256(codeunits(join(vec(values), ",")))))

function legacy_growth_snapshot_2d(end_population::Int)
    Random.seed!(UInt32(FIXTURE_SEED))
    side = 20
    lattice = zeros(Int, side, side)
    center = div(side, 2) + 1
    lattice[center, center] = 1
    mutant_ids = Set([])
    mutant_count = 0
    primary_count = 1
    event_count = 0
    cell_x, cell_y = center, center
    lineages = Any[Legacy2D.Cell(UInt32(0))]
    division_count = 1
    introduced = 0

    while mutant_count + primary_count < end_population
        event_count += 1
        if maximum(abs.([cell_x, cell_y] .- center)) > div(side, 2) - 3
            lattice, side = Legacy2D.update_wx(lattice, side)
            center = div(side, 2) + 1
        end
        event, genotype = Legacy2D.reaction(mutant_count, primary_count)
        cell_x, cell_y = Legacy2D.random_choose_cell(lattice, genotype, mutant_ids)
        if event == :divide
            empty_cell, distance2, n_candidates =
                Legacy2D.find_nearest_empty_lattice_point(
                    lattice, cell_x, cell_y, Legacy2D.PUSH_RATE,
                )
            empty_cell[1] == -1 && continue
            empty_x, empty_y = empty_cell
            if n_candidates > 1
                empty_x, empty_y = Legacy2D.choose_nearest_empty_lattice_point(
                    lattice,
                    cell_x,
                    cell_y,
                    Legacy2D.PUSH_RATE,
                    distance2,
                )
            end
            path = Legacy2D.push_direction(cell_x, cell_y, empty_x, empty_y)
            Legacy2D.move_cells_along_path(lattice, path)

            if mutant_count + primary_count >= Legacy2D.DRIVER_INTRODUCTION_SIZE &&
               genotype == 2 && introduced == 0
                genotype = 1
                introduced = 1
            end
            if lattice[cell_x, cell_y] in mutant_ids
                push!(mutant_ids, division_count + 1)
            end

            first_child = Legacy2D.Cell(
                lineages[lattice[cell_x, cell_y]],
                UInt32(division_count + 1),
            )
            second_child = Legacy2D.Cell(
                lineages[lattice[cell_x, cell_y]],
                UInt32(division_count + 2),
            )
            push!(lineages, first_child)
            push!(lineages, second_child)
            division_count += 1
            lattice[cell_x, cell_y] = division_count
            division_count += 1
            mutant_count, primary_count = Legacy2D.new_cell(
                lattice,
                path,
                mutant_count,
                primary_count,
                genotype,
                division_count,
                mutant_ids,
            )
        else
            if genotype < 2
                mutant_count -= 1
                delete!(mutant_ids, lattice[cell_x, cell_y])
            else
                primary_count -= 1
            end
            lattice[cell_x, cell_y] = 0
        end
        mutant_count + primary_count == 0 && break
    end

    living = mutant_count + primary_count
    fraction = living == 0 ? missing : mutant_count / living
    status = living == 0 ? :extinct :
             Legacy2D.should_retain_outcome(fraction, Legacy2D.FITNESS) ?
             :complete : :rejected_fraction
    return Dict{String,Any}(
        "dimension" => 2,
        "seed" => string(FIXTURE_SEED),
        "end_population" => end_population,
        "push_radius" => Legacy2D.PUSH_RATE,
        "mt_fitness" => Legacy2D.FITNESS,
        "primary_count" => primary_count,
        "mutant_count" => mutant_count,
        "population" => living,
        "division_count" => division_count,
        "event_count" => event_count,
        "occupied_count" => count(!iszero, lattice),
        "realized_fmut" => ismissing(fraction) ? "missing" : fraction,
        "status" => string(status),
        "lattice_sha256" => canonical_integer_hash(lattice),
        "mutant_ids_sha256" => canonical_integer_hash(sort!(Int.(collect(mutant_ids)))),
    )
end

function legacy_growth_snapshot_3d(end_population::Int)
    Random.seed!(UInt32(FIXTURE_SEED))
    side = 20
    lattice = zeros(Int, side, side, side)
    center = div(side, 2) + 1
    lattice[center, center, center] = 1
    mutant_ids = Set([])
    mutant_count = 0
    primary_count = 1
    event_count = 0
    cell_x, cell_y, cell_z = center, center, center
    lineages = Any[Legacy3D.Cell(UInt32(0))]
    division_count = 1
    introduced = false

    while mutant_count + primary_count < end_population
        event_count += 1
        if maximum(abs.([cell_x, cell_y, cell_z] .- center)) > div(side, 2) - 3
            lattice, side = Legacy3D.update_wx(lattice, side)
            center = div(side, 2) + 1
        end
        event, genotype = Legacy3D.reaction(mutant_count, primary_count)
        cell_x, cell_y, cell_z =
            Legacy3D.random_choose_cell(lattice, genotype, mutant_ids)
        if event == :divide
            nearest = Legacy3D.choose_nearest_empty(
                lattice,
                (cell_x, cell_y, cell_z),
                Legacy3D.PUSH_SHELLS,
                Random.default_rng(),
            )
            nearest.coordinate === nothing && continue
            empty_x, empty_y, empty_z = nearest.coordinate
            path = Legacy3D.push_direction(
                cell_x,
                cell_y,
                cell_z,
                empty_x,
                empty_y,
                empty_z,
            )
            Legacy3D.move_cells_along_path(lattice, path)

            if Legacy3D.should_introduce_mutant(
                mutant_count + primary_count,
                Legacy3D.N1,
                genotype == 2,
                introduced,
            )
                genotype = 1
                introduced = true
            end
            if lattice[cell_x, cell_y, cell_z] in mutant_ids
                push!(mutant_ids, division_count + 1)
            end

            first_child = Legacy3D.Cell(
                lineages[lattice[cell_x, cell_y, cell_z]],
                UInt32(division_count + 1),
            )
            second_child = Legacy3D.Cell(
                lineages[lattice[cell_x, cell_y, cell_z]],
                UInt32(division_count + 2),
            )
            push!(lineages, first_child)
            push!(lineages, second_child)
            division_count += 1
            lattice[cell_x, cell_y, cell_z] = division_count
            division_count += 1
            mutant_count, primary_count = Legacy3D.new_cell(
                lattice,
                path,
                mutant_count,
                primary_count,
                genotype,
                division_count,
                mutant_ids,
            )
        else
            if genotype < 2
                mutant_count -= 1
                delete!(mutant_ids, lattice[cell_x, cell_y, cell_z])
            else
                primary_count -= 1
            end
            lattice[cell_x, cell_y, cell_z] = 0
        end
        mutant_count + primary_count == 0 && break
    end

    living = mutant_count + primary_count
    fraction = living == 0 ? missing : mutant_count / living
    status = living == 0 ? :extinct : :complete
    return Dict{String,Any}(
        "dimension" => 3,
        "seed" => string(FIXTURE_SEED),
        "end_population" => end_population,
        "push_radius" => Legacy3D.PUSH_RATE,
        "mt_fitness" => Legacy3D.FITNESS,
        "primary_count" => primary_count,
        "mutant_count" => mutant_count,
        "population" => living,
        "division_count" => division_count,
        "event_count" => event_count,
        "occupied_count" => count(!iszero, lattice),
        "realized_fmut" => ismissing(fraction) ? "missing" : fraction,
        "status" => string(status),
        "lattice_sha256" => canonical_integer_hash(lattice),
        "mutant_ids_sha256" => canonical_integer_hash(sort!(Int.(collect(mutant_ids)))),
    )
end

write_fixture(
    joinpath(PROJECT, "test", "fixtures", "legacy_2d", "core.toml"),
    two_dimensional_fixture(),
)
write_fixture(
    joinpath(PROJECT, "test", "fixtures", "legacy_3d", "core.toml"),
    three_dimensional_fixture(),
)
write_fixture(
    joinpath(PROJECT, "test", "fixtures", "legacy_2d", "simulation.toml"),
    legacy_growth_snapshot_2d(400),
)
write_fixture(
    joinpath(PROJECT, "test", "fixtures", "legacy_3d", "simulation.toml"),
    legacy_growth_snapshot_3d(400),
)
