using Random
using SpatialTumorGrowth
using SHA

state_hash(values) = bytes2hex(sha256(codeunits(join(vec(values), ","))))

module TraceLegacy2D
empty!(ARGS)
append!(ARGS, ["1", "5", "100", "10", "0.5", "10"])
include(joinpath(@__DIR__, "..", "legacy", "sampling2d_legacy.jl"))
end

function legacy_trace(limit::Int)
    Random.seed!(UInt32(20260826))
    side = 20
    lattice = zeros(Int, side, side)
    center = 11
    lattice[center, center] = 1
    mutant_ids = Set([])
    mutant_count, primary_count = 0, 1
    previous = (center, center)
    lineages = Any[TraceLegacy2D.Cell(UInt32(0))]
    division_count = 1
    introduced = 0
    trace = Any[]

    for event_count in 1:limit
        if maximum(abs.([previous...] .- center)) > div(side, 2) - 3
            lattice, side = TraceLegacy2D.update_wx(lattice, side)
            center = div(side, 2) + 1
        end
        start_hash = state_hash(lattice)
        event, genotype = TraceLegacy2D.reaction(mutant_count, primary_count)
        coordinate = TraceLegacy2D.random_choose_cell(lattice, genotype, mutant_ids)
        previous = coordinate
        nearest_coordinate = nothing
        stored_path = Tuple{Int,Int}[]
        succeeded = true
        if event == :divide
            empty_cell, distance2, n_candidates =
                TraceLegacy2D.find_nearest_empty_lattice_point(
                    lattice, coordinate[1], coordinate[2], TraceLegacy2D.PUSH_RATE,
                )
            if empty_cell[1] == -1
                succeeded = false
            else
                nearest_coordinate = Tuple(empty_cell)
                if n_candidates > 1
                    nearest_coordinate = TraceLegacy2D.choose_nearest_empty_lattice_point(
                        lattice,
                        coordinate[1],
                        coordinate[2],
                        TraceLegacy2D.PUSH_RATE,
                        distance2,
                    )
                end
                path = TraceLegacy2D.push_direction(
                    coordinate[1], coordinate[2], nearest_coordinate...,
                )
                stored_path = Tuple.(copy(path))
                TraceLegacy2D.move_cells_along_path(lattice, path)
                if mutant_count + primary_count >= TraceLegacy2D.DRIVER_INTRODUCTION_SIZE &&
                   genotype == 2 && introduced == 0
                    genotype = 1
                    introduced = 1
                end
                if lattice[coordinate...] in mutant_ids
                    push!(mutant_ids, division_count + 1)
                end
                push!(lineages, TraceLegacy2D.Cell(
                    lineages[lattice[coordinate...]], UInt32(division_count + 1),
                ))
                push!(lineages, TraceLegacy2D.Cell(
                    lineages[lattice[coordinate...]], UInt32(division_count + 2),
                ))
                division_count += 1
                lattice[coordinate...] = division_count
                division_count += 1
                mutant_count, primary_count = TraceLegacy2D.new_cell(
                    lattice,
                    path,
                    mutant_count,
                    primary_count,
                    genotype,
                    division_count,
                    mutant_ids,
                )
            end
        else
            if genotype < 2
                mutant_count -= 1
                delete!(mutant_ids, lattice[coordinate...])
            else
                primary_count -= 1
            end
            lattice[coordinate...] = 0
        end
        push!(trace, (
            event=event,
            genotype=genotype == 1 ? :mutant : :wildtype,
            coordinate=coordinate,
            nearest=nearest_coordinate,
            path=stored_path,
            succeeded=succeeded,
            population=mutant_count + primary_count,
            mutants=mutant_count,
            divisions=division_count,
            start_hash=start_hash,
        ))
    end
    return trace
end

function package_trace(limit::Int)
    Random.seed!(UInt32(20260826))
    config = SimulationConfig{2}(
        400, 1.0, 0.2, 5, 100, 10.0, 0.5, 0.7, 0.02,
        :final, 0.33, 20, 100_000,
    )
    rng = Random.default_rng()
    state = initialize_tumour(config)
    shells = build_euclidean_shells(Val(2), 5)
    introduced = false
    trace = Any[]
    for _ in 1:limit
        start_hash = state_hash(state.lattice)
        event, genotype = choose_event(
            state.mutant_count, state.primary_count, config, rng,
        )
        coordinate = select_live_cell(state, genotype, rng)
        nearest_coordinate = nothing
        stored_path = Tuple{Int,Int}[]
        succeeded = true
        if event == :divide
            nearest = choose_nearest_empty(state.lattice, coordinate, shells, rng)
            nearest_coordinate = nearest.coordinate
            if nearest_coordinate === nothing
                succeeded = false
            else
                stored_path = build_push_path(coordinate, nearest_coordinate, rng)
                birth_coordinate = first(stored_path)
                path = copy(stored_path)
                move_cells_along_path!(state.lattice, path)
                parent_id = state.lattice[coordinate...]
                first_child_id = state.division_count + 1
                second_child_id = state.division_count + 2
                push!(state.cell_lineages, child_lineage(
                    state.cell_lineages[parent_id], UInt32(first_child_id),
                ))
                push!(state.cell_lineages, child_lineage(
                    state.cell_lineages[parent_id], UInt32(second_child_id),
                ))
                parent_is_mutant = parent_id in state.mutant_ids
                introduce_now = should_introduce_mutant(
                    population(state), 100, genotype == :wildtype, introduced,
                )
                state.lattice[coordinate...] = first_child_id
                state.lattice[birth_coordinate...] = second_child_id
                state.division_count += 2
                if parent_is_mutant
                    push!(state.mutant_ids, first_child_id)
                    push!(state.mutant_ids, second_child_id)
                    state.mutant_count += 1
                elseif introduce_now
                    push!(state.mutant_ids, second_child_id)
                    state.mutant_count += 1
                    introduced = true
                    genotype = :mutant
                else
                    state.primary_count += 1
                end
            end
        else
            apply_death!(state, coordinate, genotype)
        end
        state.event_count += 1
        maybe_expand_lattice!(state, coordinate, config)
        push!(trace, (
            event=event,
            genotype=genotype,
            coordinate=coordinate,
            nearest=nearest_coordinate,
            path=stored_path,
            succeeded=succeeded,
            population=population(state),
            mutants=state.mutant_count,
            divisions=state.division_count,
            start_hash=start_hash,
        ))
    end
    return trace
end

legacy = legacy_trace(700)
package = package_trace(700)
for index in eachindex(legacy, package)
    if legacy[index] != package[index]
        println("first difference at event $index")
        println("legacy  = ", legacy[index])
        println("package = ", package[index])
        index > 1 && println("previous = ", legacy[index - 1])
        exit(1)
    end
end
println("first $(length(legacy)) events match")
