using Random

"""
    initialize_tumour(config) -> TumourState

Create an empty `D`-dimensional lattice, place cell ID 1 at its centre, attach
a root lineage with division ID zero, and initialize one wild-type cell.
"""
function initialize_tumour(config::SimulationConfig{D}) where {D}
    side = config.initial_lattice_side
    lattice = zeros(Int, ntuple(_ -> side, D))
    center = ntuple(_ -> div(side, 2) + 1, D)
    lattice[center...] = 1
    root = CellLineage(nothing, UInt32(0), 1)
    return TumourState{D}(
        lattice,
        CellLineage[root],
        Set{Int}(),
        1,
        0,
        1,
        0,
        Int[],
    )
end

"""Return the number of living wild-type and mutant cells."""
population(state::TumourState) = state.primary_count + state.mutant_count

"""
    realized_fmut(state)

Return the living mutant fraction, or `missing` when the tumour is extinct.
"""
function realized_fmut(state::TumourState)
    living = population(state)
    living == 0 && return missing
    return state.mutant_count / living
end

"""
    select_live_cell(state, genotype, rng)

Select a live cell of `:mutant` or `:wildtype` by legacy full-lattice rejection
sampling. One coordinate draw is consumed per dimension per attempt. If the
requested population is empty, return `nothing` immediately.
"""
function select_live_cell(
    state::TumourState{D},
    genotype::Symbol,
    rng::AbstractRNG,
) where {D}
    genotype in (:mutant, :wildtype) ||
        throw(ArgumentError("genotype must be :mutant or :wildtype"))
    requested = genotype === :mutant ? state.mutant_count : state.primary_count
    requested == 0 && return nothing

    while true
        coordinate = ntuple(dimension -> rand(rng, axes(state.lattice, dimension)), D)
        cell_id = state.lattice[coordinate...]
        cell_id == 0 && continue
        is_mutant = cell_id in state.mutant_ids
        if genotype === :mutant
            is_mutant && return coordinate
        else
            !is_mutant && return coordinate
        end
    end
end

"""
    apply_birth!(state, coordinate, genotype, introduced, config, shells, rng)

Attempt one birth within the configured Euclidean pushing radius. The function
returns `(birth_succeeded, introduced_after_event)`. A failed nearest-site
search changes no tumour state. Successful births preserve the legacy lineage,
driver-introduction, genotype-count, pushing-path, and RNG order.
"""
function apply_birth!(
    state::TumourState{D},
    coordinate::NTuple{D,Int},
    genotype::Symbol,
    introduced::Bool,
    config::SimulationConfig{D},
    shells::AbstractVector{<:EuclideanShell{D}},
    rng::AbstractRNG,
) where {D}
    nearest = choose_nearest_empty(state.lattice, coordinate, shells, rng)
    nearest.coordinate === nothing && return (false, introduced)

    path = build_push_path(coordinate, nearest.coordinate, rng)
    birth_coordinate = first(path)
    move_cells_along_path!(state.lattice, path)

    parent_id = state.lattice[coordinate...]
    parent_lineage = state.cell_lineages[parent_id]
    first_child_id = state.division_count + 1
    second_child_id = state.division_count + 2
    push!(state.cell_lineages, child_lineage(parent_lineage, UInt32(first_child_id)))
    push!(state.cell_lineages, child_lineage(parent_lineage, UInt32(second_child_id)))

    parent_is_mutant = parent_id in state.mutant_ids
    introduce_now = should_introduce_mutant(
        population(state),
        config.mutant_start_population,
        genotype === :wildtype,
        introduced,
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
    else
        state.primary_count += 1
    end
    return (true, introduced)
end

"""Remove one selected live cell and update its genotype count."""
function apply_death!(
    state::TumourState{D},
    coordinate::NTuple{D,Int},
    genotype::Symbol,
) where {D}
    cell_id = state.lattice[coordinate...]
    cell_id == 0 && throw(ArgumentError("cannot kill an empty lattice site"))
    if genotype === :mutant
        delete!(state.mutant_ids, cell_id)
        state.mutant_count -= 1
    elseif genotype === :wildtype
        state.primary_count -= 1
    else
        throw(ArgumentError("genotype must be :mutant or :wildtype"))
    end
    state.lattice[coordinate...] = 0
    return nothing
end

"""Return whether the realized mutant fraction lies in the half-open target band."""
function accepts_target(state::TumourState, config::SimulationConfig)
    fraction = realized_fmut(state)
    ismissing(fraction) && return false
    lower = config.target_fmut - config.fmut_tolerance
    upper = config.target_fmut + config.fmut_tolerance
    return lower <= fraction < upper
end

"""Return whether a cross-trigger simulation has reached its guarded target band."""
function crossed_target(state::TumourState, config::SimulationConfig)
    config.trigger_mode === :cross || return false
    population(state) >= config.cross_min_fraction * config.end_population || return false
    return accepts_target(state, config)
end

"""
    maybe_expand_lattice!(state, coordinate, config) -> Bool

Expand by the legacy factor when the most recently selected coordinate lies
within two lattice sites of an edge. Return whether expansion occurred.
"""
function maybe_expand_lattice!(
    state::TumourState{D},
    coordinate::NTuple{D,Int},
    config::SimulationConfig{D},
) where {D}
    side = size(state.lattice, 1)
    center = div(side, 2) + 1
    distance_from_center = maximum(abs(coordinate[index] - center) for index in 1:D)
    distance_from_center > div(side, 2) - 3 || return false
    state.lattice, _ = expand_lattice(state.lattice)
    return true
end

"""Construct a typed simulation result without performing any file I/O."""
function build_simulation_result(
    status::Symbol,
    state::TumourState{D},
    config::SimulationConfig{D},
    seed::UInt64;
    reason::Union{Nothing,String}=nothing,
) where {D}
    return SimulationResult{D}(
        status,
        state,
        realized_fmut(state),
        config.target_fmut,
        population(state),
        state.event_count,
        seed,
        reason,
    )
end

"""Classify the terminal state as complete, extinct, rejected, or failed."""
function finalize_simulation(
    state::TumourState{D},
    config::SimulationConfig{D},
    seed::UInt64,
) where {D}
    population(state) == 0 && return build_simulation_result(
        :extinct,
        state,
        config,
        seed;
        reason="tumour became extinct",
    )
    if state.event_count >= config.max_events &&
       population(state) < config.end_population &&
       !crossed_target(state, config)
        return build_simulation_result(
            :simulation_failed,
            state,
            config,
            seed;
            reason="maximum event count reached",
        )
    end
    status = accepts_target(state, config) ? :complete : :rejected_fraction
    reason = status === :complete ? nothing : "realized f_mut is outside the target band"
    return build_simulation_result(status, state, config, seed; reason=reason)
end

"""
    run_simulation(config; rng, seed) -> SimulationResult

Grow exactly one tumour in memory. The function performs no sampling and no
file I/O. Extinction returns immediately with population zero, `f_mut=missing`,
and no mutation-weight generation. Passenger burdens are generated only after
an accepted terminal state.
"""
function run_simulation(
    config::SimulationConfig{D};
    rng::AbstractRNG,
    seed::UInt64,
) where {D}
    validate(config)
    state = initialize_tumour(config)
    shells = build_euclidean_shells(Val(D), config.push_radius)
    introduced = false

    while population(state) < config.end_population &&
          state.event_count < config.max_events
        event, genotype = choose_event(
            state.mutant_count,
            state.primary_count,
            config,
            rng,
        )
        if event === :no_event
            return build_simulation_result(
                :extinct,
                state,
                config,
                seed;
                reason="total event rate is zero",
            )
        end

        coordinate = select_live_cell(state, genotype, rng)
        coordinate === nothing && continue
        if event === :divide
            _, introduced = apply_birth!(
                state,
                coordinate,
                genotype,
                introduced,
                config,
                shells,
                rng,
            )
        else
            apply_death!(state, coordinate, genotype)
        end
        state.event_count += 1

        if population(state) == 0
            return build_simulation_result(
                :extinct,
                state,
                config,
                seed;
                reason="tumour became extinct",
            )
        end
        maybe_expand_lattice!(state, coordinate, config)
        crossed_target(state, config) && break
    end

    result = finalize_simulation(state, config, seed)
    if result.status === :complete
        state.mutation_weights = generate_mutation_weights(
            state.division_count,
            config.mutation_rate,
            rng,
        )
    end
    return result
end
