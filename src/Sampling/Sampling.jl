"""Return raw Euclidean distance between two coordinates of the same dimension."""
euclidean_distance(a::NTuple{D,<:Real}, b::NTuple{D,<:Real}) where {D} =
    sqrt(sum((b[index] - a[index])^2 for index in 1:D))

"""Return whether two Cartesian sample regions overlap along every axis."""
function regions_overlap(a::CartesianIndices{D}, b::CartesianIndices{D}) where {D}
    return all(
        index -> !(
            last(a.indices[index]) < first(b.indices[index]) ||
            first(a.indices[index]) > last(b.indices[index])
        ),
        1:D,
    )
end

"""Return inclusive occupied bounds for `lattice`, or `nothing` when it is empty."""
function occupied_bounding_box(lattice::AbstractArray{<:Integer,D}) where {D}
    occupied = findall(!iszero, lattice)
    isempty(occupied) && return nothing
    lower = ntuple(dimension -> minimum(index[dimension] for index in occupied), D)
    upper = ntuple(dimension -> maximum(index[dimension] for index in occupied), D)
    return (lower=lower, upper=upper)
end

"""Build a `shape`-sized Cartesian region from `start`, or return `nothing` outside `dimensions`."""
function region_from_start(
    start::NTuple{D,Int},
    shape::NTuple{D,Int},
    dimensions::NTuple{D,Int},
) where {D}
    ranges = ntuple(
        dimension -> start[dimension]:(start[dimension] + shape[dimension] - 1),
        D,
    )
    all(
        dimension -> first(ranges[dimension]) >= 1 &&
                     last(ranges[dimension]) <= dimensions[dimension],
        1:D,
    ) || return nothing
    return CartesianIndices(ranges)
end

"""Build a `shape`-sized Cartesian region centred near `center` within `dimensions`."""
function region_from_center(
    center::NTuple{D,Int},
    shape::NTuple{D,Int},
    dimensions::NTuple{D,Int},
) where {D}
    start = ntuple(
        dimension -> center[dimension] - div(shape[dimension], 2) + 1,
        D,
    )
    return region_from_start(start, shape, dimensions)
end

"""Return the occupied fraction of `lattice` inside `region`."""
function region_occupancy(lattice, region::CartesianIndices)
    return count(index -> !iszero(lattice[index]), region) / length(region)
end

"""Return whether `region` meets occupancy and does not overlap any `accepted` region."""
function valid_region(
    lattice,
    region,
    accepted,
    minimum_occupancy::Float64,
)
    region === nothing && return false
    region_occupancy(lattice, region) >= minimum_occupancy || return false
    return all(existing -> !regions_overlap(region, existing), accepted)
end

"""
    extract_sample(state, indices, mutation_filter, id, level) -> SampleRecord

Extract occupied cell lineages, apply an optional within-sample mutation
frequency threshold, and calculate sample MT fraction and occupancy.
"""
function extract_sample(
    state::TumourState{D},
    indices::CartesianIndices{D},
    mutation_filter::Union{Nothing,Float64},
    id::Int,
    level::Int,
) where {D}
    cell_ids = [
        cell_id for cell_id in vec(state.lattice[indices]) if !iszero(cell_id)
    ]
    lineages = [lineage_ids(state.cell_lineages[cell_id]) for cell_id in cell_ids]
    mutation_ids = mutation_ids_for_sample(lineages, mutation_filter)
    mutant_count = count(cell_id -> cell_id in state.mutant_ids, cell_ids)
    occupied = length(cell_ids)
    fraction = occupied == 0 ? 0.0 : mutant_count / occupied
    center = ntuple(
        dimension -> round(
            Int,
            (
                first(indices.indices[dimension]) +
                last(indices.indices[dimension])
            ) / 2,
        ),
        D,
    )
    return SampleRecord{D}(
        id,
        level,
        center,
        indices,
        mutation_ids,
        fraction,
        occupied,
        occupied / length(indices),
    )
end

"""
    pair_records(samples, weights) -> Vector{PairRecord}

Create within-level sample pairs using raw Euclidean distance and weighted
Jaccard similarity. Values are not normalized, binned, clamped, or imputed.
"""
function pair_records(
    samples::Vector{SampleRecord{D}},
    weights::AbstractVector,
) where {D}
    rows = PairRecord{D}[]
    for i in 1:(length(samples) - 1)
        for j in (i + 1):length(samples)
            first_sample = samples[i]
            second_sample = samples[j]
            first_sample.level == second_sample.level || continue
            ji, empty_union = weighted_jaccard(
                first_sample.mutation_ids,
                second_sample.mutation_ids,
                weights,
            )
            push!(
                rows,
                PairRecord{D}(
                    first_sample.level,
                    first_sample.id,
                    second_sample.id,
                    first_sample.center,
                    second_sample.center,
                    euclidean_distance(first_sample.center, second_sample.center),
                    ji,
                    empty_union,
                    first_sample.mutant_fraction,
                    second_sample.mutant_fraction,
                ),
            )
        end
    end
    return rows
end

"""Dispatch spatial-region generation to random, grid, or margin sampling."""
function sample_regions(
    state::TumourState,
    method::Symbol,
    config::SamplingConfig,
    rng::AbstractRNG,
)
    method === :random && return random_regions(state, config, rng)
    method === :grid && return grid_regions(state, config, rng)
    method === :margin && return margin_regions(state, config, rng)
    throw(ArgumentError("method must be :random, :grid, or :margin"))
end

"""
    sample_tumour(state, method, config; rng, seed, require_complete=true) -> SamplingResult

Run one configured sampling method. By default every requested level must
contain exactly its requested sample count, or `IncompleteSamplingError` is
thrown before sample extraction. A failed placement never becomes an ordinary
analysis result. `require_complete=false` retains partial placements only for
explicit diagnostic inspection; `save_results` refuses to publish them.
"""
function sample_tumour(
    state::TumourState{D},
    method::Symbol,
    config::SamplingConfig{D};
    rng::AbstractRNG,
    seed::UInt64,
    require_complete::Bool=true,
) where {D}
    validate(config)
    method in config.methods ||
        throw(ArgumentError("sampling method $method is not enabled"))
    placement = sample_regions(state, method, config, rng)
    if require_complete
        require_complete_placement(placement, method, config)
    end
    samples = SampleRecord{D}[]
    for (id, item) in enumerate(placement.regions)
        push!(
            samples,
            extract_sample(
                state,
                item.indices,
                config.mutation_filter,
                id,
                item.level,
            ),
        )
    end
    pairs = pair_records(samples, state.mutation_weights)
    status = placement.complete ? :complete : :sampling_incomplete
    return SamplingResult{D}(
        method,
        status,
        placement.requested,
        samples,
        pairs,
        placement.attempts,
        seed,
        placement.reason,
    )
end

"""Check the overall and per-level sample counts before extracting any mutations."""
function require_complete_placement(placement, method::Symbol, config::SamplingConfig{D}) where {D}
    if !placement.complete || length(placement.regions) != placement.requested
        throw(IncompleteSamplingError(
            method,
            placement.requested,
            length(placement.regions),
            something(placement.reason, "requested count was not reached"),
        ))
    end
    levels = method === :random ? [0] : config.grid_line_counts
    for level in levels
        expected = method === :random ? config.random_sample_count :
                   grid_sample_count(Val(D), level)
        actual = count(item -> item.level == level, placement.regions)
        actual == expected || throw(IncompleteSamplingError(
            method, expected, actual, "requested count was not reached at level $level",
        ))
    end
    return nothing
end
