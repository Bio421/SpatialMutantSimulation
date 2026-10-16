"""Return the requested grid block count for a two-dimensional line level."""
function grid_sample_count(::Val{2}, lines::Integer)
    lines >= 0 || throw(ArgumentError("lines must be non-negative"))
    x_lines = div(lines, 2)
    y_lines = lines - x_lines
    return (x_lines + 1) * (y_lines + 1)
end

"""Return the requested grid block count for a three-dimensional line level."""
function grid_sample_count(::Val{3}, lines::Integer)
    lines >= 0 || throw(ArgumentError("lines must be non-negative"))
    x_lines = div(lines, 3)
    y_lines = div(lines - x_lines, 2)
    z_lines = lines - x_lines - y_lines
    return (x_lines + 1) * (y_lines + 1) * (z_lines + 1)
end

"""Distribute a line level across axes and return the resulting per-axis block counts."""
grid_axis_counts(::Val{2}, lines::Int) = begin
    x_lines = div(lines, 2)
    (x_lines + 1, lines - x_lines + 1)
end

grid_axis_counts(::Val{3}, lines::Int) = begin
    x_lines = div(lines, 3)
    y_lines = div(lines - x_lines, 2)
    z_lines = lines - x_lines - y_lines
    (x_lines + 1, y_lines + 1, z_lines + 1)
end

"""Return `count` approximately even block centres between inclusive bounds for axis block `shape`."""
function axis_centers(lower::Int, upper::Int, shape::Int, count::Int)
    first_center = lower + div(shape, 2) - 1
    last_center = upper - (shape - div(shape, 2))
    first_center <= last_center || return Int[]
    count == 1 && return [round(Int, (first_center + last_center) / 2)]
    return round.(Int, range(first_center, last_center; length=count))
end

"""Tile the occupied `bounding_box` with non-overlapping regions of `shape` within `dimensions`."""
function tiling_regions(
    bounding_box,
    shape::NTuple{D,Int},
    dimensions::NTuple{D,Int},
) where {D}
    start_axes = ntuple(
        dimension -> bounding_box.lower[dimension]:shape[dimension]:
                     (bounding_box.upper[dimension] - shape[dimension] + 1),
        D,
    )
    regions = CartesianIndices{D}[]
    for start in Iterators.product(start_axes...)
        region = region_from_start(Tuple(start), shape, dimensions)
        region === nothing || push!(regions, region)
    end
    return regions
end

"""Return the rounded integer centre coordinate of `region`."""
function region_center(region::CartesianIndices{D}) where {D}
    return ntuple(
        dimension -> round(
            Int,
            (first(region.indices[dimension]) + last(region.indices[dimension])) / 2,
        ),
        D,
    )
end

"""Place a valid block at `target` or the nearest valid `fallback_regions` entry; return region and attempts."""
function place_near_target(
    lattice,
    target,
    shape,
    dimensions,
    accepted,
    minimum_occupancy,
    fallback_regions,
)
    attempts = 1
    exact = region_from_center(target, shape, dimensions)
    if valid_region(lattice, exact, accepted, minimum_occupancy)
        return exact, attempts
    end
    order = sortperm(
        fallback_regions;
        by=region -> sum(
            (region_center(region)[dimension] - target[dimension])^2
            for dimension in eachindex(target)
        ),
    )
    for index in order
        attempts += 1
        candidate = fallback_regions[index]
        valid_region(lattice, candidate, accepted, minimum_occupancy) || continue
        return candidate, attempts
    end
    return nothing, attempts
end

"""Find a sufficient disjoint tiling, trying integer offsets without relaxing sample quality."""
function sufficient_recovery_tiling(
    lattice::AbstractArray{<:Integer,D},
    requested::Int,
    bounding_box,
    shape::NTuple{D,Int},
    minimum_occupancy::Float64,
) where {D}
    requested == 0 && return CartesianIndices{D}[], 0
    dimensions = size(lattice)
    minimum_cells = ceil(Int, minimum_occupancy * prod(shape))
    if minimum_cells > 0 && count(!iszero, lattice) < requested * minimum_cells
        return nothing, 0
    end
    attempts = 0
    offsets = ntuple(dimension -> 0:(shape[dimension] - 1), D)
    for offset in Iterators.product(offsets...)
        lower = ntuple(dimension -> bounding_box.lower[dimension] + offset[dimension], D)
        shifted_box = (lower=lower, upper=bounding_box.upper)
        candidates = CartesianIndices{D}[]
        for region in tiling_regions(shifted_box, shape, dimensions)
            attempts += 1
            region_occupancy(lattice, region) >= minimum_occupancy || continue
            push!(candidates, region)
        end
        length(candidates) >= requested && return candidates, attempts
    end
    return nothing, attempts
end

"""
    repack_target_regions(lattice, targets, bounding_box, shape, minimum_occupancy)

Recover an incomplete level using a disjoint tiling of valid blocks. Different
integer tiling offsets are tried deterministically. Once a tiling has enough
valid blocks, assign a distinct nearest available block to each original target.
The sample shape and occupancy threshold are unchanged; no random numbers are
consumed. Failure to find a sufficient tiling returns `nothing`, not duplicated
or low-occupancy samples. This search is a recovery method, not a proof that no
other non-overlapping packing exists.
"""
function repack_target_regions(
    lattice::AbstractArray{<:Integer,D},
    targets,
    bounding_box,
    shape::NTuple{D,Int},
    minimum_occupancy::Float64,
) where {D}
    candidates, attempts = sufficient_recovery_tiling(
        lattice, length(targets), bounding_box, shape, minimum_occupancy,
    )
    candidates === nothing && return nothing, attempts
    centers = region_center.(candidates)
    unused = trues(length(candidates))
    recovered = CartesianIndices{D}[]
    for target in targets
        best_index = 0
        best_distance = Inf
        for index in eachindex(candidates)
            unused[index] || continue
            attempts += 1
            distance = sum(
                (centers[index][dimension] - target[dimension])^2
                for dimension in 1:D
            )
            if distance < best_distance
                best_distance = distance
                best_index = index
            end
        end
        push!(recovered, candidates[best_index])
        unused[best_index] = false
    end
    return recovered, attempts
end

"""Keep complete initial placements unchanged, otherwise recover the entire level."""
function place_complete_level(
    lattice::AbstractArray{<:Integer,D},
    targets,
    bounding_box,
    config::SamplingConfig{D},
    fallbacks,
) where {D}
    accepted = CartesianIndices{D}[]
    attempts = 0
    for target in targets
        region, used_attempts = place_near_target(
            lattice, target, config.sample_shape, size(lattice), accepted,
            config.minimum_occupancy, fallbacks,
        )
        attempts += used_attempts
        region === nothing || push!(accepted, region)
    end
    length(accepted) == length(targets) && return accepted, attempts
    recovered, used_attempts = repack_target_regions(
        lattice, targets, bounding_box, config.sample_shape, config.minimum_occupancy,
    )
    attempts += used_attempts
    return recovered === nothing ? accepted : recovered, attempts
end

"""Generate level-labelled grid regions with overlap reset between levels."""
function grid_regions(
    state::TumourState{D},
    config::SamplingConfig{D},
    rng::AbstractRNG,
) where {D}
    bounding_box = occupied_bounding_box(state.lattice)
    requested = sum(grid_sample_count(Val(D), level) for level in config.grid_line_counts)
    bounding_box === nothing && return (
        regions=NamedTuple{(:level, :indices)}[],
        attempts=0,
        requested=requested,
        complete=false,
        reason="tumour lattice is empty",
    )
    dimensions = size(state.lattice)
    fallbacks = tiling_regions(bounding_box, config.sample_shape, dimensions)
    output = NamedTuple{(:level, :indices)}[]
    attempts = 0

    for level in config.grid_line_counts
        counts = grid_axis_counts(Val(D), level)
        axes_centers = ntuple(
            dimension -> axis_centers(
                bounding_box.lower[dimension],
                bounding_box.upper[dimension],
                config.sample_shape[dimension],
                counts[dimension],
            ),
            D,
        )
        targets = vec(collect(Iterators.product(axes_centers...)))
        accepted, used_attempts = place_complete_level(
            state.lattice, targets, bounding_box, config, fallbacks,
        )
        attempts += used_attempts
        for region in accepted
            push!(output, (level=level, indices=region))
        end
    end
    complete = length(output) == requested
    reason = complete ? nothing :
             "grid placement missed $(requested - length(output)) requested regions after recovery"
    return (
        regions=output,
        attempts=attempts,
        requested=requested,
        complete=complete,
        reason=reason,
    )
end
