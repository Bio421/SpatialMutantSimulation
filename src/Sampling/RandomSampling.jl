using Random

"""Generate non-overlapping random sample regions within the occupied box."""
function random_regions(
    state::TumourState{D},
    config::SamplingConfig{D},
    rng::AbstractRNG,
) where {D}
    bounding_box = occupied_bounding_box(state.lattice)
    requested = config.random_sample_count
    bounding_box === nothing && return (
        regions=NamedTuple{(:level, :indices)}[],
        attempts=0,
        requested=requested,
        complete=false,
        reason="tumour lattice is empty",
    )

    dimensions = size(state.lattice)
    lower = bounding_box.lower
    upper = ntuple(
        dimension -> bounding_box.upper[dimension] - config.sample_shape[dimension] + 1,
        D,
    )
    if any(dimension -> upper[dimension] < lower[dimension], 1:D)
        return (
            regions=NamedTuple{(:level, :indices)}[],
            attempts=0,
            requested=requested,
            complete=false,
            reason="sample shape does not fit inside the occupied bounding box",
        )
    end

    accepted = CartesianIndices{D}[]
    attempts = 0
    while length(accepted) < requested && attempts < config.max_attempts
        attempts += 1
        start = ntuple(
            dimension -> rand(rng, lower[dimension]:upper[dimension]),
            D,
        )
        region = region_from_start(start, config.sample_shape, dimensions)
        valid_region(
            state.lattice,
            region,
            accepted,
            config.minimum_occupancy,
        ) || continue
        push!(accepted, region)
    end

    if length(accepted) < requested
        recovery = [
            region for region in tiling_regions(
                bounding_box,
                config.sample_shape,
                dimensions,
            ) if region_occupancy(state.lattice, region) >= config.minimum_occupancy
        ]
        if length(recovery) >= requested
            shuffle!(rng, recovery)
            accepted = recovery[1:requested]
        end
    end
    complete = length(accepted) == requested
    reason = complete ? nothing :
             "placed $(length(accepted)) of $requested random samples after $attempts attempts"
    regions = [(level=0, indices=region) for region in accepted]
    return (
        regions=regions,
        attempts=attempts,
        requested=requested,
        complete=complete,
        reason=reason,
    )
end
