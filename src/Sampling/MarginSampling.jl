using Random

"""Return central and circumference target centres for two-dimensional margin sampling."""
function margin_targets(
    ::Val{2},
    bounding_box,
    shape::NTuple{2,Int},
    requested::Int,
    angular_offset::Float64,
)
    center = ntuple(
        dimension -> (bounding_box.lower[dimension] + bounding_box.upper[dimension]) / 2,
        2,
    )
    radius = max(
        0.0,
        minimum(
            (bounding_box.upper[dimension] - bounding_box.lower[dimension] + 1 -
             shape[dimension]) / 2 for dimension in 1:2
        ),
    )
    targets = NTuple{2,Int}[round.(Int, center)]
    for index in 1:(requested - 1)
        angle = angular_offset + 2π * (index - 1) / max(requested - 1, 1)
        push!(
            targets,
            (
                round(Int, center[1] + radius * cos(angle)),
                round(Int, center[2] + radius * sin(angle)),
            ),
        )
    end
    return targets
end

"""Return central and Fibonacci-sphere target centres for three-dimensional margin sampling."""
function margin_targets(
    ::Val{3},
    bounding_box,
    shape::NTuple{3,Int},
    requested::Int,
    angular_offset::Float64,
)
    center = ntuple(
        dimension -> (bounding_box.lower[dimension] + bounding_box.upper[dimension]) / 2,
        3,
    )
    radius = max(
        0.0,
        minimum(
            (bounding_box.upper[dimension] - bounding_box.lower[dimension] + 1 -
             shape[dimension]) / 2 for dimension in 1:3
        ),
    )
    targets = NTuple{3,Int}[round.(Int, center)]
    golden_angle = π * (3 - sqrt(5))
    count = requested - 1
    for index in 0:(count - 1)
        z = count <= 1 ? 0.0 : 1 - 2 * index / (count - 1)
        radial = sqrt(max(0.0, 1 - z^2))
        azimuth = angular_offset + index * golden_angle
        push!(
            targets,
            (
                round(Int, center[1] + radius * radial * cos(azimuth)),
                round(Int, center[2] + radius * radial * sin(azimuth)),
                round(Int, center[3] + radius * z),
            ),
        )
    end
    return targets
end

"""Generate central and marginal sample regions for every configured level."""
function margin_regions(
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
    missing_count = 0

    for level in config.grid_line_counts
        accepted = CartesianIndices{D}[]
        level_requested = grid_sample_count(Val(D), level)
        angular_offset = 2π * rand(rng)
        targets = margin_targets(
            Val(D),
            bounding_box,
            config.sample_shape,
            level_requested,
            angular_offset,
        )
        for target in targets
            region, used_attempts = place_near_target(
                state.lattice,
                target,
                config.sample_shape,
                dimensions,
                accepted,
                config.minimum_occupancy,
                fallbacks,
            )
            attempts += used_attempts
            if region === nothing
                missing_count += 1
                continue
            end
            push!(accepted, region)
            push!(output, (level=level, indices=region))
        end
    end
    complete = length(output) == requested
    reason = complete ? nothing : "margin placement missed $missing_count requested regions"
    return (
        regions=output,
        attempts=attempts,
        requested=requested,
        complete=complete,
        reason=reason,
    )
end

"""Count how many of two sample centres lie in the outer 20% tumour radius."""
function classify_margin_pair(
    lattice::AbstractArray{<:Integer,D},
    first_center::NTuple{D,<:Real},
    second_center::NTuple{D,<:Real};
    margin_fraction::Float64=0.8,
) where {D}
    bounding_box = occupied_bounding_box(lattice)
    bounding_box === nothing && return 0
    center = ntuple(
        dimension -> (bounding_box.lower[dimension] + bounding_box.upper[dimension]) / 2,
        D,
    )
    radius = minimum(
        (bounding_box.upper[dimension] - bounding_box.lower[dimension]) / 2
        for dimension in 1:D
    )
    threshold = radius * margin_fraction
    return Int(euclidean_distance(first_center, center) > threshold) +
           Int(euclidean_distance(second_center, center) > threshold)
end

"""Deprecated misspelled alias for [`classify_margin_pair`](@ref)."""
function check_if_marigin_sample(args...; kwargs...)
    Base.depwarn(
        "check_if_marigin_sample is deprecated; use classify_margin_pair",
        :check_if_marigin_sample,
    )
    return classify_margin_pair(args...; kwargs...)
end
