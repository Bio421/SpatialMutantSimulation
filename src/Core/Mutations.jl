using Distributions
using Random

"""
    mutation_ids_for_sample(lineages, threshold) -> Set{Int}

Collect mutation identifiers from the occupied cell lineages in one sample.
With `threshold=nothing`, every identifier is retained. A numeric threshold is
the minimum within-sample cell frequency; its denominator is the number of
occupied cells in this sample, not the tumour population.
"""
function mutation_ids_for_sample(
    lineages,
    threshold::Union{Nothing,Float64},
)
    isempty(lineages) && return Set{Int}()
    threshold === nothing &&
        return Set(Int(id) for lineage in lineages for id in lineage)
    counts = Dict{Int,Int}()
    for lineage in lineages, id in unique(lineage)
        counts[Int(id)] = get(counts, Int(id), 0) + 1
    end
    required = threshold * length(lineages)
    return Set(id for (id, count) in counts if count >= required)
end

"""
    generate_mutation_weights(n, rate, rng) -> Vector{Int}

Draw `n` independent Poisson passenger-mutation burdens with mean `rate` from
the explicit random-number generator `rng`.
"""
generate_mutation_weights(n::Integer, rate::Real, rng::AbstractRNG) =
    rand(rng, Poisson(rate), n)
