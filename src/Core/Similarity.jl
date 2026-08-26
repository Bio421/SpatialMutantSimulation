"""
    weighted_jaccard(a, b, weights) -> (ji, empty_union)

Calculate Poisson-burden-weighted Jaccard similarity for mutation-ID sets `a`
and `b`. A real zero intersection is returned as `0.0`. A union whose total
weight is zero returns `(missing, true)` and is never replaced by an epsilon.
"""
function weighted_jaccard(a, b, weights::AbstractVector)
    intersection_weight = sum(
        (weights[Int(id)] for id in a if id in b);
        init=zero(eltype(weights)),
    )
    union_ids = union(a, b)
    union_weight = sum(
        (weights[Int(id)] for id in union_ids);
        init=zero(eltype(weights)),
    )
    union_weight == 0 && return (missing, true)
    return (Float64(intersection_weight / union_weight), false)
end
