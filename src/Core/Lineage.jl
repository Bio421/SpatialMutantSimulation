"""
    child_lineage(parent, divide_id) -> CellLineage

Create a lineage node whose generation is one greater than `parent`.
"""
child_lineage(parent::CellLineage, divide_id::UInt32) =
    CellLineage(parent, divide_id, parent.generation + 1)

"""
    lineage_ids(cell) -> Vector{Int}

Return division identifiers from `cell` toward the root. The root identifier is
excluded, matching the legacy two- and three-dimensional implementations.
"""
function lineage_ids(cell::CellLineage)
    ids = Int[]
    node = cell
    while node.parent_info !== nothing
        push!(ids, Int(node.divide_id))
        node = node.parent_info
    end
    return ids
end

"""Deprecated misspelled alias for [`lineage_ids`](@ref)."""
function divition_ids(args...; kwargs...)
    Base.depwarn("divition_ids is deprecated; use lineage_ids", :divition_ids)
    return lineage_ids(args...; kwargs...)
end
