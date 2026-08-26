using Random

"""
    build_euclidean_shells(Val(2), p) -> Vector{EuclideanShell{2}}

Build stable squared-Euclidean shells within radius `p`. Offsets use the legacy
two-dimensional loop order: row offset outermost, column offset innermost.
"""
function build_euclidean_shells(::Val{2}, p::Integer)
    p >= 1 || throw(ArgumentError("p must be at least 1"))
    offsets_by_distance = Dict{Int,Vector{NTuple{2,Int}}}()
    radius2 = p^2
    for dx in -p:p
        for dy in -p:p
            distance2 = dx^2 + dy^2
            (distance2 == 0 || distance2 > radius2) && continue
            push!(get!(offsets_by_distance, distance2, NTuple{2,Int}[]), (dx, dy))
        end
    end
    return [
        EuclideanShell{2}(distance2, offsets_by_distance[distance2])
        for distance2 in sort!(collect(keys(offsets_by_distance)))
    ]
end

"""
    nearest_empty_candidates(tissue, origin, shells)

Return all empty coordinates in the first nonempty Euclidean shell, preserving
the offset order stored in `shells`. Out-of-bounds offsets are ignored.
"""
function nearest_empty_candidates(
    tissue::AbstractArray{<:Integer,D},
    origin::NTuple{D,Int},
    shells::AbstractVector{<:EuclideanShell{D}},
) where {D}
    candidates = NTuple{D,Int}[]
    for shell in shells
        empty!(candidates)
        for offset in shell.offsets
            coordinate = ntuple(index -> origin[index] + offset[index], D)
            checkbounds(Bool, tissue, coordinate...) || continue
            tissue[coordinate...] == 0 || continue
            push!(candidates, coordinate)
        end
        isempty(candidates) || return (distance2=shell.distance2, candidates=copy(candidates))
    end
    return (distance2=nothing, candidates=NTuple{D,Int}[])
end

"""
    choose_nearest_empty(tissue, origin, shells, rng)

Choose uniformly from the nearest empty coordinates using `rng`. A singleton
candidate is returned without consuming a random number. No available site
returns `coordinate=nothing` and `distance2=nothing`.
"""
function choose_nearest_empty(
    tissue,
    origin,
    shells,
    rng::AbstractRNG,
)
    nearest = nearest_empty_candidates(tissue, origin, shells)
    isempty(nearest.candidates) &&
        return (coordinate=nothing, distance2=nothing, n_candidates=0)
    index = length(nearest.candidates) == 1 ? 1 :
            floor(Int, rand(rng) * length(nearest.candidates)) + 1
    return (
        coordinate=nearest.candidates[index],
        distance2=nearest.distance2,
        n_candidates=length(nearest.candidates),
    )
end

"""
    build_push_path(origin::NTuple{2,Int}, destination, rng)

Construct the shuffled legacy shortest path from `origin` to `destination`.
Diagonal steps are inserted first, then row and column steps, before one
in-place shuffle using the explicit random-number generator.
"""
function build_push_path(
    origin::NTuple{2,Int},
    destination::NTuple{2,Int},
    rng::AbstractRNG,
)
    row_delta = destination[1] - origin[1]
    column_delta = destination[2] - origin[2]
    diagonal_count = min(abs(row_delta), abs(column_delta))
    steps = NTuple{2,Int}[]

    diagonal_step = (sign(row_delta), sign(column_delta))
    row_step = (sign(row_delta), 0)
    column_step = (0, sign(column_delta))
    for _ in 1:diagonal_count
        push!(steps, diagonal_step)
    end
    for _ in 1:(abs(row_delta) - diagonal_count)
        push!(steps, row_step)
    end
    for _ in 1:(abs(column_delta) - diagonal_count)
        push!(steps, column_step)
    end
    shuffle!(rng, steps)

    path = NTuple{2,Int}[]
    coordinate = origin
    for step in steps
        coordinate = (coordinate[1] + step[1], coordinate[2] + step[2])
        push!(path, coordinate)
    end
    return path
end

"""
    move_cells_along_path!(tissue, path)

Reverse `path` in place and shift existing cell IDs outward along it, matching
the legacy pushing operation. Placement of the newborn cell is handled by the
simulation engine after this shift.
"""
function move_cells_along_path!(
    tissue::AbstractMatrix{<:Integer},
    path::Vector{NTuple{2,Int}},
)
    reverse!(path)
    for index in 1:(length(path) - 1)
        destination = path[index]
        source = path[index + 1]
        tissue[destination...] = tissue[source...]
    end
    return nothing
end

"""
    expand_lattice(tissue::AbstractMatrix) -> (expanded, side)

Expand a square lattice to `floor(1.25 * side)` and copy the old lattice into
the centered legacy offset.
"""
function expand_lattice(tissue::AbstractMatrix{<:Integer})
    side = size(tissue, 1)
    size(tissue, 2) == side || throw(DimensionMismatch("2D lattice must be square"))
    new_side = floor(Int, side * 1.25)
    expanded = zeros(Int, new_side, new_side)
    offset = div(new_side - side, 2)
    expanded[(offset + 1):(offset + side), (offset + 1):(offset + side)] = tissue
    return expanded, new_side
end
