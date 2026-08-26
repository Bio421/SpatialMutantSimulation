using Random

"""
    build_euclidean_shells(Val(3), p) -> Vector{EuclideanShell{3}}

Build stable squared-Euclidean shells within radius `p`. Offsets use the current
three-dimensional order: x outermost, y next, and z innermost.
"""
function build_euclidean_shells(::Val{3}, p::Integer)
    p >= 1 || throw(ArgumentError("p must be at least 1"))
    offsets_by_distance = Dict{Int,Vector{NTuple{3,Int}}}()
    radius2 = p^2
    for dx in -p:p
        for dy in -p:p
            for dz in -p:p
                distance2 = dx^2 + dy^2 + dz^2
                (distance2 == 0 || distance2 > radius2) && continue
                push!(
                    get!(offsets_by_distance, distance2, NTuple{3,Int}[]),
                    (dx, dy, dz),
                )
            end
        end
    end
    return [
        EuclideanShell{3}(distance2, offsets_by_distance[distance2])
        for distance2 in sort!(collect(keys(offsets_by_distance)))
    ]
end

"""
    build_push_path(origin::NTuple{3,Int}, destination, rng)

Construct the current three-dimensional shuffled shortest path: full 3D
diagonals, plane diagonals `(1,2)`, `(1,3)`, `(2,3)`, then pure-axis moves.
"""
function build_push_path(
    origin::NTuple{3,Int},
    destination::NTuple{3,Int},
    rng::AbstractRNG,
)
    delta = collect(destination .- origin)
    direction = sign.(delta)
    remaining = abs.(delta)
    steps = NTuple{3,Int}[]

    full_diagonals = minimum(remaining)
    full_step = (direction[1], direction[2], direction[3])
    for _ in 1:full_diagonals
        push!(steps, full_step)
    end
    remaining .-= full_diagonals

    for (axis_a, axis_b) in ((1, 2), (1, 3), (2, 3))
        plane_diagonals = min(remaining[axis_a], remaining[axis_b])
        if plane_diagonals > 0
            step = ntuple(
                axis -> axis == axis_a || axis == axis_b ? direction[axis] : 0,
                3,
            )
            for _ in 1:plane_diagonals
                push!(steps, step)
            end
            remaining[axis_a] -= plane_diagonals
            remaining[axis_b] -= plane_diagonals
        end
    end

    for axis in 1:3
        step = ntuple(index -> index == axis ? direction[index] : 0, 3)
        for _ in 1:remaining[axis]
            push!(steps, step)
        end
    end
    shuffle!(rng, steps)

    path = NTuple{3,Int}[]
    coordinate = origin
    for step in steps
        coordinate = ntuple(index -> coordinate[index] + step[index], 3)
        push!(path, coordinate)
    end
    return path
end

"""Reverse and shift cell IDs along a three-dimensional pushing path."""
function move_cells_along_path!(
    tissue::AbstractArray{<:Integer,3},
    path::Vector{NTuple{3,Int}},
)
    reverse!(path)
    for index in 1:(length(path) - 1)
        destination = path[index]
        source = path[index + 1]
        tissue[destination...] = tissue[source...]
    end
    return nothing
end

"""Expand a cubic lattice by the legacy factor of 1.25 and recenter it."""
function expand_lattice(tissue::AbstractArray{<:Integer,3})
    side = size(tissue, 1)
    all(==(side), size(tissue)) || throw(DimensionMismatch("3D lattice must be cubic"))
    new_side = floor(Int, side * 1.25)
    expanded = zeros(Int, new_side, new_side, new_side)
    offset = div(new_side - side, 2)
    target = (offset + 1):(offset + side)
    expanded[target, target, target] = tissue
    return expanded, new_side
end
