using Random, Pidfile, Statistics, Distributions, Plots, Combinatorics, LinearAlgebra,CSV, DataFrames,StatsBase

const DEFAULT_FINAL_POPULATION_SIZE = 100_000

"""
    parse_driver_introduction_size(value)

Convert a driver-timing command-line value to the absolute population size
`n1` used in the paper.

# Arguments
- `value`: A positive integer-like string giving `n1` directly. For backward
  compatibility, a value strictly between `0` and `1` is interpreted as a
  fraction of `DEFAULT_FINAL_POPULATION_SIZE`.

# Returns
The absolute driver-introduction population size as an `Int`.
"""
function parse_driver_introduction_size(value::AbstractString)
    parsed_value = parse(Float64, value)
    parsed_value > 0 || throw(ArgumentError("driver introduction size must be positive"))

    if parsed_value < 1
        return round(Int, parsed_value * DEFAULT_FINAL_POPULATION_SIZE)
    end

    isinteger(parsed_value) || throw(
        ArgumentError("absolute driver introduction size must be an integer"),
    )
    return Int(parsed_value)
end

"""
    parse_simulation_config(args=ARGS)

Parse the positional command-line arguments used by the two-dimensional
simulation.

# Arguments
- `args`: Optional string vector in the order `task_id`, push radius `p`,
  driver-introduction population size `n1`, passenger-mutation mean `lambda`,
  selection coefficient `s`, and sampling-square side length `w`. The preferred
  form of `n1` is an absolute cell count; legacy fractional values remain
  accepted.

# Returns
A named tuple containing the parsed settings. Missing values use the baseline
parameters reported in the paper and the representative Figure 6A/B condition.
"""
function parse_simulation_config(args::AbstractVector{<:AbstractString}=ARGS)
    return (
        task_id = parse(Int, get(args, 1, "1")),
        push_radius = parse(Int, get(args, 2, "1")),
        driver_introduction_size = parse_driver_introduction_size(get(args, 3, "100")),
        passenger_mutation_rate = parse(Int, get(args, 4, "10")),
        selection_coefficient = parse(Float64, get(args, 5, "0.5")),
        sample_width = parse(Int, get(args, 6, "10")),
    )
end

const SIMULATION_CONFIG = parse_simulation_config()
const task_id = SIMULATION_CONFIG.task_id
const BIRTH_RATE = 1
const DEATH_RATE = 0.2
const BACKGROUND_GENE = 0
const PUSH_RATE = SIMULATION_CONFIG.push_radius
const DRIVER_INTRODUCTION_SIZE = SIMULATION_CONFIG.driver_introduction_size
const POSSION_MUTATION = SIMULATION_CONFIG.passenger_mutation_rate
const FITNESS = SIMULATION_CONFIG.selection_coefficient
const SAMPLING = SIMULATION_CONFIG.sample_width
const TARGET_MUTANT_FRACTIONS = (0.7,)
const MUTANT_FRACTION_TOLERANCE = 0.02
const GRID_LINE_COUNTS = 2:16
const MIN_SAMPLE_OCCUPANCY = 0.90
const MUTATION_FREQUENCY_THRESHOLD = 0.02
global seed_value = rand(UInt32)
global mutation_filter = MUTATION_FREQUENCY_THRESHOLD
Random.seed!(seed_value)
path = @__DIR__

"""
    Cell(parent_info::Cell, divide_id::UInt32)
    Cell(divide_id::UInt32)

Represent one node in a cell lineage.

# Fields
- `parent_info`: Parent lineage node, or `nothing` for the root cell.
- `divide_id`: Identifier assigned to the division that created the cell.
- `generation`: One-based lineage generation. The child constructor increments
  the parent's generation; the root constructor initializes it to `1`.

# Arguments
- `parent_info`: Existing `Cell` used as the parent of a new child.
- `divide_id`: Unsigned division identifier assigned to the new lineage node.

# Constructors
- `Cell(parent_info, divide_id)`: Create a child of `parent_info`.
- `Cell(divide_id)`: Create a root lineage node with no parent.
"""
struct Cell
    parent_info::Union{Cell,Nothing}
    divide_id::UInt32
    generation::Int
    Cell(parent_info::Cell, divide_id::UInt32) = new(parent_info, divide_id,1+parent_info.generation)
    Cell(divide_id::UInt32) = new(nothing, divide_id,length(divide_id))
end



"""
    count_frequencies(arr)

Count the occurrences of each distinct value in `arr`.

# Arguments
- `arr`: Any iterable collection whose elements can be used as dictionary keys.

# Returns
- `Dict{eltype(arr), Int}` mapping each observed value to its count.
"""
function count_frequencies(arr)
    freq = Dict{eltype(arr), Int}() 
    for x in arr
        if haskey(freq, x)
            freq[x] += 1
        else
            freq[x] = 1
        end
    end
    return freq
end

"""
    find_nearest_empty_lattice_point(tissue, cell_x, cell_y, wx)

Find the nearest empty lattice site within a circular search neighbourhood.

# Arguments
- `tissue`: Two-dimensional lattice in which `0` denotes an empty site.
- `cell_x`: One-based row coordinate of the dividing cell.
- `cell_y`: One-based column coordinate of the dividing cell.
- `wx`: Search radius in lattice units.

# Returns
A tuple `(empty_cell, nearest_space_distance, num_nearest_empty_cells)` where:
- `empty_cell` is one nearest coordinate as `[row, column]`, or `[-1, -1]`
  when no empty site is found;
- `nearest_space_distance` is the squared Euclidean distance to that site; and
- `num_nearest_empty_cells` is the number of empty sites tied at that distance.
"""
function find_nearest_empty_lattice_point(tissue, cell_x, cell_y, wx)
    empty_cell = [-1, -1]
    nearest_space_distance = Inf
    num_nearest_empty_cells = 0
    search_radius = wx

    for i in -search_radius:search_radius
        for j in -search_radius:search_radius
            dist = i^2 + j^2
            dist > search_radius^2 && continue
            
            x = cell_x + i  
            y = cell_y + j
            
            # check boundary
            if x < 1 || x > size(tissue,1) || y < 1 || y > size(tissue,2)
                continue
            end
            
            if tissue[x, y] == 0
                if dist < nearest_space_distance
                    nearest_space_distance = dist
                    empty_cell = [x, y]
                    num_nearest_empty_cells = 1
                elseif dist == nearest_space_distance
                    num_nearest_empty_cells += 1
                end
            end
        end
    end
    
    return empty_cell, nearest_space_distance, num_nearest_empty_cells
end

"""
    choose_nearest_empty_lattice_point(
        tissue, cell_x, cell_y, search_radius, nearest_space_distance
    )

Randomly choose one empty site among sites tied at a specified distance.

# Arguments
- `tissue`: Two-dimensional lattice in which `0` denotes an empty site.
- `cell_x`: One-based row coordinate of the focal cell.
- `cell_y`: One-based column coordinate of the focal cell.
- `search_radius`: Maximum circular search radius in lattice units.
- `nearest_space_distance`: Required squared Euclidean distance from the focal
  cell, normally returned by `find_nearest_empty_lattice_point`.

# Returns
- `(row, column)`: Coordinates of the randomly selected empty site.

# Side effects
Consumes the global random-number generator.
"""
function choose_nearest_empty_lattice_point(tissue, cell_x, cell_y, search_radius, nearest_space_distance)
    nearest_empty_cells_x = []
    nearest_empty_cells_y = []
    
    for i in -search_radius:search_radius
        for j in -search_radius:search_radius
            dist = i^2 + j^2
            dist > search_radius^2 && continue
            
            x = cell_x + i
            y = cell_y + j
            # check boundary
            if x < 1 || x > size(tissue,1) || y < 1 || y > size(tissue,2)
                continue
            end
            
            if tissue[x, y] == 0 && dist == nearest_space_distance
                push!(nearest_empty_cells_x, x)
                push!(nearest_empty_cells_y, y)
            end
        end
    end
    
    rand_index = floor(Int, rand() * length(nearest_empty_cells_x)) + 1
    return nearest_empty_cells_x[rand_index], nearest_empty_cells_y[rand_index]
end

"""
    move_cells_along_path(tissue, chain)

Shift lattice occupants by one position along a pushing path.

# Arguments
- `tissue`: Cell-ID lattice to modify.
- `chain`: Ordered lattice coordinates connecting the dividing cell to an
  empty site.

# Returns
- `nothing`.

# Side effects
Reverses `chain` in place and mutates `tissue` along that reversed path.
"""
function move_cells_along_path(tissue, chain)
    reverse!(chain)
    for i in 1:length(chain)-1
        x, y = chain[i]
        tissue[x, y] = tissue[chain[i+1][1], chain[i+1][2]]
    end
end

"""
    new_cell(tissue, chain, mut, pri, b_r, num_divi, mutated_id)

Place a new cell at the end of a pushing path and update population counts.

# Arguments
- `tissue`: Cell-ID lattice to modify.
- `chain`: Coordinates of the pushing path.
- `mut`: Current number of mutant cells.
- `pri`: Current number of primary (wild-type) cells.
- `b_r`: Population class of the dividing cell (`1` for mutant, `2` for
  primary/wild type).
- `num_divi`: Cell identifier assigned to the new lattice occupant.
- `mutated_id`: Set containing the identifiers of mutant cells.

# Returns
- `(mut, pri)`: Updated mutant and primary population counts.

# Side effects
Reverses `chain`, updates `tissue`, and may insert `num_divi` into `mutated_id`.
"""
function new_cell(tissue, chain, mut, pri, b_r, num_divi, mutated_id)
    reverse!(chain)
    # print(tissue)
    tissue[chain[1][1], chain[1][2]] = num_divi

    if b_r == 1
        mut +=1
        push!(mutated_id, num_divi)
        # print(num_divi,"mut add!",mutated_id)
    
    elseif b_r >=1
        pri += 1
    end
    return mut, pri
end

"""
    calculate_adjacent_sum(coords, prev_x0, prev_y0)

Convert relative lattice steps into absolute coordinates.

# Arguments
- `coords`: Iterable of `(row_step, column_step)` increments.
- `prev_x0`: Starting row coordinate.
- `prev_y0`: Starting column coordinate.

# Returns
- A vector of `[row, column]` coordinates reached after each cumulative step.
"""
function calculate_adjacent_sum(coords, prev_x0, prev_y0)
    results = []
    prev_x = prev_x0
    prev_y = prev_y0
    
    for (dx, dy) in coords
        prev_x += dx
        prev_y += dy
        push!(results, [prev_x, prev_y])
    end
    
    return results
end

"""
    push_direction(cell_x, cell_y, empty_cell_x, empty_cell_y)

Construct a randomized shortest lattice path from a cell to an empty site.

# Arguments
- `cell_x`: Starting row coordinate.
- `cell_y`: Starting column coordinate.
- `empty_cell_x`: Destination row coordinate.
- `empty_cell_y`: Destination column coordinate.

# Returns
- A vector of absolute `[row, column]` coordinates along the path. Diagonal,
  horizontal, and vertical steps are shuffled before coordinates are expanded.

# Side effects
Consumes the global random-number generator.
"""
function push_direction(cell_x, cell_y, empty_cell_x, empty_cell_y)
    r_mv =  empty_cell_x - cell_x 
    c_mv = empty_cell_y  - cell_y 
    path = []
    push_distance = 0.0
    
    # Assuming push_direct1, push_direct2, push_direct3, push_direct4 are predefined arrays
    push_direct1 = [[1,1],[1,0],[0,1]]
    push_direct2 = [[1,-1],[1,0],[0,-1]]
    push_direct3 = [[-1,1],[-1,0],[0,1]]
    push_direct4 = [[-1,-1],[-1,0],[0,-1]]
    # Initialize the path and other variables
    choose_push_list = []
    maximum_slope_move = min(abs(r_mv), abs(c_mv))
    times_slope_move = maximum_slope_move
    push_distance += sqrt(2) * times_slope_move  # Adjusting push_distance for diagonal moves
    
    if maximum_slope_move != 0
        if r_mv > 0 && c_mv > 0
            choose_push_list = push_direct1
        elseif r_mv > 0 && c_mv < 0
            choose_push_list = push_direct2
        elseif r_mv < 0 && c_mv > 0
            choose_push_list = push_direct3
        elseif r_mv < 0 && c_mv < 0
            choose_push_list = push_direct4
        end
    else
        if c_mv > 0
            choose_push_list = push_direct1
        elseif c_mv < 0
            choose_push_list = push_direct4
        elseif r_mv > 0
            choose_push_list = push_direct2
        elseif r_mv < 0
            choose_push_list = push_direct3
        end
    end
    
    # Append the appropriate moves to the path
    for i in 1:times_slope_move
        push!(path, choose_push_list[1])  # Append the first direction
    end
    
    for i in 1:(abs(r_mv) - times_slope_move)
        push!(path, choose_push_list[2])  # Append the second direction (horizontal)
        push_distance += 1
    end
    
    for i in 1:(abs(c_mv) - times_slope_move)
        push!(path, choose_push_list[3])  # Append the third direction (vertical)
        push_distance += 1
    end
    
    # Shuffle the path in place
    shuffle!(path)

    coords = calculate_adjacent_sum(path, cell_x, cell_y)
    return coords
end

"""
    reaction(mut_pop, pri_pop)

Draw the next birth or death event from the two-population Gillespie rates.

# Arguments
- `mut_pop`: Current mutant-cell population size.
- `pri_pop`: Current primary (wild-type) population size.

# Returns
- `(event, population_class)`, where `event` is `:divide` or `:death` and
  `population_class` is `1` for mutant or `2` for primary/wild type.

# Notes
Rates are determined by the global constants `BIRTH_RATE`, `DEATH_RATE`, and
`FITNESS`. The waiting time is sampled internally but is not returned.
"""
function reaction(mut_pop, pri_pop)

    mut_bir_rate = (BIRTH_RATE + FITNESS) * mut_pop
    pri_bir_rate = BIRTH_RATE * pri_pop
    
    population_birth = [mut_bir_rate, pri_bir_rate]
    
    death_mut = DEATH_RATE * mut_pop
    death_pri = DEATH_RATE * pri_pop
    population_death = [death_mut, death_pri]
    
    total_rate = sum(population_birth) + sum(population_death)
    t = -log(rand()) / total_rate
    
    r = rand() * total_rate

    if r <= sum(population_birth)
        # birth
        cum_sum = 0.0
        for (i, rate) in enumerate(population_birth)
            cum_sum += rate
            if cum_sum < r
                continue
            else
                return :divide, i  # 1 = mutant; 2 = primary/wild type.
            end
        end
    else
        # death
        r_death = r - sum(population_birth)
        cum_sum = 0.0
        for (i, rate) in enumerate(population_death)
            cum_sum += rate
            if cum_sum < r_death
                continue
            else
                return :death, i  # 1 = mutant; 2 = primary/wild type.
            end
        end
    end
end

"""
    random_choose_cell(tissue, is_mutated, mutated_id)

Randomly select an occupied lattice site from a requested population class.

# Arguments
- `tissue`: Cell-ID lattice.
- `is_mutated`: Population class (`1` selects a mutant cell; values greater
  than `1` select an occupied non-mutant cell).
- `mutated_id`: Set of cell identifiers currently classified as mutant.

# Returns
- `(row, column)`: Coordinates of a matching occupied site.

# Notes
Sampling continues until a matching site is found and therefore assumes that
the requested population class is non-empty.
"""
function random_choose_cell(tissue, is_mutated, mutated_id)
    wx = size(tissue, 1)
    # print(is_mutated,",",mutated_id)
    
    while true
        x = rand(1:wx)
        y = rand(1:wx)
        
        # tissue[x, y] != 0 && return x, y 
        is_mutated > 1 && !(tissue[x, y] in mutated_id) && tissue[x, y] != 0 && return x, y 
        is_mutated == 1 && tissue[x, y] in mutated_id && tissue[x, y] != 0 && return x, y

    end  
    
end  

"""
    generate_poisson_values(n::Int, k::Real)

Generate independent Poisson-distributed mutation counts.

# Arguments
- `n`: Number of values to generate; must be non-negative.
- `k`: Poisson mean (`λ`); must be non-negative.

# Returns
- A length-`n` vector sampled from `Poisson(k)`.
"""
function generate_poisson_values(n::Int, k::Real)
    rand(Poisson(k), n)
    # fill(k, n)
end

"""
    update_wx(tissue, wx)

Expand a square lattice by 25% and recenter the existing tissue.

# Arguments
- `tissue`: Existing square cell-ID lattice.
- `wx`: Current lattice side length.

# Returns
- `(new_grid, new_wx)`: The expanded lattice and its side length.
"""
function update_wx(tissue, wx)
    new_wx = Int(floor(wx * 1.25))
    new_grid = zeros(Int, (new_wx, new_wx))
    offset = div(new_wx - wx, 2)
    new_grid[offset+1:offset+wx, offset+1:offset+wx] = tissue
    return new_grid, new_wx
end

"""
    sample_square(cell_matrix, width, wx, coordinates)

Draw a random in-bounds square sample from a lattice.

# Arguments
- `cell_matrix`: Two-dimensional cell-ID lattice.
- `width`: Side length of the square sample in lattice units.
- `wx`: Coordinate range used for random centre selection.
- `coordinates`: Existing sample coordinates. This argument is retained for
  call-site compatibility but is not used by the current implementation.

# Returns
- `(submatrix, x, y)`: A copied square sample and its centre coordinates.

# Side effects
Consumes the global random-number generator.
"""
function sample_square(cell_matrix, width, wx,coordinates)
    x = rand(1:wx)
    y = rand(1:wx)
    while x < width || x > size(cell_matrix,1)-width || y < width || y > size(cell_matrix,2)-width
        x = rand(1:wx)
        y = rand(1:wx)
    end
    L = width
    half = L ÷ 2  # 5
    start_x = x - half + 1  # x - 4
    end_x = x + half        # x + 5
    start_y = y - half + 1  # y - 4
    end_y = y + half        # y + 5

    # Extract the square sample.
    submatrix = cell_matrix[start_x:end_x, start_y:end_y]
    return submatrix,x,y
end

"""
    get_matrix_info(cell_matrix, x, y, width, cell_id, mutant_set)

Build the mutation set and cellular composition for one square sample.

# Arguments
- `cell_matrix`: Cell-ID lattice.
- `x`: One-based row coordinate of the sample centre.
- `y`: One-based column coordinate of the sample centre.
- `width`: Sample side length in lattice units.
- `cell_id`: Lineage table indexed by the integer IDs stored in `cell_matrix`.
- `mutant_set`: Set of cell IDs carrying the focal driver mutation.

# Returns
- `(high_frequency_ids_set, sampling_cells_composition)`, where the first item
  contains lineage mutation IDs present in at least `mutation_filter` of sampled
  cells, and the second is the fraction of sampled cells in `mutant_set`
  (`0` = pure wild type, `1` = pure mutant, intermediate values = mixed).

# Notes
Empty lattice sites are excluded from both the mutation-frequency denominator
and the cellular-composition denominator.
"""
function get_matrix_info(cell_matrix,x,y,width,cell_id, mutant_set)
    L = width
    half = L ÷ 2  # 5
    start_x = x - half + 1  # x - 4
    end_x = x + half        # x + 5
    start_y = y - half + 1  # y - 4
    end_y = y + half        # y + 5
    all_divide_id = []
    # Extract the square sample.
    submatrix = cell_matrix[start_x:end_x, start_y:end_y]
    cell_num = count(x->(x!=0),submatrix)
    for cell in submatrix
        if cell == 0
            continue
        end
        
        for id in divition_ids(cell_id[cell])
            push!(all_divide_id, id)
        end
    end
    
    id_counts = Dict{Int, Int}()
    for id in all_divide_id
        id_counts[id] = get(id_counts, id, 0) + 1
    end
    
    min_frequency = cell_num * mutation_filter # Minimum within-sample frequency.
    
    high_frequency_ids_set = Set{Int}()
    for (id, count) in id_counts
        if count >= min_frequency
            push!(high_frequency_ids_set, id)
        end
    end

    check_if_mix = in.(submatrix, Ref(mutant_set))

    # Classify the sampled cell composition.
    if sum(check_if_mix) == 0
        sampling_cells_composition = 0  # Pure wild type.
    elseif sum(check_if_mix) == cell_num
        sampling_cells_composition = 1  # Pure mutant.
    else
        sampling_cells_composition = (sum(check_if_mix))/cell_num  # Mix
    end
    # println(length(high_frequency_ids_set)/length(Set(all_divide_id)))
    return high_frequency_ids_set, sampling_cells_composition
end


"""
    meets_occupancy_requirement(sample, minimum_fraction=MIN_SAMPLE_OCCUPANCY)

Return whether a sampling region contains the required fraction of tumour
cells.

# Arguments
- `sample`: Lattice region in which positive entries are occupied by cells.
- `minimum_fraction`: Minimum accepted occupied-site fraction in `[0, 1]`.

# Returns
`true` when at least `minimum_fraction` of the region is occupied; otherwise
`false`.
"""
function meets_occupancy_requirement(
    sample::AbstractArray,
    minimum_fraction::Real=MIN_SAMPLE_OCCUPANCY,
)
    0 <= minimum_fraction <= 1 || throw(
        ArgumentError("minimum_fraction must be between 0 and 1"),
    )
    return count(x -> x > 0, sample) >= minimum_fraction * length(sample)
end


"""
    grid_sample_count(lines_num)

Calculate the number of sampling regions generated by the manuscript's grid
construction for a given total number of dividing lines.

# Arguments
- `lines_num`: Non-negative total number of horizontal and vertical dividing
  lines, split as evenly as possible between the two axes.

# Returns
`(floor(lines_num / 2) + 1) * (ceil(lines_num / 2) + 1)` sampling regions.
"""
function grid_sample_count(lines_num::Integer)
    lines_num >= 0 || throw(ArgumentError("lines_num must be non-negative"))
    horizontal_lines = div(lines_num, 2)
    vertical_lines = lines_num - horizontal_lines
    return (horizontal_lines + 1) * (vertical_lines + 1)
end


"""
    should_retain_outcome(final_mutant_fraction, selection_coefficient=FITNESS;
                          targets=TARGET_MUTANT_FRACTIONS,
                          tolerance=MUTANT_FRACTION_TOLERANCE)

Return whether a completed simulation belongs to a requested outcome stratum.

# Arguments
- `final_mutant_fraction`: Mutant-cell fraction at the end of the simulation.
- `selection_coefficient`: Selective advantage used in the simulation. Neutral
  simulations (`0`) are always retained as controls.
- `targets`: Target mutant fractions for selective outcomes.
- `tolerance`: Inclusive absolute tolerance around each target.

# Returns
`true` for neutral controls or selective outcomes within `tolerance` of any
target; otherwise `false`.
"""
function should_retain_outcome(
    final_mutant_fraction::Real,
    selection_coefficient::Real=FITNESS;
    targets=TARGET_MUTANT_FRACTIONS,
    tolerance::Real=MUTANT_FRACTION_TOLERANCE,
)
    selection_coefficient == 0 && return true
    return any(
        target -> target - tolerance <= final_mutant_fraction <= target + tolerance,
        targets,
    )
end


"""
    sample_constrained_patches(matrix, n::Int, s::Int; fill_ratio=0.9, seed=nothing)

Place one central sample and up to `n` approximately evenly spaced marginal
samples inside the occupied bounding box.

# Arguments
- `matrix`: Two-dimensional lattice in which positive values denote occupied
  sites.
- `n`: Number of angular marginal directions to attempt. The central sample is
  additional, so at most `n + 1` patches are returned.
- `s`: Side length of each square sample in lattice units.
- `fill_ratio`: Fraction used to set the initial marginal radius relative to
  the shorter side of the occupied bounding box.
- `seed`: Optional random seed controlling the common angular offset.

# Returns
- `(final_patches, centers)`: Valid `CartesianIndices` patches and their
  `(row, column)` centre coordinates. Empty vectors are returned for an empty
  input lattice.

# Side effects
When `seed` is supplied, this function reseeds Julia's global random-number
generator.

# Notes
Every returned patch satisfies the manuscript requirement of at least 90%
tumour occupancy. `fill_ratio` controls the initial marginal radius only.
"""
function sample_constrained_patches(matrix, n::Int, s::Int; fill_ratio=0.9, seed=nothing)
    coords = findall(x -> x > 0, matrix)
    if isempty(coords) return ([], []) end

    # 1. Identify the occupied region of interest (ROI).
    rows, cols = [c[1] for c in coords], [c[2] for c in coords]
    r_min, r_max = minimum(rows), maximum(rows)
    c_min, c_max = minimum(cols), maximum(cols)
    roi_center_r, roi_center_c = (r_min + r_max) / 2, (c_min + c_max) / 2

    # 2. Initialize sampling containers.
    half_s = div(s, 2)
    final_patches = Vector{CartesianIndices{2}}()
    centers = Vector{Tuple{Int,Int}}()

    center_tr = round(Int, roi_center_r)
    center_tc = round(Int, roi_center_c)

    # Define the central sampling square.
    c_row_range = (center_tr - half_s):(center_tr + (s - half_s - 1))
    c_col_range = (center_tc - half_s):(center_tc + (s - half_s - 1))
    center_patch_idx = CartesianIndices((c_row_range, c_col_range))

    if checkbounds(Bool, matrix, center_patch_idx) &&
       meets_occupancy_requirement(matrix[center_patch_idx])
        push!(final_patches, center_patch_idx)
        push!(centers, (center_tr, center_tc))
    end
    # ==========================================

    # 3. Calculate the marginal-placement radius.
    d = s / 2
    D_min = min((r_max - r_min) / 2, (c_max - c_min) / 2)
    start_R = (D_min - d) * fill_ratio

    !isnothing(seed) && Random.seed!(seed)
    fixed_offset = rand() * (2 * π / n)

    for i in 0:(n-1)
        angle = (2 * π * i / n) + fixed_offset
        found_valid = false

        # 4. Search inward along the current radial direction.
        for r_step in range(start_R, stop=0, length=20)
            tr = round(Int, roi_center_r + r_step * sin(angle))
            tc = round(Int, roi_center_c + r_step * cos(angle))

            # 5. Define the candidate sampling square.
            row_range = (tr - half_s):(tr + (s - half_s - 1))
            col_range = (tc - half_s):(tc + (s - half_s - 1))
            patch_idx = CartesianIndices((row_range, col_range))

            # 6. Check matrix bounds.
            if checkbounds(Bool, matrix, patch_idx)
                if meets_occupancy_requirement(matrix[patch_idx])
                    push!(final_patches, patch_idx)
                    push!(centers, (tr, tc))
                    found_valid = true
                    break
                end
            end
        end

        if !found_valid
            # @warn "No valid sample could be placed in direction $i."
        end
    end
    # print(centers)
    return final_patches, centers
end

"""
    divition_ids(cell::Cell)

Collect the division identifiers on a cell's ancestral path.

# Arguments
- `cell`: Lineage node whose ancestry is traversed.

# Returns
- `Vector{Int32}` containing division IDs from the supplied cell towards the
  root. The root node itself is excluded.

# Notes
The function name is retained for compatibility with existing analysis code.
"""
function divition_ids(cell::Cell)
    ids = Int32[]
    extractor = cell
    while !isnothing(extractor.parent_info)
        push!(ids, Int32(extractor.divide_id))
        extractor = extractor.parent_info
    end
    return ids
end

"""
    label_mutation_burden(cell_matrix::AbstractMatrix{Int}, cell_id, wx, possion_value)

Calculate the passenger-mutation burden of every occupied lattice site.

# Arguments
- `cell_matrix`: Cell-ID lattice.
- `cell_id`: Lineage table indexed by the IDs stored in `cell_matrix`.
- `wx`: Side length of the square output matrix.
- `possion_value`: Mutation counts assigned to division IDs. The misspelled
  name is retained for compatibility with existing call sites.

# Returns
- An `wx × wx` integer matrix containing summed ancestral mutation burdens;
  empty lattice sites remain zero.
"""
function label_mutation_burden(cell_matrix::AbstractMatrix{Int},cell_id,wx,possion_value)
    mb_matrix = zeros(Int, (wx, wx))
    for i in 1:size(cell_matrix, 1)
        for j in 1:size(cell_matrix, 2)
            if cell_matrix[i, j] != 0  # Occupied lattice site.
                divide_id = divition_ids(cell_id[cell_matrix[i, j]])
                mb_matrix[i, j] = sum(possion_value[collect(divide_id)])
            end
        end
    end
    return mb_matrix
end

"""
    check_if_marigin_sample(matrix, sample_a, sample_b, margin_idx=0.8)

Count how many of two sample centres lie in the tumour's marginal region.

# Arguments
- `matrix`: Lattice in which positive values denote occupied sites.
- `sample_a`: First sample centre as `(row, column)` or a two-element vector.
- `sample_b`: Second sample centre in the same format.
- `margin_idx`: Radial threshold expressed as a fraction of half the shorter
  side of the occupied bounding box.

# Returns
- `0`, `1`, or `2`, giving the number of sample centres beyond the threshold.
  An empty lattice returns `0`.

# Notes
The function name is retained for compatibility with existing analysis code.
"""
function check_if_marigin_sample(matrix, sample_a, sample_b, margin_idx=0.8)
    coords = findall(x -> x > 0, matrix)
    # An empty lattice has no marginal samples.
    if isempty(coords) return 0 end

    # 1. Identify the occupied region of interest (ROI).
    rows = [c[1] for c in coords]
    cols = [c[2] for c in coords]
    r_min, r_max = minimum(rows), maximum(rows)
    c_min, c_max = minimum(cols), maximum(cols)

    # Calculate the radial classification threshold.
    D_min = min((r_max - r_min) / 2, (c_max - c_min) / 2)
    start_R = D_min * margin_idx

    # Calculate the ROI centre.
    roi_center = [(r_min + r_max) / 2, (c_min + c_max) / 2]

    # 2. Calculate distances from the ROI centre.
    distance_a = euclidean_distance(sample_a, roi_center)
    distance_b = euclidean_distance(sample_b, roi_center)

    # 3. Count how many sample centres lie beyond the threshold.
    idx = Int(distance_a > start_R) + Int(distance_b > start_R)

    return idx
end

"""
    label_cells!(cell_matrix::AbstractMatrix{Int}, mutant_set::Set{Any})

Replace cell identifiers with wild-type/mutant class labels in place.

# Arguments
- `cell_matrix`: Cell-ID lattice to relabel.
- `mutant_set`: Set of IDs classified as mutant.

# Returns
- The mutated `cell_matrix`, with empty sites unchanged, wild-type cells set to
  `1`, and mutant cells set to `2`.

# Side effects
Destroys the original cell identifiers stored in `cell_matrix`.
"""
function label_cells!(cell_matrix::AbstractMatrix{Int}, mutant_set::Set{Any})
    for i in 1:size(cell_matrix, 1)
        for j in 1:size(cell_matrix, 2)
            if cell_matrix[i, j] != 0  # Occupied lattice site.
                cell_id = cell_matrix[i, j]
                # Encode mutant cells as 2 and wild-type cells as 1.
                cell_matrix[i, j] = (cell_id in mutant_set) ? 2 : 1
            end
        end
    end
    return cell_matrix
end

"""
    collect_valid_samples(cell_matrix, sampling_length, num_needed, wx)

Randomly collect dense, non-overlapping square samples.

# Arguments
- `cell_matrix`: Cell-ID lattice.
- `sampling_length`: Side length of each square sample in lattice units.
- `num_needed`: Requested number of accepted samples.
- `wx`: Coordinate range passed to `sample_square`.

# Returns
- `(final_samples, coordinates, final_patches)`, containing sampled matrices,
  centre coordinates as `[row, column]`, and matching `CartesianIndices`.

# Notes
Each accepted square must be at least 90% occupied. Sampling stops after
`num_needed * 200` attempts and emits a warning if fewer samples are found.
"""
function collect_valid_samples(cell_matrix, sampling_length, num_needed, wx)
    coordinates = Vector{Vector{Int}}() # Accepted [row, column] centres.
    final_samples = []                  # Accepted sample matrices.
    final_patches = []                  # Matching CartesianIndices.

    max_total_attempts = num_needed * 200 # Guard against an infinite loop.
    attempts = 0

    while length(coordinates) < num_needed && attempts < max_total_attempts
        attempts += 1

        # 1. Draw a candidate location.
        sample, sx, sy = sample_square(cell_matrix, sampling_length, wx, coordinates)

        # 2. Reject candidates below the occupancy threshold.
        if !meets_occupancy_requirement(sample)
            continue
        end

        # 3. Reject candidates that overlap an accepted square.
        is_overlapping = false
        for coord in coordinates
            if abs(sx - coord[1]) < sampling_length && abs(sy - coord[2]) < sampling_length
                is_overlapping = true
                break
            end
        end

        # 4. Store candidates that pass both checks.
        if !is_overlapping
            # Store the centre coordinate.
            push!(coordinates, [sx, sy])
            # Store the sampled matrix.
            push!(final_samples, sample)

            # 5. Store the corresponding CartesianIndices.
            half = div(sampling_length, 2)
            c_row_range = (sx - half + 1):(sx + (sampling_length - half))
            c_col_range = (sy - half + 1):(sy + (sampling_length - half))

            # Match the slice bounds used by `sample_square`.
            center_patch_idx = CartesianIndices((c_row_range, c_col_range))
            push!(final_patches, center_patch_idx)
        end
    end

    if length(coordinates) < num_needed
        @warn "Sampling stopped after finding only $(length(coordinates)) valid samples."
    end

    return final_samples, coordinates, final_patches
end

"""
    calculate_genetic_distance(
        cell_matrix, x, y, width, cell_id, possion_value, mutant_set
    )

Calculate mean pairwise genetic distance and mutant composition within one
square sample.

# Arguments
- `cell_matrix`: Cell-ID lattice.
- `x`: One-based row coordinate of the sample centre.
- `y`: One-based column coordinate of the sample centre.
- `width`: Sample side length in lattice units.
- `cell_id`: Lineage table indexed by the IDs stored in `cell_matrix`.
- `possion_value`: Mutation counts assigned to division IDs.
- `mutant_set`: Set of cell IDs carrying the focal driver mutation.

# Returns
- `(mean_genetic_distance, sampling_cells_composition)`. The first item is the
  mean across occupied cell pairs of unique passenger burden divided by shared
  passenger burden; pairs with no shared lineage mutation contribute zero to
  the accumulated numerator. The second item is the sampled mutant-cell
  fraction (`0` = pure wild type, `1` = pure mutant).
"""
function calculate_genetic_distance(cell_matrix,x,y,width,cell_id,possion_value, mutant_set)
    L = width
    half = L ÷ 2  # 5
    start_x = x - half + 1  # x - 4
    end_x = x + half        # x + 5
    start_y = y - half + 1  # y - 4
    end_y = y + half        # y + 5
    all_distance = 0
    # Extract the square sample.
    submatrix = cell_matrix[start_x:end_x, start_y:end_y]
    sampling_cells_composition = 0 # 0 pure WT, 1 pure Mut, 0-1 Mix
    cell_num = count(x->(x!=0),submatrix)
    pair_num = 0
    for (cell1,cell2) in combinations(1:length(submatrix),2)
        if submatrix[cell1] == 0 || submatrix[cell2] == 0
            continue
        else
            genetic_id = []
            for id in divition_ids(cell_id[submatrix[cell1]])
                push!(genetic_id, id)
            end
            
            for id in divition_ids(cell_id[submatrix[cell2]])
                push!(genetic_id, id)
            end
            freqs = countmap(genetic_id)
            common_elements = filter(kv -> kv[2] == 2, freqs) |> keys |> collect 
	    pair_num +=1
	    if length(common_elements)>0
	    
            	unique_elements = filter(kv -> kv[2] == 1, freqs) |> keys |> collect
            	all_distance+=sum(possion_value[collect(unique_elements)])/sum(possion_value[collect(common_elements)]) #sum(possion_value[collect(unique_elements)]
	    end
        end
    end
    check_if_mix = in.(submatrix, Ref(mutant_set))
    # print(sum(check_if_mix),cell_num)
    # Classify the sampled cell composition.
    if sum(check_if_mix) == 0
        sampling_cells_composition = 0  # Pure wild type.
    elseif sum(check_if_mix) == cell_num
        sampling_cells_composition = 1  # Pure mutant.
    else
        sampling_cells_composition = (sum(check_if_mix))/cell_num  # Mix
    end
    return all_distance/pair_num, sampling_cells_composition
end

"""
    euclidean_distance(p1, p2)

Calculate the Euclidean distance between two two-dimensional points.

# Arguments
- `p1`: First point as a two-element tuple, vector, or indexable collection.
- `p2`: Second point in the same format.

# Returns
- The scalar Euclidean distance between `p1` and `p2`.
"""
function euclidean_distance(p1, p2)
    # Compute the square root of the sum of squared coordinate differences.
    return sqrt((p2[1] - p1[1])^2 + (p2[2] - p1[2])^2)
end

"""
    collect_grid_samples(cell_matrix, sampling_length, wx; lines_num=nothing)

Sample a tumour on a regular grid defined by horizontal and vertical dividing
lines.

# Arguments
- `cell_matrix`: Cell-ID lattice.
- `sampling_length`: Side length of each square sample in lattice units.
- `wx`: Current lattice side length. This argument is retained for interface
  compatibility but is not used by the current implementation.
- `lines_num`: Total number of dividing lines. Half are assigned horizontally
  and the remainder vertically. If omitted, two horizontal and two vertical
  lines are used.

# Returns
- `(final_samples, coordinates, final_patches)`, containing accepted sample
  matrices, centres as `[row, column]`, and matching `CartesianIndices`.

# Notes
With `K = lines_num`, the intended number of samples is
`(floor(K / 2) + 1) * (ceil(K / 2) + 1)`. Each square must be at least 90%
occupied. If a nominal grid centre fails, nearby centres are searched in
expanding rings.

# Side effects
Prints the requested and realized sampling counts.
"""
function collect_grid_samples(cell_matrix, sampling_length, wx; lines_num=nothing)
    coords = findall(x -> x > 0, cell_matrix)
    if isempty(coords)
        return [], [], []
    end

    rows = [c[1] for c in coords]
    cols = [c[2] for c in coords]
    r_min, r_max = minimum(rows), maximum(rows)
    c_min, c_max = minimum(cols), maximum(cols)
    roi_height = r_max - r_min
    roi_width = c_max - c_min

    half_s = div(sampling_length, 2)
    # Split the requested lines between the horizontal and vertical axes.
    if lines_num !== nothing && lines_num > 0
        n_h = div(lines_num, 2)       # Number of horizontal lines.
        n_v = lines_num - n_h         # Number of vertical lines.
    else
        n_h = 2
        n_v = 2
    end

    n_rows = n_h + 1  # Number of sample rows.
    n_cols = n_v + 1  # Number of sample columns.

    # Search far enough to move a nominal grid centre into occupied tissue.
    r_max = round(Int, sqrt((roi_height / n_rows)^2 + (roi_width / n_cols)^2))

    """
        try_extract(cx, cy, hs, sm_len, matrix)

    Attempt to extract one dense square sample, first at `(cx, cy)` and then
    from nearby centres in expanding rings.

    # Arguments
    - `cx`: Initial row coordinate of the sample centre.
    - `cy`: Initial column coordinate of the sample centre.
    - `hs`: Integer half-width used to construct slice bounds.
    - `sm_len`: Sample side length in lattice units.
    - `matrix`: Cell-ID lattice.

    # Returns
    - `(submatrix, row, column, row_range, column_range)` for the first accepted
      sample, or `nothing` if no candidate is valid.
    """
    function try_extract(cx, cy, hs, sm_len, matrix)
        # First try the nominal grid centre.
        s_x = cx - hs + 1
        e_x = cx + (sm_len - hs)
        s_y = cy - hs + 1
        e_y = cy + (sm_len - hs)
        if s_x >= 1 && e_x <= size(matrix, 1) && s_y >= 1 && e_y <= size(matrix, 2)
            sub = matrix[s_x:e_x, s_y:e_y]
            if meets_occupancy_requirement(sub)
                return sub, cx, cy, s_x:e_x, s_y:e_y
            end
        end

        # Search nearby centres in expanding rings.
        for r in 1:r_max
            for angle in range(0, stop=2π, length=max(16, 6*r))
                nx = round(Int, cx + r * cos(angle))
                ny = round(Int, cy + r * sin(angle))
                s_x = nx - hs + 1
                e_x = nx + (sm_len - hs)
                s_y = ny - hs + 1
                e_y = ny + (sm_len - hs)
                if s_x < 1 || e_x > size(matrix, 1) || s_y < 1 || e_y > size(matrix, 2)
                    continue
                end
                sub = matrix[s_x:e_x, s_y:e_y]
                if meets_occupancy_requirement(sub)
                    return sub, nx, ny, s_x:e_x, s_y:e_y
                end
            end
        end
        return nothing
    end

    # Generate nominal grid-centre coordinates.
    row_centers = [r_min + (i + 0.5) * (roi_height / n_rows) for i in 0:(n_rows - 1)]
    col_centers = [c_min + (j + 0.5) * (roi_width / n_cols) for j in 0:(n_cols - 1)]

    final_samples = Matrix{Int}[]
    coordinates = Vector{Int}[]
    final_patches = CartesianIndices{2}[]

    for rc in row_centers, cc in col_centers
        cx = round(Int, rc)
        cy = round(Int, cc)
        result = try_extract(cx, cy, half_s, sampling_length, cell_matrix)
        if result !== nothing
            push!(final_samples, result[1])
            push!(coordinates, [result[2], result[3]])
            push!(final_patches, CartesianIndices((result[4], result[5])))
        end
    end

    expected = n_rows * n_cols
    println("=" ^ 60)
    println("lines_num=$lines_num -> $n_h horizontal x $n_v vertical -> $n_rows x $n_cols = $expected samples")
    println("Successfully extracted: $(length(final_samples)) / $expected")
    println("=" ^ 60)

    return final_samples, coordinates, final_patches
end

"""
    plot_scatter(cell_matrix, cell_id, wx, possion_value, mut, mutant_set, mut_size)

Apply marginal and grid sampling, calculate pairwise Jaccard indices, and append
the resulting records to a CSV file.

# Arguments
- `cell_matrix`: Final cell-ID lattice.
- `cell_id`: Lineage table indexed by IDs stored in `cell_matrix`.
- `wx`: Current lattice side length.
- `possion_value`: Mutation counts assigned to division IDs.
- `mut`: Final mutant-cell count. Retained for compatibility; the current
  implementation records `mut_size` instead.
- `mutant_set`: Set of IDs belonging to the mutant population.
- `mut_size`: Final mutant-cell fraction written to the `m_size` column.

# Returns
- `nothing`.

# Side effects
Consumes random numbers, prints progress, and creates or appends to a locked CSV
file in `@__DIR__`. The output contains one row per eligible sample pair.
"""
function plot_scatter(cell_matrix,cell_id,wx,possion_value,mut, mutant_set,mut_size)
    global seed_value
    fig = scatter()
    s_type = "init"
    # sampling_num = 3
    for lines_num in GRID_LINE_COUNTS
        n_h = div(lines_num, 2)
        n_v = lines_num - n_h
        expected_samples = grid_sample_count(lines_num)
        # println("lines_num=$lines_num -> $n_h horizontal x $n_v vertical -> $expected_samples samples")
        for type in ["margin","grid"]#, "margin"]
            g_df = DataFrame(genetic_distance=Float64[], sampling_state=Float64[],d_c=Float64[])
            df = DataFrame(ji=Float64[], d=Float64[], s=Int[], s_i=Float64[], s_j=Float64[],m_size=Float64[],sample_pair=Int[],seed=String[],sampling_num=Int[])
            final_patches = Vector{CartesianIndices{2}}()
            sampling_length = SAMPLING
            jaccard_index = Float32[]
            coordinates = []
            distance = Float32[]
            genetic_distance = []
            # fig = scatter([0], [0],ylims=(0, wx),xlims=(0, wx), alpha=0)
            if type == "margin"
                # final_samples, coordinates, final_patches = collect_valid_samples(cell_matrix, sampling_length, expected_samples-1, wx)
                final_patches,coordinates=sample_constrained_patches(cell_matrix, expected_samples-1, sampling_length)
                s_type=type*"_"*string(SAMPLING)
            else
                final_samples, coordinates, final_patches = collect_grid_samples(cell_matrix, sampling_length, wx; lines_num=lines_num)

                # 
                s_type=type*"_"*string(SAMPLING)
            end
            index = 1
            
            # sample_num = 0
            # center_id=center[1]
            # print(center_id,center)
            for (i, j) in combinations(1:length(coordinates), 2)

                if euclidean_distance(coordinates[i],coordinates[j]) < sampling_length*2
                    continue
                else
                    set_mutations_i,sampling_state_i = get_matrix_info(cell_matrix,coordinates[i][1],coordinates[i][2],sampling_length,cell_id, mutant_set)
                    # print(sampling_state_i)
                    set_mutations_j,sampling_state_j = get_matrix_info(cell_matrix,coordinates[j][1],coordinates[j][2],sampling_length,cell_id, mutant_set)
                    # fig = scatter!([coordinates[i][1],coordinates[j][1]],[coordinates[i][2], coordinates[j][2]],legend=false)
                    # fig = annotate!(coordinates[i][1], coordinates[i][2],string(index), fontsize=1)
                    # fig = annotate!(coordinates[j][1], coordinates[j][2],string(index), fontsize=1)
                    sample_pair_idx = check_if_marigin_sample(cell_matrix, coordinates[i],coordinates[j])
                    # push!(distance, euclidean_distance(coordinates[i],coordinates[j]))
                    intersect_mutation = intersect(Set(set_mutations_i),Set(set_mutations_j))
                    union_mutation = union(Set(set_mutations_i),Set(set_mutations_j))
                    num_interse_mutation = sum(possion_value[collect(intersect_mutation)]) # 0 JI suggest no common ancester
                    num_union_mutation = sum(possion_value[collect(union_mutation)])
                    push!(jaccard_index, num_interse_mutation/num_union_mutation)
                    push!(df, (Float64(num_interse_mutation/num_union_mutation), euclidean_distance(coordinates[i],coordinates[j]), sampling_length,sampling_state_i,sampling_state_j,mut_size,sample_pair_idx, string(seed_value) * "-" * string(lines_num), lines_num))
                end
            end
        
    
        # savefig(fig, "./scattertest_" * string(seed_value) * "_" * string(sampling_length) * ".pdf")
            # sfs=values(count_frequencies(mutations))
            #     fig=scatter!(distance,jaccard_index,label=sampling_length*sampling_length,xlabel="Distance", ylabel="Jaccard Index", title="P="*string(PUSH_RATE)*" f_mut="*string(mut_size), ylims=(0, 0.5), size=(800, 600))
            # savefig(fig, "./scattertest_" * string(seed_value) * "_" * string(PUSH_RATE) * ".pdf")
            # CSV.write("./jitest_sim_" * string(seed_value) * "_" * string(PUSH_RATE) * ".csv", df)
            file_name = "sampling_$(SAMPLING)_$(s_type)_$(PUSH_RATE)_$(FITNESS)_extramore.csv"
            file_path = joinpath(@__DIR__, file_name)
            # file_path = "/data/home/hfy448/project/sampling_" * string(sampling_num) * "_" * string(PUSH_RATE) *"_" * string(FITNESS) * ".csv"
            lock_path = file_path * ".lock"

            # 1. Acquire the file lock; wait if another process owns it.
            lock = mkpidlock(lock_path; wait=true)

            try
                # --- Critical section begins ---
                # Check `isfile` only after acquiring the lock because another
                # process may create the file while this process is waiting.
            
            if isfile(file_path)
                    # Append without a header when the file already exists.
                CSV.write(file_path, df, append=true, writeheader=false)
                    println("Process $(getpid()) - appended data to: $file_path")
                else
                    # Otherwise create the file and write the header.
                    CSV.write(file_path, df)
                    println("Process $(getpid()) - created and wrote: $file_path")
                end
                # --- Critical section ends ---

            finally
                # 2. Always release the lock, including after write failures.
                close(lock)
            end
        end
    end

end
        

"""
    main(end_population=DEFAULT_FINAL_POPULATION_SIZE)

Run one two-dimensional spatial birth-death simulation and, for retained
outcomes, perform spatial sampling and mutation-burden analysis.

# Arguments
- `end_population`: Target total number of living cells at which growth stops.

# Returns
The return shape depends on the outcome:
- Extinction: `(-1, -1, -1, event_count)`.
- Retained mutant-frequency outcome (or `FITNESS == 0`):
  `(cell_matrix, primary, mut, cell_id, wx, possion_divide, num_divi, mb_matrix)`.
- Other completed outcomes:
  `(cell_matrix, primary, mut, cell_id, wx, possion_divide, num_divi)`.

# Notes
The simulation uses global command-line settings for push radius, driver timing,
passenger-mutation rate, fitness, sample size, and the target mutant-frequency
strata. Lattice coordinates and cell IDs are one-based.

# Side effects
Consumes the global random-number generator, may expand the lattice, prints the
final mutant frequency, and may write sampling results through `plot_scatter`.
"""
function main(end_population=DEFAULT_FINAL_POPULATION_SIZE)
    global seed_value
    # Initialize the grid and birth/death rates
    wx = 20
    cell_matrix = zeros(Int, (wx, wx))
    center = div(wx, 2) + 1  # Julia uses 1-based indexing
    cell_matrix[center, center] = 1 # cell id start from 1
    mutated_id = Set([])
    # Initialize dictionaries properly
    mut = 0
    primary = 1
    index = 0
    cell_x, cell_y = center, center
    initial_cell = Cell(UInt32(0))
    num_divi = 1
    cell_id = []
    push!(cell_id,initial_cell)
    check_if_mutated = 0
    # Main loop
    # Random.seed!(seed_value)
    while mut + primary < end_population
        # if mut == 0 && mut + primary>100
        #     return mut+primary
        # end
        index += 1
        if maximum(abs.([cell_x, cell_y] .- center)) > div(wx, 2) - 3
            cell_matrix, wx = update_wx(cell_matrix, wx)
            center = div(wx, 2) + 1
            # print(cell_matrix)
        end
        event, cell_b_r = reaction(mut, primary)
        # print(cell_b_r,"?",event)
        cell_x, cell_y = random_choose_cell(cell_matrix, cell_b_r,mutated_id)
        # print("!",cell_x,cell_y,"!")
        if event == :divide
            
            empty_cell, nearest_dist, num_empty = find_nearest_empty_lattice_point(
                cell_matrix, cell_x, cell_y, PUSH_RATE)  # Make sure push is defined
            
            if empty_cell[1] == -1
                continue
            end
            
            empty_cell_x, empty_cell_y = empty_cell[1], empty_cell[2]
            if num_empty > 1
                empty_cell_x, empty_cell_y = choose_nearest_empty_lattice_point(cell_matrix, cell_x, cell_y, PUSH_RATE, nearest_dist)
            end
            
            coords = push_direction(cell_x, cell_y, empty_cell_x, empty_cell_y)
            move_cells_along_path(cell_matrix, coords)
            # print("!",coords,"!")
            if mut + primary >= DRIVER_INTRODUCTION_SIZE && cell_b_r == 2 && check_if_mutated == 0
                cell_b_r = 1
                check_if_mutated = 1
                # print("mut!",mut + primary)
            end

            

            if in(cell_matrix[cell_x, cell_y], mutated_id)
                # delete!(mutated_id, cell_matrix[cell_x, cell_y])
                push!(mutated_id, num_divi+1)
            end

            cell_1 = Cell(cell_id[cell_matrix[cell_x, cell_y]], UInt32(num_divi + 1))
            cell_2 = Cell(cell_id[cell_matrix[cell_x, cell_y]], UInt32(num_divi + 2))

            
            push!(cell_id,cell_1)
            push!(cell_id,cell_2)
            num_divi +=1

            
            
            cell_matrix[cell_x, cell_y] = num_divi
             
            num_divi +=1
            # print(cell_matrix)
            mut,primary = new_cell(cell_matrix, coords, mut, primary, cell_b_r, num_divi, mutated_id)
            
            # print(",,,,")
        else event == :death
            # print(cell_b_r)
            if cell_b_r < 2
                mut -=1
                # print(",",cell_matrix[cell_x, cell_y],mut_index)
                delete!(mutated_id, cell_matrix[cell_x, cell_y])
            elseif cell_b_r ==2
                primary -=1
            end
            cell_matrix[cell_x,cell_y] = 0
        end
        
        if mut + primary ==0
            # print("all dead")
            return -1,-1,-1,index
        end
    end
    possion_divide = generate_poisson_values(num_divi,POSSION_MUTATION)
    final_mutant_fraction = mut / end_population
    if should_retain_outcome(final_mutant_fraction, FITNESS)
        gd = plot_scatter(cell_matrix,cell_id,wx, possion_divide,mut,mutated_id,final_mutant_fraction)
        mb_matrix = label_mutation_burden(cell_matrix::AbstractMatrix{Int},cell_id,wx,possion_divide)
        wt_mut = label_cells!(cell_matrix,mutated_id)
        cmap = [:white, :blue, :red]
        
                        
        print("mut frequency = " * string(final_mutant_fraction))
        return cell_matrix, primary, mut, cell_id,wx, possion_divide ,num_divi,mb_matrix
    end
    return cell_matrix, primary, mut, cell_id,wx, possion_divide ,num_divi
end

if abspath(PROGRAM_FILE) == @__FILE__
    @time main(DEFAULT_FINAL_POPULATION_SIZE)
end
