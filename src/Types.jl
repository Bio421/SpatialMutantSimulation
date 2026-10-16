"""One immutable node in a cell lineage tree."""
struct CellLineage
    parent_info::Union{Nothing,CellLineage}
    divide_id::UInt32
    generation::Int
end

"""One squared-Euclidean-distance shell of integer lattice offsets."""
struct EuclideanShell{D}
    distance2::Int
    offsets::Vector{NTuple{D,Int}}
end

"""Mutable spatial and lineage state for one tumour."""
mutable struct TumourState{D}
    lattice::Array{Int,D}
    cell_lineages::Vector{CellLineage}
    mutant_ids::Set{Int}
    primary_count::Int
    mutant_count::Int
    division_count::Int
    event_count::Int
    mutation_weights::Vector{Int}
end

"""Validated growth configuration for a `D`-dimensional tumour."""
struct SimulationConfig{D}
    end_population::Int
    birth_rate::Float64
    death_rate::Float64
    push_radius::Int
    mutant_start_population::Int
    mutation_rate::Float64
    mt_fitness::Float64
    target_fmut::Float64
    fmut_tolerance::Float64
    trigger_mode::Symbol
    cross_min_fraction::Float64
    initial_lattice_side::Int
    max_events::Int

    function SimulationConfig{D}(
        end_population::Int,
        birth_rate::Float64,
        death_rate::Float64,
        push_radius::Int,
        mutant_start_population::Int,
        mutation_rate::Float64,
        mt_fitness::Float64,
        target_fmut::Float64,
        fmut_tolerance::Float64,
        trigger_mode::Symbol,
        cross_min_fraction::Float64,
        initial_lattice_side::Int,
        max_events::Int,
    ) where {D}
        D in (2, 3) || throw(ArgumentError("dimension must be 2 or 3"))
        end_population > 0 || throw(ArgumentError("end_population must be positive"))
        birth_rate >= 0 || throw(ArgumentError("birth_rate must be non-negative"))
        death_rate >= 0 || throw(ArgumentError("death_rate must be non-negative"))
        birth_rate + death_rate > 0 || throw(ArgumentError("at least one event rate must be positive"))
        push_radius > 0 || throw(ArgumentError("push_radius must be positive"))
        mutant_start_population > 0 ||
            throw(ArgumentError("mutant_start_population must be positive"))
        mutation_rate >= 0 || throw(ArgumentError("mutation_rate must be non-negative"))
        0.0 <= target_fmut <= 1.0 ||
            throw(ArgumentError("target_fmut must be in [0, 1]"))
        0.0 <= fmut_tolerance <= 1.0 || throw(ArgumentError(
            "fmut_tolerance must be in [0, 1]",
        ))
        trigger_mode in (:final, :cross) ||
            throw(ArgumentError("trigger_mode must be :final or :cross"))
        0.0 <= cross_min_fraction <= 1.0 ||
            throw(ArgumentError("cross_min_fraction must be in [0, 1]"))
        initial_lattice_side > 0 ||
            throw(ArgumentError("initial_lattice_side must be positive"))
        max_events > 0 || throw(ArgumentError("max_events must be positive"))
        new{D}(
            end_population,
            birth_rate,
            death_rate,
            push_radius,
            mutant_start_population,
            mutation_rate,
            mt_fitness,
            target_fmut,
            fmut_tolerance,
            trigger_mode,
            cross_min_fraction,
            initial_lattice_side,
            max_events,
        )
    end
end

"""Validated spatial-sampling configuration for dimension `D`."""
struct SamplingConfig{D}
    methods::Vector{Symbol}
    sample_shape::NTuple{D,Int}
    random_sample_count::Int
    grid_line_counts::Vector{Int}
    minimum_occupancy::Float64
    max_attempts::Int
    mutation_filter::Union{Nothing,Float64}
    distance_bin_width::Float64

    function SamplingConfig{D}(
        methods::Vector{Symbol},
        sample_shape::NTuple{D,Int},
        random_sample_count::Int,
        grid_line_counts::Vector{Int},
        minimum_occupancy::Float64,
        max_attempts::Int,
        mutation_filter::Union{Nothing,Float64},
        distance_bin_width::Float64,
    ) where {D}
        D in (2, 3) || throw(ArgumentError("dimension must be 2 or 3"))
        allowed_methods = (:random, :grid, :margin)
        isempty(methods) && throw(ArgumentError("at least one sampling method is required"))
        all(method -> method in allowed_methods, methods) || throw(ArgumentError(
            "methods must contain only :random, :grid, and :margin",
        ))
        length(unique(methods)) == length(methods) ||
            throw(ArgumentError("sampling methods must be unique"))
        all(>(0), sample_shape) || throw(ArgumentError("sample axes must be positive"))
        random_sample_count > 0 ||
            throw(ArgumentError("random_sample_count must be positive"))
        isempty(grid_line_counts) && throw(ArgumentError("grid_line_counts cannot be empty"))
        all(>(0), grid_line_counts) ||
            throw(ArgumentError("grid_line_counts must be positive"))
        length(unique(grid_line_counts)) == length(grid_line_counts) ||
            throw(ArgumentError("grid_line_counts must be unique"))
        0.0 <= minimum_occupancy <= 1.0 ||
            throw(ArgumentError("minimum_occupancy must be in [0, 1]"))
        max_attempts > 0 || throw(ArgumentError("max_attempts must be positive"))
        if mutation_filter !== nothing
            0.0 <= mutation_filter <= 1.0 ||
                throw(ArgumentError("mutation_filter must be in [0, 1] or nothing"))
        end
        distance_bin_width > 0 ||
            throw(ArgumentError("distance_bin_width must be positive"))
        new{D}(
            copy(methods),
            sample_shape,
            random_sample_count,
            copy(grid_line_counts),
            minimum_occupancy,
            max_attempts,
            mutation_filter,
            distance_bin_width,
        )
    end
end

"""Persistence options for one tumour result."""
struct OutputConfig
    root::String
    save_pairs::Bool
    save_summary::Bool
    save_state::Bool
    make_plots::Bool
    overwrite::Bool

    function OutputConfig(
        root::String,
        save_pairs::Bool,
        save_summary::Bool,
        save_state::Bool,
        make_plots::Bool,
        overwrite::Bool,
    )
        isempty(strip(root)) && throw(ArgumentError("output root cannot be empty"))
        new(root, save_pairs, save_summary, save_state, make_plots, overwrite)
    end
end

"""Publication-plot formatting options."""
struct PlottingConfig
    formats::Vector{Symbol}
    dpi::Int
    show_sampling::Bool

    function PlottingConfig(formats::Vector{Symbol}, dpi::Int, show_sampling::Bool)
        isempty(formats) && throw(ArgumentError("at least one plot format is required"))
        length(unique(formats)) == length(formats) ||
            throw(ArgumentError("plot formats must be unique"))
        all(format -> format in (:pdf, :png, :svg), formats) ||
            throw(ArgumentError("plot formats must be PDF, PNG, or SVG"))
        dpi > 0 || throw(ArgumentError("plotting dpi must be positive"))
        new(copy(formats), dpi, show_sampling)
    end
end

"""All settings needed to generate and sample exactly one tumour."""
struct RunConfig{D}
    simulation::SimulationConfig{D}
    sampling::SamplingConfig{D}
    output::OutputConfig
    plotting::PlottingConfig
    master_seed::UInt64
    rng_policy::Symbol

    function RunConfig{D}(
        simulation::SimulationConfig{D},
        sampling::SamplingConfig{D},
        output::OutputConfig,
        plotting::PlottingConfig,
        master_seed::UInt64,
        rng_policy::Symbol,
    ) where {D}
        rng_policy in (:split, :legacy_2d, :legacy_3d) || throw(ArgumentError(
            "rng_policy must be :split, :legacy_2d, or :legacy_3d",
        ))
        new{D}(simulation, sampling, output, plotting, master_seed, rng_policy)
    end
end

"""One external child-process job for a single tumour."""
struct BatchJob
    config_path::String
    tumour_id::Int

    function BatchJob(config_path::String, tumour_id::Int)
        isempty(strip(config_path)) && throw(ArgumentError("config_path cannot be empty"))
        tumour_id > 0 || throw(ArgumentError("tumour_id must be positive"))
        new(config_path, tumour_id)
    end
end

"""External batch-launcher configuration; it does not aggregate tumours."""
struct BatchConfig
    jobs::Vector{BatchJob}
    max_parallel::Int

    function BatchConfig(jobs::Vector{BatchJob}, max_parallel::Int)
        isempty(jobs) && throw(ArgumentError("batch jobs cannot be empty"))
        max_parallel > 0 || throw(ArgumentError("max_parallel must be positive"))
        identities = [(normpath(job.config_path), job.tumour_id) for job in jobs]
        length(unique(identities)) == length(identities) || throw(ArgumentError(
            "batch tumour IDs must be unique within each resolved config path",
        ))
        all(job -> isfile(job.config_path), jobs) ||
            throw(ArgumentError("every batch config_path must exist"))
        new(copy(jobs), max_parallel)
    end
end

"""One accepted spatial sample and its mutation data."""
struct SampleRecord{D}
    id::Int
    level::Int
    center::NTuple{D,Int}
    indices::CartesianIndices{D}
    mutation_ids::Set{Int}
    mutant_fraction::Float64
    occupied::Int
    occupancy::Float64
end

"""One pair of spatial samples with raw Euclidean distance and weighted JI."""
struct PairRecord{D}
    level::Int
    sample_i::Int
    sample_j::Int
    center_i::NTuple{D,Int}
    center_j::NTuple{D,Int}
    distance::Float64
    ji::Union{Missing,Float64}
    empty_union::Bool
    sample_mut_frac_i::Float64
    sample_mut_frac_j::Float64
end

"""Failure to obtain the requested number of valid samples without relaxing the sampling rules."""
struct IncompleteSamplingError <: Exception
    method::Symbol
    requested::Int
    placed::Int
    reason::String
end

function Base.showerror(io::IO, error::IncompleteSamplingError)
    print(
        io,
        error.method,
        " sampling requested ",
        error.requested,
        " samples but placed ",
        error.placed,
        ": ",
        error.reason,
    )
end

"""Result of running one sampling method once on one tumour."""
struct SamplingResult{D}
    method::Symbol
    status::Symbol
    requested::Int
    samples::Vector{SampleRecord{D}}
    pairs::Vector{PairRecord{D}}
    attempts::Int
    seed::UInt64
    reason::Union{Nothing,String}
end

"""Growth result for one tumour, including explicit extinction status."""
struct SimulationResult{D}
    status::Symbol
    state::TumourState{D}
    realized_fmut::Union{Missing,Float64}
    target_fmut::Float64
    population::Int
    iterations::Int
    seed::UInt64
    reason::Union{Nothing,String}
end

"""Complete result for one tumour and its zero or more sampling outputs."""
struct RunResult{D}
    tumour_id::Int
    simulation::SimulationResult{D}
    sampling::Dict{Symbol,SamplingResult{D}}
    config::RunConfig{D}
end
