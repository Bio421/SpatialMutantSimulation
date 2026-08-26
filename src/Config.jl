using TOML

"""Validate an already constructed tumour-growth configuration."""
validate(config::SimulationConfig) = config

"""Validate an already constructed spatial-sampling configuration."""
validate(config::SamplingConfig) = config

"""Validate a single-tumour run configuration and return it unchanged."""
function validate(config::RunConfig{D}) where {D}
    config.rng_policy in (:split, :legacy_2d, :legacy_3d) ||
        throw(ArgumentError("invalid rng_policy"))
    return config
end

"""Validate an external batch configuration and return it unchanged."""
function validate(config::BatchConfig)
    config.max_parallel > 0 || throw(ArgumentError("max_parallel must be positive"))
    all(job -> job.tumour_id > 0 && isfile(job.config_path), config.jobs) ||
        throw(ArgumentError("batch jobs must have positive IDs and existing config paths"))
    return config
end

"""Parse `value` as `nothing` or a within-sample frequency threshold in `[0,1]`."""
function _mutation_filter(value)
    if value isa AbstractString
        lowercase(strip(value)) == "none" || throw(ArgumentError(
            "sampling.mutation_filter must be \"none\" or a number in [0, 1]",
        ))
        return nothing
    elseif value isa Real
        return Float64(value)
    end
    throw(ArgumentError(
        "sampling.mutation_filter must be \"none\" or a number in [0, 1]",
    ))
end

"""Construct a validated `RunConfig{D}` from parsed TOML `raw`; `path` identifies its source."""
function _load_config(::Val{D}, raw::AbstractDict, path::AbstractString) where {D}
    simulation_raw = raw["simulation"]
    sampling_raw = raw["sampling"]
    output_raw = raw["output"]
    plotting_raw = raw["plotting"]

    simulation = SimulationConfig{D}(
        Int(simulation_raw["end_population"]),
        Float64(simulation_raw["birth_rate"]),
        Float64(simulation_raw["death_rate"]),
        Int(simulation_raw["push_radius"]),
        Int(simulation_raw["mutant_start_population"]),
        Float64(simulation_raw["mutation_rate"]),
        Float64(simulation_raw["mt_fitness"]),
        Float64(simulation_raw["target_fmut"]),
        Float64(simulation_raw["fmut_tolerance"]),
        Symbol(simulation_raw["trigger_mode"]),
        Float64(simulation_raw["cross_min_fraction"]),
        Int(simulation_raw["initial_lattice_side"]),
        Int(simulation_raw["max_events"]),
    )

    shape_values = sampling_raw["sample_shape"]
    length(shape_values) == D || throw(DimensionMismatch(
        "sampling.sample_shape must contain $D axes for $(D)D",
    ))
    sample_shape = ntuple(index -> Int(shape_values[index]), D)
    sampling = SamplingConfig{D}(
        Symbol.(String.(sampling_raw["methods"])),
        sample_shape,
        Int(sampling_raw["random_sample_count"]),
        Int.(sampling_raw["grid_line_counts"]),
        Float64(sampling_raw["minimum_occupancy"]),
        Int(sampling_raw["max_attempts"]),
        _mutation_filter(sampling_raw["mutation_filter"]),
        Float64(sampling_raw["distance_bin_width"]),
    )

    output = OutputConfig(
        String(output_raw["root"]),
        Bool(output_raw["save_pairs"]),
        Bool(output_raw["save_summary"]),
        Bool(output_raw["save_state"]),
        Bool(output_raw["make_plots"]),
        Bool(output_raw["overwrite"]),
    )
    plotting = PlottingConfig(
        Symbol.(String.(plotting_raw["formats"])),
        Int(plotting_raw["dpi"]),
        Bool(plotting_raw["show_sampling"]),
    )

    master_seed = UInt64(simulation_raw["master_seed"])
    rng_policy = Symbol(get(simulation_raw, "rng_policy", "split"))
    return validate(RunConfig{D}(
        simulation,
        sampling,
        output,
        plotting,
        master_seed,
        rng_policy,
    ))
end

"""
    load_config(path) -> RunConfig

Parse and validate one TOML configuration describing exactly one tumour.
"""
function load_config(path::AbstractString)
    raw = TOML.parsefile(path)
    dimension = Int(raw["simulation"]["dimension"])
    dimension in (2, 3) || throw(ArgumentError("simulation.dimension must be 2 or 3"))
    return dimension == 2 ? _load_config(Val(2), raw, path) :
                            _load_config(Val(3), raw, path)
end

"""
    load_batch_config(path) -> BatchConfig

Parse an external child-process job list. Each job points to a single-tumour
configuration and has one positive tumour identifier.
"""
function load_batch_config(path::AbstractString)
    raw = TOML.parsefile(path)
    base = dirname(abspath(path))
    jobs = BatchJob[]
    for entry in raw["jobs"]
        candidate = String(entry["config_path"])
        resolved = isabspath(candidate) ? normpath(candidate) : normpath(joinpath(base, candidate))
        push!(jobs, BatchJob(resolved, Int(entry["tumour_id"])))
    end
    max_parallel = Int(get(raw, "max_parallel", get(
        get(raw, "batch", Dict{String,Any}()),
        "max_parallel",
        1,
    )))
    return validate(BatchConfig(jobs, max_parallel))
end
