using CSV
using DataFrames
using JLD2
using Printf
using Statistics
using TOML

"""Return the schema-stable directory for one condition and tumour ID."""
function condition_tumour_dir(
    result::RunResult{D},
    output::OutputConfig=result.config.output,
) where {D}
    simulation = result.config.simulation
    return joinpath(
        output.root,
        "dimension_$(D)d",
        "p_$(simulation.push_radius)",
        @sprintf("fmut_%.2f", simulation.target_fmut),
        @sprintf("tumour_%04d", result.tumour_id),
    )
end

"""Return schema-stable `x`, `y`, and optional `z` columns for coordinate `center`."""
function coordinate_columns(center::NTuple{D,Int}) where {D}
    return (
        x=center[1],
        y=center[2],
        z=D == 3 ? center[3] : missing,
    )
end

"""Convert one method's sample records to a stable tabular schema."""
function samples_dataframe(result::RunResult{D}, method::Symbol) where {D}
    sampling = result.sampling[method]
    config = result.config
    table = DataFrame(
        dimension=Int[],
        p=Int[],
        target_fmut=Float64[],
        tumour_id=Int[],
        method=Symbol[],
        level=Int[],
        sample_id=Int[],
        x=Int[],
        y=Int[],
        z=Union{Missing,Int}[],
        occupied=Int[],
        occupancy=Float64[],
        sample_mut_frac=Float64[],
        mutation_ids=String[],
        mutation_filter=Union{Missing,Float64}[],
        sampling_seed=UInt64[],
    )
    for sample in sampling.samples
        coordinate = coordinate_columns(sample.center)
        push!(table, (
            D,
            config.simulation.push_radius,
            config.simulation.target_fmut,
            result.tumour_id,
            method,
            sample.level,
            sample.id,
            coordinate.x,
            coordinate.y,
            coordinate.z,
            sample.occupied,
            sample.occupancy,
            sample.mutant_fraction,
            join(sort!(collect(sample.mutation_ids)), ";"),
            config.sampling.mutation_filter === nothing ? missing :
                config.sampling.mutation_filter,
            sampling.seed,
        ))
    end
    return table
end

"""Convert one method's pair records to a stable raw-distance/JI schema."""
function pairs_dataframe(result::RunResult{D}, method::Symbol) where {D}
    sampling = result.sampling[method]
    config = result.config
    table = DataFrame(
        dimension=Int[],
        p=Int[],
        target_fmut=Float64[],
        tumour_id=Int[],
        method=Symbol[],
        level=Int[],
        sample_i=Int[],
        sample_j=Int[],
        x_i=Int[],
        y_i=Int[],
        z_i=Union{Missing,Int}[],
        x_j=Int[],
        y_j=Int[],
        z_j=Union{Missing,Int}[],
        distance=Float64[],
        ji=Union{Missing,Float64}[],
        empty_union=Bool[],
        sample_mut_frac_i=Float64[],
        sample_mut_frac_j=Float64[],
        tumour_fmut=Union{Missing,Float64}[],
        mutation_filter=Union{Missing,Float64}[],
        sampling_seed=UInt64[],
    )
    for pair in sampling.pairs
        first_coordinate = coordinate_columns(pair.center_i)
        second_coordinate = coordinate_columns(pair.center_j)
        push!(table, (
            D,
            config.simulation.push_radius,
            config.simulation.target_fmut,
            result.tumour_id,
            method,
            pair.level,
            pair.sample_i,
            pair.sample_j,
            first_coordinate.x,
            first_coordinate.y,
            first_coordinate.z,
            second_coordinate.x,
            second_coordinate.y,
            second_coordinate.z,
            pair.distance,
            pair.ji,
            pair.empty_union,
            pair.sample_mut_frac_i,
            pair.sample_mut_frac_j,
            result.simulation.realized_fmut,
            config.sampling.mutation_filter === nothing ? missing :
                config.sampling.mutation_filter,
            sampling.seed,
        ))
    end
    return table
end

"""
    summarize_pairs(table; bin_width)

Summarize weighted JI in unchanged raw-distance bins. True zeros remain numeric;
only `missing` empty-union JI values are excluded from numeric aggregates.
"""
function summarize_pairs(table::DataFrame; bin_width::Real)
    bin_width > 0 || throw(ArgumentError("bin_width must be positive"))
    output = DataFrame(
        method=Symbol[],
        level=Int[],
        bin_start=Float64[],
        n_pairs=Int[],
        n_valid_ji=Int[],
        n_empty_union=Int[],
        mean_ji=Union{Missing,Float64}[],
        median_ji=Union{Missing,Float64}[],
        q05_ji=Union{Missing,Float64}[],
        q95_ji=Union{Missing,Float64}[],
    )
    nrow(table) == 0 && return output
    work = copy(table)
    work.bin_start = floor.(work.distance ./ bin_width) .* Float64(bin_width)
    for group in groupby(work, [:method, :level, :bin_start]; sort=true)
        valid = collect(skipmissing(group.ji))
        has_valid = !isempty(valid)
        push!(output, (
            first(group.method),
            first(group.level),
            first(group.bin_start),
            nrow(group),
            length(valid),
            count(identity, group.empty_union),
            has_valid ? mean(valid) : missing,
            has_valid ? median(valid) : missing,
            has_valid ? quantile(valid, 0.05) : missing,
            has_valid ? quantile(valid, 0.95) : missing,
        ))
    end
    return output
end

"""Publish one file atomically on the destination filesystem."""
function atomic_publish(writer::Function, final_path::AbstractString)
    mkpath(dirname(final_path))
    temporary, handle = mktemp(dirname(final_path); cleanup=false)
    close(handle)
    try
        writer(temporary)
        mv(temporary, final_path; force=false)
    catch
        isfile(temporary) && rm(temporary)
        rethrow()
    end
    return final_path
end

"""Write `table` to CSV at `path` atomically, optionally using gzip `compress`."""
function write_csv_atomic(path::AbstractString, table::DataFrame; compress::Bool=false)
    return atomic_publish(path) do temporary
        CSV.write(temporary, table; compress=compress)
    end
end

"""Return TOML-compatible metadata for one tumour and relative `figure_paths`."""
function metadata_dict(
    result::RunResult{D};
    figure_paths::Vector{String}=String[],
) where {D}
    simulation = result.config.simulation
    sampling = result.config.sampling
    return Dict{String,Any}(
        "package_version" => string(VERSION),
        "julia_version" => string(Base.VERSION),
        "dimension" => D,
        "tumour_id" => result.tumour_id,
        "status" => string(result.simulation.status),
        "reason" => something(result.simulation.reason, "none"),
        "population" => result.simulation.population,
        "iterations" => result.simulation.iterations,
        "realized_fmut" => ismissing(result.simulation.realized_fmut) ?
            "missing" : result.simulation.realized_fmut,
        "target_fmut" => simulation.target_fmut,
        "p" => simulation.push_radius,
        "master_seed" => string(result.config.master_seed),
        "growth_seed" => string(result.simulation.seed),
        "rng_policy" => string(result.config.rng_policy),
        "sampling_methods" => string.(sampling.methods),
        "method_execution_count" => 1,
        "mutation_filter" => sampling.mutation_filter === nothing ?
            "none" : sampling.mutation_filter,
        "raw_distance" => "euclidean_lattice",
        "distance_definition" => "raw Euclidean lattice distance",
        "ji_definition" => "Poisson-mutation-burden-weighted Jaccard index",
        "figure_paths" => figure_paths,
    )
end

"""Convert one `RunResult{D}` to the one-row tumour-summary table."""
function tumour_summary_dataframe(result::RunResult{D}) where {D}
    return DataFrame(
        dimension=[D],
        p=[result.config.simulation.push_radius],
        target_fmut=[result.config.simulation.target_fmut],
        tumour_id=[result.tumour_id],
        status=[result.simulation.status],
        population=[result.simulation.population],
        iterations=[result.simulation.iterations],
        primary_count=[result.simulation.state.primary_count],
        mutant_count=[result.simulation.state.mutant_count],
        tumour_fmut=Union{Missing,Float64}[result.simulation.realized_fmut],
        reason=[something(result.simulation.reason, "")],
    )
end

"""
    save_results(result, output=result.config.output) -> String

Atomically publish one tumour's files. Extinct, rejected, and failed tumours
write metadata and tumour summary only; no sampling or JI files are created.
`run_metadata.toml` is always published last as the completion marker.
Incomplete diagnostic sampling results are rejected before any files are
created or an existing output directory is replaced.
"""
function save_results(
    result::RunResult,
    output::OutputConfig=result.config.output,
)
    for sampling in values(result.sampling)
        if sampling.status !== :complete || length(sampling.samples) != sampling.requested
            throw(IncompleteSamplingError(
                sampling.method, sampling.requested, length(sampling.samples),
                something(sampling.reason, "refusing to publish incomplete sampling"),
            ))
        end
    end
    directory = condition_tumour_dir(result, output)
    if isdir(directory) && !isempty(readdir(directory))
        output.overwrite || throw(ArgumentError(
            "result directory already exists and overwrite=false: $directory",
        ))
        root = abspath(output.root)
        destination = abspath(directory)
        startswith(destination, root * Base.Filesystem.path_separator) || throw(
            ArgumentError("refusing to overwrite a path outside output.root"),
        )
        rm(directory; recursive=true)
    end
    mkpath(directory)
    figure_paths = String[]

    write_csv_atomic(
        joinpath(directory, "tumour_summary.csv"),
        tumour_summary_dataframe(result),
    )
    if output.save_state
        atomic_publish(joinpath(directory, "tumour_state.jld2")) do temporary
            JLD2.jldsave(temporary; state=result.simulation.state)
        end
    end

    if result.simulation.status === :complete
        all_pairs = DataFrame[]
        for method in result.config.sampling.methods
            haskey(result.sampling, method) || continue
            samples = samples_dataframe(result, method)
            pairs = pairs_dataframe(result, method)
            write_csv_atomic(
                joinpath(directory, "$(method)_samples.csv.gz"),
                samples;
                compress=true,
            )
            if output.save_pairs
                write_csv_atomic(
                    joinpath(directory, "$(method)_pairs.csv.gz"),
                    pairs;
                    compress=true,
                )
            end
            push!(all_pairs, pairs)
        end
        if output.save_summary
            combined = isempty(all_pairs) ? DataFrame() : vcat(all_pairs...)
            summary = isempty(all_pairs) ? DataFrame() : summarize_pairs(
                combined;
                bin_width=result.config.sampling.distance_bin_width,
            )
            write_csv_atomic(joinpath(directory, "sampling_summary.csv"), summary)
        end
        if output.make_plots
            figure = plot_tumour(
                result.simulation.state,
                result.config.plotting;
                output_dir=directory,
                prefix="tumour",
            )
            append!(figure_paths, basename.(figure.paths))
        end
    end

    atomic_publish(joinpath(directory, "run_metadata.toml")) do temporary
        open(temporary, "w") do io
            TOML.print(io, metadata_dict(result; figure_paths=figure_paths); sorted=true)
        end
    end
    return directory
end

"""Return whether all files required by this run status are present."""
function outputs_complete(
    result::RunResult,
    output::OutputConfig=result.config.output,
)
    directory = condition_tumour_dir(result, output)
    required = ["tumour_summary.csv", "run_metadata.toml"]
    output.save_state && push!(required, "tumour_state.jld2")
    if result.simulation.status === :complete
        output.save_summary && push!(required, "sampling_summary.csv")
        for method in result.config.sampling.methods
            push!(required, "$(method)_samples.csv.gz")
            output.save_pairs && push!(required, "$(method)_pairs.csv.gz")
        end
        if output.make_plots
            append!(required, ["tumour.$format" for format in result.config.plotting.formats])
        end
    end
    return all(name -> isfile(joinpath(directory, name)), required)
end
