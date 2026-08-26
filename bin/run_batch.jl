using ArgParse
using CSV
using DataFrames
using SpatialTumorGrowth

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const SINGLE_RUNNER = joinpath(@__DIR__, "run_simulation.jl")

function resolve_batch_path(path::AbstractString)
    isabspath(path) && return normpath(path)
    local_path = abspath(path)
    isfile(local_path) && return local_path
    return normpath(joinpath(PROJECT_ROOT, path))
end

function parse_cli()
    settings = ArgParseSettings(description="Launch independent one-tumour child processes.")
    @add_arg_table! settings begin
        "--batch-config"
            help = "External batch TOML configuration"
            required = true
            dest_name = "batch_config"
        "--output-root"
            help = "Optional output-root override passed to every child"
            default = nothing
            dest_name = "output_root"
        "--max-parallel"
            help = "Optional maximum number of concurrent child processes"
            arg_type = Int
            default = 0
            dest_name = "max_parallel"
        "--validate-only"
            help = "Print child commands without starting them"
            action = :store_true
            dest_name = "validate_only"
    end
    return parse_args(settings)
end

function child_command(job::BatchJob, output_root)
    julia = Base.julia_cmd()
    command = `$julia --project=$PROJECT_ROOT $SINGLE_RUNNER --config $(job.config_path) --tumour-id $(job.tumour_id)`
    output_root === nothing || (command = `$command --output-root $output_root`)
    return command
end

function completed_child!(active, results)
    index = findfirst(item -> process_exited(item.process), active)
    index === nothing && return false
    item = active[index]
    wait(item.process)
    text = isfile(item.log_path) ? read(item.log_path, String) : ""
    status_match = match(r"FINAL_STATUS=([A-Za-z_]+)", text)
    status = status_match === nothing ? "process_error" : status_match.captures[1]
    push!(results, (
        item.job_index,
        item.job.tumour_id,
        item.job.config_path,
        item.process.exitcode,
        status,
        item.log_path,
    ))
    deleteat!(active, index)
    return true
end

function main()
    arguments = parse_cli()
    batch_path = resolve_batch_path(arguments["batch_config"])
    batch = load_batch_config(batch_path)
    max_parallel = arguments["max_parallel"] > 0 ?
                   arguments["max_parallel"] : batch.max_parallel
    max_parallel > 0 || throw(ArgumentError("max_parallel must be positive"))
    output_root = arguments["output_root"] === nothing ? nothing :
                  abspath(arguments["output_root"])

    println("VALID external_batch jobs=$(length(batch.jobs)) max_parallel=$max_parallel")
    for job in batch.jobs
        command = child_command(job, output_root)
        println("child tumour_id=$(job.tumour_id) config=$(job.config_path) command=$(command)")
    end
    arguments["validate_only"] && return 0

    status_root = output_root === nothing ? joinpath(PROJECT_ROOT, "batch_status") : output_root
    log_root = joinpath(status_root, "logs")
    mkpath(log_root)
    active = NamedTuple[]
    results = DataFrame(
        job_index=Int[],
        tumour_id=Int[],
        config_path=String[],
        exit_code=Int[],
        status=String[],
        log_path=String[],
    )

    for (job_index, job) in enumerate(batch.jobs)
        while length(active) >= max_parallel
            completed_child!(active, results) || sleep(0.1)
        end
        log_path = joinpath(log_root, "job_$(job_index)_tumour_$(job.tumour_id).log")
        command = child_command(job, output_root)
        process = open(log_path, "w") do io
            run(pipeline(command; stdout=io, stderr=io); wait=false)
        end
        push!(active, (
            job_index=job_index,
            job=job,
            process=process,
            log_path=log_path,
        ))
    end
    while !isempty(active)
        completed_child!(active, results) || sleep(0.1)
    end
    sort!(results, :job_index)
    CSV.write(joinpath(status_root, "batch_status.csv"), results)
    return all(==(0), results.exit_code) ? 0 : 1
end

exit(main())
