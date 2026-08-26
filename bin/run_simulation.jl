using ArgParse
using Printf
using SpatialTumorGrowth

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))

function resolve_input_path(path::AbstractString)
    isabspath(path) && return normpath(path)
    local_path = abspath(path)
    isfile(local_path) && return local_path
    return normpath(joinpath(PROJECT_ROOT, path))
end

function override_output(
    config::RunConfig{D},
    output_root,
    overwrite::Bool,
) where {D}
    original = config.output
    root = output_root === nothing ? original.root : abspath(String(output_root))
    output = OutputConfig(
        root,
        original.save_pairs,
        original.save_summary,
        original.save_state,
        original.make_plots,
        overwrite || original.overwrite,
    )
    return RunConfig{D}(
        config.simulation,
        config.sampling,
        output,
        config.plotting,
        config.master_seed,
        config.rng_policy,
    )
end

function parse_cli()
    settings = ArgParseSettings(description="Run exactly one spatial tumour.")
    @add_arg_table! settings begin
        "--config"
            help = "Single-tumour TOML configuration"
            required = true
        "--tumour-id"
            help = "Positive independent tumour identifier"
            arg_type = Int
            default = 1
            dest_name = "tumour_id"
        "--output-root"
            help = "Optional output-root override"
            default = nothing
            dest_name = "output_root"
        "--validate-only"
            help = "Validate and print the resolved one-tumour plan"
            action = :store_true
            dest_name = "validate_only"
        "--overwrite"
            help = "Allow replacement of this tumour's existing output directory"
            action = :store_true
    end
    return parse_args(settings)
end

function main()
    arguments = parse_cli()
    tumour_id = arguments["tumour_id"]
    tumour_id > 0 || throw(ArgumentError("tumour_id must be positive"))
    config_path = resolve_input_path(arguments["config"])
    config = load_config(config_path)
    config = override_output(config, arguments["output_root"], arguments["overwrite"])

    if arguments["validate_only"]
        mutation_filter = config.sampling.mutation_filter === nothing ?
                          "none" : string(config.sampling.mutation_filter)
        println("VALID single_tumour")
        println("dimension=$(length(config.sampling.sample_shape))")
        println("N=$(config.simulation.end_population)")
        println("p=$(config.simulation.push_radius)")
        println("target_fmut=$(config.simulation.target_fmut)")
        println("tumour_id=$tumour_id")
        println("methods=$(join(string.(config.sampling.methods), ','))")
        println("mutation_filter=$mutation_filter")
        println("output_root=$(abspath(config.output.root))")
        return 0
    end

    result = run_tumour(config; tumour_id=tumour_id)
    directory = save_results(result, config.output)
    println("FINAL_STATUS=$(result.simulation.status)")
    println("OUTPUT_DIRECTORY=$directory")
    return 0
end

exit(main())
