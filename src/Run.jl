using Random

const METHOD_SEED_CODE = Dict(
    :growth => 0,
    :random => 1,
    :grid => 2,
    :margin => 3,
)

"""
    method_seed(config, tumour_id, method) -> UInt64

Derive a stable independent seed for one tumour's growth or one of its three
sampling methods.
"""
function method_seed(
    config::RunConfig,
    tumour_id::Integer,
    method::Symbol,
)
    tumour_id > 0 || throw(ArgumentError("tumour_id must be positive"))
    haskey(METHOD_SEED_CODE, method) || throw(ArgumentError("unknown method $method"))
    target_code = round(Int, config.simulation.target_fmut * 10_000)
    return derive_seed(
        config.master_seed,
        config.simulation.push_radius,
        target_code,
        tumour_id,
        METHOD_SEED_CODE[method],
    )
end

"""Seed and return Julia's legacy default RNG for one `tumour_id`; this mutates global RNG state."""
function legacy_growth_rng(config::RunConfig, tumour_id::Integer)
    seed = tumour_id == 1 ? config.master_seed : derive_seed(config.master_seed, tumour_id)
    Random.seed!(UInt32(seed % UInt64(typemax(UInt32))))
    return seed, Random.default_rng()
end

"""
    run_tumour(config; tumour_id) -> RunResult

Generate exactly one tumour and, only when accepted, run each enabled sampling
method exactly once. The function never retries extinction/rejection, fills a
quota, or constructs a multi-tumour collection.
"""
function run_tumour(config::RunConfig{D}; tumour_id::Integer) where {D}
    tumour_id > 0 || throw(ArgumentError("tumour_id must be positive"))
    validate(config)
    growth_seed, growth_rng = if config.rng_policy === :split
        seed = method_seed(config, tumour_id, :growth)
        (seed, MersenneTwister(seed))
    else
        legacy_growth_rng(config, tumour_id)
    end
    simulation = run_simulation(
        config.simulation;
        rng=growth_rng,
        seed=growth_seed,
    )
    sampling = Dict{Symbol,SamplingResult{D}}()
    if simulation.status === :complete
        for method in config.sampling.methods
            sampling_seed = method_seed(config, tumour_id, method)
            sampling_rng = config.rng_policy === :split ?
                           MersenneTwister(sampling_seed) : growth_rng
            sampling[method] = sample_tumour(
                simulation.state,
                method,
                config.sampling;
                rng=sampling_rng,
                seed=sampling_seed,
            )
        end
    end
    return RunResult{D}(Int(tumour_id), simulation, sampling, config)
end
