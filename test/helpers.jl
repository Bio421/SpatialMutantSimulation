function small_simulation_config(
    ::Val{D};
    end_population::Int=400,
    push_radius::Int=5,
    target_fmut::Float64=0.7,
    mt_fitness::Float64=0.5,
    fmut_tolerance::Float64=0.02,
    max_events::Int=100_000,
) where {D}
    return SimulationConfig{D}(
        end_population,
        1.0,
        0.2,
        push_radius,
        min(100, end_population),
        10.0,
        mt_fitness,
        target_fmut,
        fmut_tolerance,
        :final,
        0.33,
        20,
        max_events,
    )
end

function extinction_config(::Val{D}) where {D}
    return SimulationConfig{D}(
        10,
        0.0,
        1.0,
        1,
        1,
        0.0,
        0.0,
        0.5,
        0.5,
        :final,
        0.0,
        20,
        10,
    )
end

function filled_state(::Val{D}, dimensions::NTuple{D,Int}) where {D}
    root = CellLineage(nothing, UInt32(0), 1)
    lattice = fill(1, dimensions)
    return TumourState{D}(
        lattice,
        CellLineage[root],
        Set{Int}(),
        length(lattice),
        0,
        1,
        0,
        [1],
    )
end

function synthetic_tumour_2d()
    root = CellLineage(nothing, UInt32(0), 1)
    rare = CellLineage(root, UInt32(99), 2)
    lattice = fill(1, 10, 10)
    lattice[1, 1] = 2
    return TumourState{2}(
        lattice,
        CellLineage[root, rare],
        Set{Int}(),
        100,
        0,
        99,
        0,
        ones(Int, 99),
    )
end

function small_run_config(
    ::Val{D};
    output_root::String="results/test",
    make_plots::Bool=false,
) where {D}
    simulation = small_simulation_config(
        Val(D);
        end_population=40,
        push_radius=2,
        target_fmut=0.5,
        fmut_tolerance=0.5,
        max_events=10_000,
    )
    # The 40-cell fixture must physically support four disjoint samples.
    shape = D == 2 ? (2, 2) : (2, 2, 2)
    sampling = SamplingConfig{D}(
        [:random, :grid, :margin],
        shape,
        4,
        [2],
        0.50,
        2_000,
        nothing,
        5.0,
    )
    output = OutputConfig(output_root, true, true, true, make_plots, false)
    plotting = PlottingConfig([:pdf, :png], 150, true)
    return RunConfig{D}(
        simulation,
        sampling,
        output,
        plotting,
        UInt64(20260826),
        :split,
    )
end

function synthetic_run_result_with_zero_ji()
    config = small_run_config(Val(2))
    state = filled_state(Val(2), (8, 8))
    state.mutation_weights = [2, 3]
    simulation = SimulationResult{2}(
        :complete,
        state,
        0.0,
        config.simulation.target_fmut,
        64,
        100,
        UInt64(101),
        nothing,
    )
    first_region = CartesianIndices((1:2, 1:2))
    second_region = CartesianIndices((5:6, 1:2))
    samples = SampleRecord{2}[
        SampleRecord{2}(1, 2, (2, 2), first_region, Set([1]), 0.0, 4, 1.0),
        SampleRecord{2}(2, 2, (6, 2), second_region, Set([2]), 0.0, 4, 1.0),
    ]
    pairs = pair_records(samples, state.mutation_weights)
    sampling = Dict{Symbol,SamplingResult{2}}()
    for (index, method) in enumerate(config.sampling.methods)
        sampling[method] = SamplingResult{2}(
            method,
            :complete,
            2,
            copy(samples),
            copy(pairs),
            2,
            UInt64(200 + index),
            nothing,
        )
    end
    return RunResult{2}(1, simulation, sampling, config)
end

function synthetic_extinct_run()
    config = small_run_config(Val(2))
    state = initialize_tumour(config.simulation)
    state.lattice .= 0
    state.primary_count = 0
    state.event_count = 1
    simulation = SimulationResult{2}(
        :extinct,
        state,
        missing,
        config.simulation.target_fmut,
        0,
        1,
        UInt64(7),
        "tumour became extinct",
    )
    return RunResult{2}(1, simulation, Dict{Symbol,SamplingResult{2}}(), config)
end
