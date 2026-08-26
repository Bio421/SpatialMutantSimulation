using CSV
using DataFrames
using TOML

@testset "pair schema preserves zero and dimension" begin
    run = synthetic_run_result_with_zero_ji()
    table = pairs_dataframe(run, :grid)
    required = Set([
        :dimension,
        :p,
        :target_fmut,
        :tumour_id,
        :method,
        :level,
        :sample_i,
        :sample_j,
        :x_i,
        :y_i,
        :z_i,
        :x_j,
        :y_j,
        :z_j,
        :distance,
        :ji,
        :empty_union,
        :sample_mut_frac_i,
        :sample_mut_frac_j,
        :tumour_fmut,
        :mutation_filter,
        :sampling_seed,
    ])
    @test required ⊆ Set(propertynames(table))
    @test any(==(0.0), skipmissing(table.ji))
    @test all(ismissing, table.z_i[table.dimension .== 2])
    @test :normalized_distance ∉ propertynames(table)
end

@testset "configured figures are saved and recorded" begin
    root = mktempdir()
    output = OutputConfig(root, true, true, true, true, false)
    run = synthetic_run_result_with_zero_ji()
    directory = save_results(run, output)
    @test isfile(joinpath(directory, "tumour.pdf"))
    @test isfile(joinpath(directory, "tumour.png"))
    metadata = TOML.parsefile(joinpath(directory, "run_metadata.toml"))
    @test metadata["figure_paths"] == ["tumour.pdf", "tumour.png"]
    @test outputs_complete(run, output)
end

@testset "distance summaries keep zero JI" begin
    table = pairs_dataframe(synthetic_run_result_with_zero_ji(), :grid)
    summary = summarize_pairs(table; bin_width=5.0)
    @test sum(summary.n_pairs) == nrow(table)
    @test sum(summary.n_valid_ji) == nrow(table)
    @test all(summary.mean_ji .== 0.0)
end

@testset "atomic publication cleans failures" begin
    root = mktempdir()
    final_path = joinpath(root, "failed.txt")
    @test_throws ErrorException atomic_publish(final_path) do temporary
        open(temporary, "w") do io
            write(io, "partial")
        end
        error("forced writer failure")
    end
    @test !isfile(final_path)
    @test isempty(readdir(root))
end

@testset "complete and extinct output sets" begin
    root = mktempdir()
    output = OutputConfig(root, true, true, true, false, false)
    run = synthetic_run_result_with_zero_ji()
    directory = save_results(run, output)
    @test outputs_complete(run, output)
    @test isfile(joinpath(directory, "run_metadata.toml"))
    @test isfile(joinpath(directory, "tumour_summary.csv"))
    @test isfile(joinpath(directory, "sampling_summary.csv"))
    for method in (:random, :grid, :margin)
        @test isfile(joinpath(directory, "$(method)_samples.csv.gz"))
        @test isfile(joinpath(directory, "$(method)_pairs.csv.gz"))
    end
    @test isempty(filter(name -> occursin(r"rep_0[1-9]|rep_10", name), readdir(directory)))
    @test_throws ArgumentError save_results(run, output)

    extinct_root = mktempdir()
    extinct_output = OutputConfig(extinct_root, true, true, true, false, false)
    extinct = synthetic_extinct_run()
    extinct_directory = save_results(extinct, extinct_output)
    @test outputs_complete(extinct, extinct_output)
    @test isfile(joinpath(extinct_directory, "run_metadata.toml"))
    @test isfile(joinpath(extinct_directory, "tumour_summary.csv"))
    @test !isfile(joinpath(extinct_directory, "sampling_summary.csv"))
    @test isempty(filter(name -> occursin("pairs", name) || occursin("samples", name),
                         readdir(extinct_directory)))
end
