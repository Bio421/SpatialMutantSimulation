@testset "single and batch CLI validation has no side effects" begin
    project = normpath(joinpath(@__DIR__, ".."))
    julia = Base.julia_cmd()
    single_script = joinpath(project, "bin", "run_simulation.jl")
    batch_script = joinpath(project, "bin", "run_batch.jl")
    preset = joinpath(project, "config", "presets", "2d.toml")
    batch = joinpath(project, "config", "batches", "example.toml")
    output_root = joinpath(mktempdir(), "not_created")

    single_output = read(
        `$julia --project=$project $single_script --config $preset --tumour-id 1 --output-root $output_root --validate-only`,
        String,
    )
    @test occursin("dimension=2", single_output)
    @test occursin("tumour_id=1", single_output)
    @test occursin("methods=random,grid,margin", single_output)
    @test occursin("mutation_filter=none", single_output)
    @test !isdir(output_root)

    batch_output = read(
        `$julia --project=$project $batch_script --batch-config $batch --validate-only`,
        String,
    )
    @test occursin("jobs=2", batch_output)
    @test occursin("max_parallel=4", batch_output)
    @test count(occursin("tumour_id=", line) for line in split(batch_output, '\n')) == 2
end
