@testset "public API is documented" begin
    public_names = (
        :load_config, :validate, :default_2d, :default_3d,
        :run_simulation, :sample_tumour, :run_tumour,
        :save_results, :plot_tumour,
    )
    for name in public_names
        value = getfield(SpatialTumorGrowth, name)
        @test Base.Docs.hasdoc(SpatialTumorGrowth, name)
        @test value !== nothing
    end
end

@testset "named package functions and types have docstrings" begin
    undocumented = Symbol[]
    for name in names(SpatialTumorGrowth; all=true, imported=false)
        Base.isidentifier(String(name)) || continue
        value = getfield(SpatialTumorGrowth, name)
        value isa Union{Function,DataType} || continue
        parentmodule(value) === SpatialTumorGrowth || continue
        Base.Docs.hasdoc(SpatialTumorGrowth, name) || push!(undocumented, name)
    end
    @test isempty(undocumented)
end

@testset "repository metadata exists" begin
    root = normpath(joinpath(@__DIR__, ".."))
    for file in (
        "README.md",
        "README.zh-CN.md",
        "LICENSE",
        "CITATION.cff",
        joinpath("docs", "PARAMETERS.md"),
        joinpath("docs", "OUTPUT_FORMAT.md"),
    )
        @test isfile(joinpath(root, file))
    end
end
