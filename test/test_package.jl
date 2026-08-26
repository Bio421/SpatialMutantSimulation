@testset "package entry has no side effects" begin
    @test SpatialTumorGrowth.VERSION == v"0.1.0-DEV"
    @test !isdefined(SpatialTumorGrowth, :task_id)
    @test !isdefined(SpatialTumorGrowth, :OUTPUT_DIR)
end
