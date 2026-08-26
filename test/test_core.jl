using Random

@testset "lineage traversal and filtering" begin
    root = CellLineage(nothing, UInt32(1), 1)
    child = CellLineage(root, UInt32(2), 2)
    leaf = CellLineage(child, UInt32(3), 3)
    @test lineage_ids(leaf) == [3, 2]

    lineages = [[1, 2, 99], [1, 2], [1, 3]]
    @test mutation_ids_for_sample(lineages, nothing) == Set([1, 2, 3, 99])
    @test mutation_ids_for_sample(lineages, 2 / 3) == Set([1, 2])
end

@testset "weighted Jaccard keeps true zero values" begin
    weights = [2, 3, 5, 7]
    ji, empty_union = weighted_jaccard(Set([1, 4]), Set([1, 2]), weights)
    @test ji == 2 / 12
    @test !empty_union

    ji, empty_union = weighted_jaccard(Set([1]), Set([2]), weights)
    @test ji == 0.0
    @test !empty_union

    ji, empty_union = weighted_jaccard(Set{Int}(), Set{Int}(), weights)
    @test ismissing(ji)
    @test empty_union
end

@testset "stable independent seeds" begin
    seed = derive_seed(UInt64(20260819), 50, 8000, 1, 1)
    @test seed == derive_seed(UInt64(20260819), 50, 8000, 1, 1)
    @test seed != derive_seed(UInt64(20260819), 50, 8000, 1, 2)
    @test seed != derive_seed(UInt64(20260819), 10, 8000, 1, 1)
end

@testset "one-shot mutant trigger" begin
    @test !should_introduce_mutant(99, 100, true, false)
    @test should_introduce_mutant(100, 100, true, false)
    @test !should_introduce_mutant(100, 100, false, false)
    @test !should_introduce_mutant(100, 100, true, true)
end

@testset "event rates and RNG consumption" begin
    config = default_2d().simulation
    @test collect(population_rates(2, 3, config)) ≈ [3.0, 3.0, 0.4, 0.6]

    event_rng = MersenneTwister(418)
    reference_rng = MersenneTwister(418)
    event = choose_event(2, 3, config, event_rng)
    rand(reference_rng)
    r = rand(reference_rng) * sum(population_rates(2, 3, config))
    expected = r <= 3.0 ? (:divide, :mutant) :
               r <= 6.0 ? (:divide, :wildtype) :
               r <= 6.4 ? (:death, :mutant) : (:death, :wildtype)
    @test event == expected
    @test rand(event_rng, UInt64) == rand(reference_rng, UInt64)
end
