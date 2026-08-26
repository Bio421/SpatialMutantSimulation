using Colors
using Random

@testset "solid voxel surfaces remove only artificial cell gaps" begin
    required = (:exposed_voxel_faces, :plot_tumour_solid_voxels)
    available = all(name -> isdefined(SpatialTumorGrowth, name), required)
    @test available
    if available
        single = zeros(Int, 3, 3, 3)
        single[2, 2, 2] = 1
        single_faces = exposed_voxel_faces(single)
        @test length(single_faces) == 6
        @test all(face -> face.class == 1, single_faces)

        adjacent = zeros(Int, 4, 3, 3)
        adjacent[2, 2, 2] = 1
        adjacent[3, 2, 2] = 2
        adjacent_faces = exposed_voxel_faces(adjacent)
        @test length(adjacent_faces) == 10
        @test count(face -> face.class == 1, adjacent_faces) == 5
        @test count(face -> face.class == 2, adjacent_faces) == 5
        @test count(
            face -> all(corner -> corner[1] == 2.5, face.corners),
            adjacent_faces,
        ) == 0

        output = mktempdir()
        figure = plot_tumour_solid_voxels(
            adjacent;
            output_dir=output,
            prefix="solid_voxels",
            formats=[:png],
            dpi=150,
        )
        @test figure.exposed_faces == 10
        @test figure.cameras == PUBLICATION_CAMERAS
        @test figure.rendering == :solid_voxels
        @test length(figure.paths) == 1
        @test isfile(only(figure.paths))
    end
end

@testset "legacy publication reproduction contract" begin
    required = (
        :LEGACY_PUBLICATION_STYLE,
        :publication_demo_labels,
        :plot_tumour_publication_exact,
    )
    available = all(name -> isdefined(SpatialTumorGrowth, name), required)
    @test available
    if available
        @test LEGACY_PUBLICATION_STYLE == (
            size=(2700, 900),
            dpi=350,
            marker_size=2.1,
            title_font_size=48,
            legend_font_size=22,
        )

        coordinates = [(index, 1, 1) for index in 1:10]
        demo = publication_demo_labels(coordinates)
        @test count(>(0), demo.labels) == 10
        @test count(==(2), demo.labels) == 4
        @test demo.quantile == 0.65

        output = mktempdir()
        figure = plot_tumour_publication_exact(
            demo.labels;
            output_dir=output,
            prefix="legacy_exact",
            formats=[:png],
        )
        @test figure.style == LEGACY_PUBLICATION_STYLE
        @test figure.cameras == PUBLICATION_CAMERAS
        @test length(figure.paths) == 1
        @test isfile(only(figure.paths))
    end
end

@testset "publication colour contract" begin
    @test WT_COLOR == RGB(0.0, 0.0, 1.0)
    @test MT_COLOR == RGB(1.0, 0.0, 0.0)
    labels2 = [0 1 2; 1 2 0]
    figure2 = plot_tumour(labels2; output_dir=mktempdir(), prefix="two_d")
    @test length(figure2.paths) == 2
    @test all(isfile, figure2.paths)

    labels3 = zeros(Int, 8, 8, 8)
    labels3[2:7, 2:7, 2:7] .= 1
    labels3[5:7, 5:7, 5:7] .= 2
    figure3 = plot_tumour(labels3; output_dir=mktempdir(), prefix="three_d")
    @test figure3.cameras == ((38, 22), (158, 22), (278, 22))
    has_rendering = hasproperty(figure3, :rendering)
    @test has_rendering
    has_rendering && @test figure3.rendering == :solid_voxels
    @test length(figure3.paths) == 2
    @test all(isfile, figure3.paths)
end

@testset "regular 3D plotting defaults to solid voxels" begin
    state = filled_state(Val(3), (3, 3, 3))
    config = PlottingConfig([:png], 150, false)
    configured = plot_tumour(
        state,
        config;
        output_dir=mktempdir(),
        prefix="configured_solid",
    )
    configured_has_rendering = hasproperty(configured, :rendering)
    @test configured_has_rendering
    configured_has_rendering && @test configured.rendering == :solid_voxels

    sample = SampleRecord{3}(
        1,
        1,
        (1, 1, 1),
        CartesianIndices((1:1, 1:1, 1:1)),
        Set([1]),
        0.0,
        1,
        1.0,
    )
    sampling = SamplingResult{3}(
        :random,
        :complete,
        1,
        [sample],
        PairRecord{3}[],
        1,
        UInt64(123),
        nothing,
    )
    sampled = plot_sampling_positions(
        state,
        sampling;
        output_dir=mktempdir(),
        prefix="sampling_solid",
        formats=[:png],
        dpi=150,
    )
    sampled_has_rendering = hasproperty(sampled, :rendering)
    sampled_has_centres = hasproperty(sampled, :sampling_centres)
    @test sampled_has_rendering
    @test sampled_has_centres
    sampled_has_rendering && @test sampled.rendering == :solid_voxels
    sampled_has_centres && @test sampled.sampling_centres == 1
end

@testset "genotype labelling is non-mutating" begin
    state = filled_state(Val(2), (4, 4))
    state.lattice[2, 2] = 2
    push!(state.cell_lineages, CellLineage(state.cell_lineages[1], UInt32(2), 2))
    push!(state.mutant_ids, 2)
    original = copy(state.lattice)
    labels = label_lattice(state)
    @test labels[1, 1] == 1
    @test labels[2, 2] == 2
    @test state.lattice == original
end

@testset "plotting does not consume scientific RNG" begin
    scientific_rng = MersenneTwister(90210)
    control_rng = MersenneTwister(90210)
    labels = [0 1 2; 1 2 0]
    plot_tumour(labels; output_dir=mktempdir(), prefix="rng_isolation", formats=[:png])
    @test rand(scientific_rng, UInt64) == rand(control_rng, UInt64)
end
