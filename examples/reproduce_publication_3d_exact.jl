using CSV
using DataFrames
using SpatialTumorGrowth

default_occupancy = normpath(joinpath(
    @__DIR__,
    "..",
    "..",
    "repro_seed",
    "samplingpos_occ_2210802380.csv",
))
occupancy_path = isempty(ARGS) ? default_occupancy : abspath(ARGS[1])
isfile(occupancy_path) || error(
    "occupancy CSV not found: $occupancy_path; pass its path as the first argument",
)
output_directory = length(ARGS) >= 2 ? abspath(ARGS[2]) :
                   joinpath(@__DIR__, "output", "publication_3d_exact")

occupancy = CSV.read(occupancy_path, DataFrame)
coordinates = [
    (Int(row.x), Int(row.y), Int(row.z)) for row in eachrow(occupancy)
]
demo = publication_demo_labels(coordinates)
figure = plot_tumour_publication_exact(
    demo.labels;
    output_dir=output_directory,
    prefix="tumor3d_publication_demo_p1_f0.5_seed2210802380",
)

println("occupied=$(demo.occupied)")
println("synthetic_mt_fraction=$(demo.mutant_fraction)")
println("surface_voxels=$(figure.surface_voxels)")
println("mutant_surface_voxels=$(figure.mutant_surface_voxels)")
println.(figure.paths)
