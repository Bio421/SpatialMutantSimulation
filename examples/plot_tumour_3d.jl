using SpatialTumorGrowth

output_directory = joinpath(@__DIR__, "output")
labels = zeros(Int, 40, 40, 40)
for x in axes(labels, 1), y in axes(labels, 2), z in axes(labels, 3)
    radius2 = (x - 20)^2 + (y - 20)^2 + (z - 20)^2
    radius2 <= 17^2 && (labels[x, y, z] = 1)
    radius2 <= 17^2 && x + y + z >= 72 && (labels[x, y, z] = 2)
end
# The regular 3D API defaults to solid exposed voxel faces. Shared faces between
# occupied neighbours are omitted, while faces bordering true empty sites stay.
result = plot_tumour(labels; output_dir=output_directory, prefix="example_tumour_3d")
println.(result.paths)
