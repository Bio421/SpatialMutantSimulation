using SpatialTumorGrowth

output_directory = joinpath(@__DIR__, "output")
labels = zeros(Int, 80, 80)
for x in axes(labels, 1), y in axes(labels, 2)
    radius2 = (x - 40)^2 + (y - 40)^2
    radius2 <= 35^2 && (labels[x, y] = 1)
    (x - 52)^2 + (y - 45)^2 <= 15^2 && (labels[x, y] = 2)
end
result = plot_tumour(labels; output_dir=output_directory, prefix="example_tumour_2d")
println.(result.paths)
