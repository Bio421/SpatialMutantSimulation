using Colors
using LinearAlgebra
using Plots
using Statistics

const PUBLICATION_CAMERAS = ((38, 22), (158, 22), (278, 22))
const LEGACY_PUBLICATION_STYLE = (
    size=(2700, 900),
    dpi=350,
    marker_size=2.1,
    title_font_size=48,
    legend_font_size=22,
)

const VOXEL_FACE_DEFINITIONS = (
    (
        normal=(1, 0, 0),
        offsets=((0.5, -0.5, -0.5), (0.5, 0.5, -0.5),
                 (0.5, 0.5, 0.5), (0.5, -0.5, 0.5)),
    ),
    (
        normal=(-1, 0, 0),
        offsets=((-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5),
                 (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)),
    ),
    (
        normal=(0, 1, 0),
        offsets=((-0.5, 0.5, -0.5), (-0.5, 0.5, 0.5),
                 (0.5, 0.5, 0.5), (0.5, 0.5, -0.5)),
    ),
    (
        normal=(0, -1, 0),
        offsets=((-0.5, -0.5, -0.5), (0.5, -0.5, -0.5),
                 (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)),
    ),
    (
        normal=(0, 0, 1),
        offsets=((-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                 (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)),
    ),
    (
        normal=(0, 0, -1),
        offsets=((-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5),
                 (0.5, 0.5, -0.5), (0.5, -0.5, -0.5)),
    ),
)

"""
    publication_demo_labels(coordinates; quantile_cut=0.65, direction=(1.0, 0.45, -0.25))

Reproduce the artificial MT labelling used by `run_publication_3d_demo.jl`.
`coordinates` contains positive integer `(x,y,z)` occupancy coordinates. The
projection threshold is the requested quantile, WT is label 1, and MT label 2.
"""
function publication_demo_labels(
    coordinates::AbstractVector{<:NTuple{3,<:Integer}};
    quantile_cut::Float64=0.65,
    direction::NTuple{3,<:Real}=(1.0, 0.45, -0.25),
)
    isempty(coordinates) && throw(ArgumentError("coordinates cannot be empty"))
    0.0 <= quantile_cut <= 1.0 || throw(ArgumentError("quantile_cut must be in [0, 1]"))
    all(coordinate -> all(>(0), coordinate), coordinates) ||
        throw(ArgumentError("occupancy coordinates must be positive"))
    direction_vector = Float64[direction...]
    direction_norm = norm(direction_vector)
    direction_norm > 0 || throw(ArgumentError("direction cannot be zero"))
    direction_vector ./= direction_norm

    lower = ntuple(axis -> minimum(coordinate[axis] for coordinate in coordinates), 3)
    upper = ntuple(axis -> maximum(coordinate[axis] for coordinate in coordinates), 3)
    centre = ntuple(axis -> (lower[axis] + upper[axis]) / 2, 3)
    projections = [
        sum(
            (coordinate[axis] - centre[axis]) * direction_vector[axis]
            for axis in 1:3
        ) for coordinate in coordinates
    ]
    cutoff = quantile(projections, quantile_cut)
    labels = zeros(Int, ntuple(axis -> upper[axis] + 2, 3))
    for (coordinate, projection) in zip(coordinates, projections)
        labels[coordinate...] = projection >= cutoff ? 2 : 1
    end
    occupied = length(coordinates)
    mutant_count = count(==(2), labels)
    return (
        labels=labels,
        centre=centre,
        direction=Tuple(direction_vector),
        quantile=quantile_cut,
        cutoff=cutoff,
        occupied=occupied,
        mutant_count=mutant_count,
        mutant_fraction=mutant_count / occupied,
    )
end

"""
    exposed_voxel_faces(labels)

Return the exposed quadrilateral faces of occupied voxels in a three-dimensional
label lattice. Labels use 0 for empty space, 1 for WT, and 2 for MT. A face
shared by two occupied voxels is internal and therefore omitted.
"""
function exposed_voxel_faces(labels::AbstractArray{<:Integer,3})
    all(label -> label in 0:2, labels) ||
        throw(ArgumentError("labels must use 0=empty, 1=WT, and 2=MT"))
    faces = NamedTuple[]
    for index in findall(>(0), labels)
        coordinate = Tuple(index)
        for definition in VOXEL_FACE_DEFINITIONS
            neighbour = ntuple(
                axis -> coordinate[axis] + definition.normal[axis],
                3,
            )
            if !checkbounds(Bool, labels, neighbour...) || labels[neighbour...] == 0
                corners = ntuple(
                    corner_index -> ntuple(
                        axis -> coordinate[axis] +
                                definition.offsets[corner_index][axis],
                        3,
                    ),
                    4,
                )
                push!(faces, (
                    class=labels[coordinate...],
                    normal=definition.normal,
                    corners=corners,
                ))
            end
        end
    end
    return faces
end

"""Return coordinates and genotype classes for occupied boundary voxels in `labels`."""
function _surface_voxels(labels::AbstractArray{<:Integer,3})
    dimensions = size(labels)
    coordinates = NTuple{3,Int}[]
    classes = Int[]
    neighbours = (
        (1, 0, 0), (-1, 0, 0), (0, 1, 0),
        (0, -1, 0), (0, 0, 1), (0, 0, -1),
    )
    for index in findall(>(0), labels)
        coordinate = Tuple(index)
        for offset in neighbours
            neighbour = ntuple(axis -> coordinate[axis] + offset[axis], 3)
            if !checkbounds(Bool, labels, neighbour...) || labels[neighbour...] == 0
                push!(coordinates, coordinate)
                push!(classes, labels[coordinate...])
                break
            end
        end
    end
    return coordinates, classes
end

"""Return separably box-smoothed `occupancy` using integer neighbourhood `radius`."""
function _smoothed_occupancy(occupancy::BitArray{3}; radius::Int=3)
    smoothed = Float32.(occupancy)
    for axis in 1:3
        smoothed = mapslices(
            values -> begin
                cumulative = cumsum(values)
                count_values = length(values)
                [
                    (
                        cumulative[min(index + radius, count_values)] -
                        (index - radius - 1 >= 1 ? cumulative[index - radius - 1] : 0f0)
                    ) / (min(index + radius, count_values) - max(index - radius, 1) + 1)
                    for index in 1:count_values
                ]
            end,
            smoothed;
            dims=axis,
        )
    end
    return smoothed
end

"""Return three rounded, labelled publication ticks spanning numeric `values`."""
function _publication_ticks(values::AbstractVector)
    ticks = unique(round.(Int, range(minimum(values), maximum(values); length=3)))
    return (ticks, string.(ticks))
end

"""Return blue/red genotype colours brightness-shaded by `normals` and `view_direction`."""
function _view_shaded_colours(labels, normals, view_direction)
    view = Float64[view_direction...]
    view ./= norm(view)
    light = 0.85 .* view .+ 0.15 .* [0.0, 0.0, 1.0]
    light ./= norm(light)
    colours = Vector{RGB{Float64}}(undef, length(labels))
    for index in eachindex(labels)
        normal = normals[index]
        diffuse = clamp(sum(normal[axis] * light[axis] for axis in 1:3), 0.0, 1.0)
        brightness = 0.50 + 0.45 * diffuse + 0.05 * diffuse^12
        base = labels[index] == 2 ? MT_COLOR : WT_COLOR
        colours[index] = RGB(
            red(base) * brightness,
            green(base) * brightness,
            blue(base) * brightness,
        )
    end
    return colours
end

"""Return the exact brightness-shaded red/blue colours used by the legacy publication renderer."""
function _legacy_view_shaded_colours(labels, normals, view_direction)
    length(labels) == length(normals) ||
        throw(DimensionMismatch("labels and normals must match"))
    view = Float64[view_direction...]
    view ./= norm(view)
    light = 0.85 .* view .+ 0.15 .* [0.0, 0.0, 1.0]
    light ./= norm(light)
    colours = Vector{RGB{Float64}}(undef, length(labels))
    for index in eachindex(labels)
        normal = normals[index]
        diffuse = clamp(
            normal[1] * light[1] + normal[2] * light[2] + normal[3] * light[3],
            0.0,
            1.0,
        )
        brightness = 0.46 + 0.46 * diffuse + 0.08 * diffuse^12
        base = labels[index] == 2 ? MT_COLOR : WT_COLOR
        colours[index] = RGB(
            red(base) * brightness,
            green(base) * brightness,
            blue(base) * brightness,
        )
    end
    return colours
end

"""
    plot_tumour_publication_exact(labels; output_dir, prefix, formats)

Render the exact legacy publication surface style: three fixed cameras,
2700x900 canvas, 350 dpi, 2.1-point surface markers, 48-point panel letters,
22-point legend, and the original camera-aligned brightness formula.
"""
function plot_tumour_publication_exact(
    labels::AbstractArray{<:Integer,3};
    output_dir::AbstractString,
    prefix::AbstractString="tumor3d_publication_demo_p1_f0.5_seed2210802380",
    formats::Vector{Symbol}=[:pdf, :png],
)
    all(label -> label in 0:2, labels) ||
        throw(ArgumentError("labels must use 0=empty, 1=WT, and 2=MT"))
    coordinates, classes = _surface_voxels(labels)
    isempty(coordinates) && throw(ArgumentError("cannot plot an empty tumour"))
    xs = first.(coordinates)
    ys = getindex.(coordinates, 2)
    zs = getindex.(coordinates, 3)
    centre = (
        (minimum(xs) + maximum(xs)) / 2,
        (minimum(ys) + maximum(ys)) / 2,
        (minimum(zs) + maximum(zs)) / 2,
    )
    xplot = Float64.(xs) .- centre[1]
    yplot = Float64.(ys) .- centre[2]
    zplot = Float64.(zs) .- centre[3]
    half_extent = maximum((maximum(abs, xplot), maximum(abs, yplot), maximum(abs, zplot)))
    axis_limit = max(1.0, ceil(half_extent * 1.08))
    common_limits = (-axis_limit, axis_limit)

    smoothed = _smoothed_occupancy(labels .> 0)
    dimensions = size(labels)
    normals = Vector{NTuple{3,Float64}}(undef, length(coordinates))
    for index in eachindex(coordinates)
        x, y, z = coordinates[index]
        gx = smoothed[max(x - 1, 1), y, z] - smoothed[min(x + 1, dimensions[1]), y, z]
        gy = smoothed[x, max(y - 1, 1), z] - smoothed[x, min(y + 1, dimensions[2]), z]
        gz = smoothed[x, y, max(z - 1, 1)] - smoothed[x, y, min(z + 1, dimensions[3])]
        magnitude = sqrt(gx^2 + gy^2 + gz^2)
        normals[index] = magnitude == 0 ? (0.0, 0.0, 1.0) :
                         (gx / magnitude, gy / magnitude, gz / magnitude)
    end

    panels = Plots.Plot[]
    panel_letters = ("A", "B", "C")
    for (panel_index, camera) in enumerate(PUBLICATION_CAMERAS)
        azimuth, elevation = deg2rad(camera[1]), deg2rad(camera[2])
        direction = (
            cos(elevation) * cos(azimuth),
            cos(elevation) * sin(azimuth),
            sin(elevation),
        )
        depth = [
            xplot[index] * direction[1] + yplot[index] * direction[2] +
            zplot[index] * direction[3] for index in eachindex(xplot)
        ]
        order = sortperm(depth)
        colours = _legacy_view_shaded_colours(classes, normals, direction)
        panel = scatter3d(
            ;
            title=panel_letters[panel_index],
            titlelocation=:left,
            camera=camera,
            xlims=common_limits,
            ylims=common_limits,
            zlims=common_limits,
            aspect_ratio=:equal,
            axis=false,
            ticks=false,
            grid=false,
            minorgrid=false,
            framestyle=:none,
            legend=panel_index == 1 ? :topright : false,
            background_color=:white,
            background_color_inside=:white,
            legend_background_color=:transparent,
            legend_foreground_color=:transparent,
            fontfamily="Helvetica",
            titlefontsize=LEGACY_PUBLICATION_STYLE.title_font_size,
            legendfontsize=LEGACY_PUBLICATION_STYLE.legend_font_size,
            widen=false,
        )
        scatter3d!(
            panel,
            xplot[order],
            yplot[order],
            zplot[order];
            markercolor=colours[order],
            markersize=LEGACY_PUBLICATION_STYLE.marker_size,
            markeralpha=1.0,
            markerstrokewidth=0,
            label=false,
        )
        if panel_index == 1
            scatter3d!(panel, [NaN], [NaN], [NaN]; markercolor=WT_COLOR,
                       markersize=7, markerstrokewidth=0, label="WT")
            scatter3d!(panel, [NaN], [NaN], [NaN]; markercolor=MT_COLOR,
                       markersize=7, markerstrokewidth=0, label="MT")
        end
        push!(panels, panel)
    end

    combined = plot(
        panels...;
        layout=(1, 3),
        size=LEGACY_PUBLICATION_STYLE.size,
        dpi=LEGACY_PUBLICATION_STYLE.dpi,
        background_color=:white,
        fontfamily="Helvetica",
    )
    paths = save_plot_formats(combined, output_dir, prefix, formats)
    return (
        paths=paths,
        dimension=3,
        cameras=PUBLICATION_CAMERAS,
        limits=common_limits,
        surface_voxels=length(coordinates),
        mutant_surface_voxels=count(==(2), classes),
        style=LEGACY_PUBLICATION_STYLE,
    )
end

"""
    plot_tumour_solid_voxels(labels; output_dir, prefix, formats, dpi, sampling)

Render a three-dimensional tumour as its true exposed voxel faces. Adjacent
occupied cells meet at a shared boundary without scatter-marker gaps, while
real empty lattice sites remain visible. WT is blue, MT is red, and panels A-C
use the fixed publication cameras and legacy publication typography. Optional
sampling centres are drawn as black diamonds over the solid surface.
"""
function plot_tumour_solid_voxels(
    labels::AbstractArray{<:Integer,3};
    output_dir::AbstractString,
    prefix::AbstractString="tumour_3d_solid_voxels",
    formats::Vector{Symbol}=[:pdf, :png],
    dpi::Int=LEGACY_PUBLICATION_STYLE.dpi,
    sampling::Union{Nothing,SamplingResult{3}}=nothing,
)
    faces = exposed_voxel_faces(labels)
    isempty(faces) && throw(ArgumentError("cannot plot an empty tumour"))

    occupied = findall(>(0), labels)
    centre = ntuple(
        axis -> (
            minimum(index -> index[axis], occupied) +
            maximum(index -> index[axis], occupied)
        ) / 2,
        3,
    )
    half_extent = maximum(
        abs(corner[axis] - centre[axis])
        for face in faces for corner in face.corners for axis in 1:3
    )
    axis_limit = max(1.0, ceil(half_extent * 1.08))
    common_limits = (-axis_limit, axis_limit)

    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    connections = NTuple{4,Int}[]
    for face in faces
        first_vertex = length(xs) + 1
        for corner in face.corners
            push!(xs, corner[1] - centre[1])
            push!(ys, corner[2] - centre[2])
            push!(zs, corner[3] - centre[3])
        end
        push!(connections, ntuple(offset -> first_vertex + offset - 1, 4))
    end

    classes = getfield.(faces, :class)
    normals = getfield.(faces, :normal)
    panels = Plots.Plot[]
    panel_letters = ("A", "B", "C")
    for (panel_index, camera) in enumerate(PUBLICATION_CAMERAS)
        azimuth, elevation = deg2rad(camera[1]), deg2rad(camera[2])
        direction = (
            cos(elevation) * cos(azimuth),
            cos(elevation) * sin(azimuth),
            sin(elevation),
        )
        colours = _legacy_view_shaded_colours(classes, normals, direction)
        panel = scatter3d(
            ;
            title=panel_letters[panel_index],
            titlelocation=:left,
            camera=camera,
            xlims=common_limits,
            ylims=common_limits,
            zlims=common_limits,
            aspect_ratio=:equal,
            axis=false,
            ticks=false,
            grid=false,
            minorgrid=false,
            framestyle=:none,
            legend=panel_index == 1 ? :topright : false,
            background_color=:white,
            background_color_inside=:white,
            legend_background_color=:transparent,
            legend_foreground_color=:transparent,
            fontfamily="Helvetica",
            titlefontsize=LEGACY_PUBLICATION_STYLE.title_font_size,
            legendfontsize=LEGACY_PUBLICATION_STYLE.legend_font_size,
            widen=false,
        )
        mesh3d!(
            panel,
            xs,
            ys,
            zs;
            connections=connections,
            fillcolor=colours,
            linewidth=0,
            linealpha=0,
            label=false,
        )
        if sampling !== nothing
            centers = getfield.(sampling.samples, :center)
            scatter3d!(
                panel,
                [sample_center[1] - centre[1] for sample_center in centers],
                [sample_center[2] - centre[2] for sample_center in centers],
                [sample_center[3] - centre[3] for sample_center in centers];
                markercolor=:black,
                markershape=:diamond,
                markersize=3.5,
                markerstrokewidth=0,
                label=false,
            )
        end
        if panel_index == 1
            scatter3d!(panel, [NaN], [NaN], [NaN]; markercolor=WT_COLOR,
                       markersize=7, markerstrokewidth=0, label="WT")
            scatter3d!(panel, [NaN], [NaN], [NaN]; markercolor=MT_COLOR,
                       markersize=7, markerstrokewidth=0, label="MT")
        end
        push!(panels, panel)
    end

    combined = plot(
        panels...;
        layout=(1, 3),
        size=LEGACY_PUBLICATION_STYLE.size,
        dpi=dpi,
        background_color=:white,
        fontfamily="Helvetica",
    )
    paths = save_plot_formats(combined, output_dir, prefix, formats)
    return (
        paths=paths,
        dimension=3,
        cameras=PUBLICATION_CAMERAS,
        limits=common_limits,
        exposed_faces=length(faces),
        mutant_exposed_faces=count(==(2), classes),
        sampling_centres=sampling === nothing ? 0 : length(sampling.samples),
        rendering=:solid_voxels,
        style=merge(LEGACY_PUBLICATION_STYLE, (dpi=dpi,)),
    )
end

"""
    plot_tumour(labels::AbstractArray{<:Integer,3}; rendering=:solid_voxels, ...)

Render three matched, centred surface views with common cubic limits and panels
A-C. Solid exposed voxel faces are the default so adjacent cells have no
artificial marker gaps. Pass `rendering=:surface_markers` only to request the
older scatter-marker view. WT remains blue and MT red; lighting changes
brightness only.
"""
function plot_tumour(
    labels::AbstractArray{<:Integer,3};
    output_dir::AbstractString,
    prefix::AbstractString="tumour_3d",
    formats::Vector{Symbol}=[:pdf, :png],
    dpi::Int=600,
    sampling::Union{Nothing,SamplingResult{3}}=nothing,
    rendering::Symbol=:solid_voxels,
)
    if rendering === :solid_voxels
        return plot_tumour_solid_voxels(
            labels;
            output_dir=output_dir,
            prefix=prefix,
            formats=formats,
            dpi=dpi,
            sampling=sampling,
        )
    end
    rendering === :surface_markers || throw(ArgumentError(
        "rendering must be :solid_voxels or :surface_markers",
    ))
    all(label -> label in 0:2, labels) ||
        throw(ArgumentError("labels must use 0=empty, 1=WT, and 2=MT"))
    coordinates, classes = _surface_voxels(labels)
    isempty(coordinates) && throw(ArgumentError("cannot plot an empty tumour"))
    xs = first.(coordinates)
    ys = getindex.(coordinates, 2)
    zs = getindex.(coordinates, 3)
    centre = (
        (minimum(xs) + maximum(xs)) / 2,
        (minimum(ys) + maximum(ys)) / 2,
        (minimum(zs) + maximum(zs)) / 2,
    )
    xplot = Float64.(xs) .- centre[1]
    yplot = Float64.(ys) .- centre[2]
    zplot = Float64.(zs) .- centre[3]
    half_extent = maximum((maximum(abs, xplot), maximum(abs, yplot), maximum(abs, zplot)))
    axis_limit = max(1.0, ceil(half_extent * 1.08))
    common_limits = (-axis_limit, axis_limit)

    smoothed = _smoothed_occupancy(labels .> 0)
    dimensions = size(labels)
    normals = Vector{NTuple{3,Float64}}(undef, length(coordinates))
    for index in eachindex(coordinates)
        x, y, z = coordinates[index]
        gx = smoothed[max(x - 1, 1), y, z] - smoothed[min(x + 1, dimensions[1]), y, z]
        gy = smoothed[x, max(y - 1, 1), z] - smoothed[x, min(y + 1, dimensions[2]), z]
        gz = smoothed[x, y, max(z - 1, 1)] - smoothed[x, y, min(z + 1, dimensions[3])]
        magnitude = sqrt(gx^2 + gy^2 + gz^2)
        normals[index] = magnitude == 0 ? (0.0, 0.0, 1.0) :
                         (gx / magnitude, gy / magnitude, gz / magnitude)
    end

    panels = Plots.Plot[]
    panel_letters = ("A", "B", "C")
    for (panel_index, camera) in enumerate(PUBLICATION_CAMERAS)
        azimuth, elevation = deg2rad(camera[1]), deg2rad(camera[2])
        direction = (
            cos(elevation) * cos(azimuth),
            cos(elevation) * sin(azimuth),
            sin(elevation),
        )
        depth = [
            xplot[index] * direction[1] + yplot[index] * direction[2] +
            zplot[index] * direction[3] for index in eachindex(xplot)
        ]
        order = sortperm(depth)
        colours = _view_shaded_colours(classes, normals, direction)
        panel = scatter3d(
            ;
            title=panel_letters[panel_index],
            titlelocation=:left,
            camera=camera,
            xlims=common_limits,
            ylims=common_limits,
            zlims=common_limits,
            aspect_ratio=:equal,
            axis=false,
            ticks=false,
            grid=false,
            framestyle=:none,
            legend=panel_index == 1 ? :topright : false,
            background_color=:white,
            legend_background_color=:transparent,
            legend_foreground_color=:transparent,
            fontfamily="Helvetica",
            titlefontsize=30,
            legendfontsize=14,
            widen=false,
        )
        scatter3d!(
            panel,
            xplot[order],
            yplot[order],
            zplot[order];
            markercolor=colours[order],
            markersize=2.2,
            markeralpha=1.0,
            markerstrokewidth=0,
            label=false,
        )
        if sampling !== nothing
            centers = getfield.(sampling.samples, :center)
            scatter3d!(
                panel,
                [center[1] - centre[1] for center in centers],
                [center[2] - centre[2] for center in centers],
                [center[3] - centre[3] for center in centers];
                markercolor=:black,
                markershape=:diamond,
                markersize=3.5,
                label=false,
            )
        end
        if panel_index == 1
            scatter3d!(panel, [NaN], [NaN], [NaN]; markercolor=WT_COLOR,
                       markersize=7, markerstrokewidth=0, label="WT")
            scatter3d!(panel, [NaN], [NaN], [NaN]; markercolor=MT_COLOR,
                       markersize=7, markerstrokewidth=0, label="MT")
        end
        push!(panels, panel)
    end

    combined = plot(
        panels...;
        layout=(1, 3),
        size=(2400, 800),
        dpi=dpi,
        background_color=:white,
        fontfamily="Helvetica",
    )
    paths = save_plot_formats(combined, output_dir, prefix, formats)
    return (
        paths=paths,
        dimension=3,
        cameras=PUBLICATION_CAMERAS,
        limits=common_limits,
        surface_voxels=length(coordinates),
        mutant_surface_voxels=count(==(2), classes),
        sampling_centres=sampling === nothing ? 0 : length(sampling.samples),
        rendering=:surface_markers,
    )
end

"""Label and render a three-dimensional tumour state with `PlottingConfig`."""
function plot_tumour(
    state::TumourState{3},
    config::PlottingConfig;
    output_dir::AbstractString,
    prefix::AbstractString="tumour_3d",
    sampling::Union{Nothing,SamplingResult{3}}=nothing,
)
    return plot_tumour(
        label_lattice(state);
        output_dir=output_dir,
        prefix=prefix,
        formats=config.formats,
        dpi=config.dpi,
        sampling=sampling,
    )
end

"""Render orthogonal XY, XZ, and YZ tumour slices with the fixed colours."""
function plot_tumour_slices(
    labels::AbstractArray{<:Integer,3};
    output_dir::AbstractString,
    prefix::AbstractString="tumour_3d_slices",
    formats::Vector{Symbol}=[:pdf, :png],
    dpi::Int=600,
)
    occupied = findall(>(0), labels)
    isempty(occupied) && throw(ArgumentError("cannot plot an empty tumour"))
    xs, ys, zs = getindex.(occupied, 1), getindex.(occupied, 2), getindex.(occupied, 3)
    centre = (
        round(Int, (minimum(xs) + maximum(xs)) / 2),
        round(Int, (minimum(ys) + maximum(ys)) / 2),
        round(Int, (minimum(zs) + maximum(zs)) / 2),
    )
    colour_map = cgrad([EMPTY_COLOR, WT_COLOR, MT_COLOR], 3; categorical=true)
    options = (
        c=colour_map,
        clim=(0, 2),
        colorbar=false,
        aspect_ratio=:equal,
        grid=false,
        framestyle=:box,
        background_color=:white,
        fontfamily="Helvetica",
        guidefontsize=16,
        tickfontsize=12,
        titlefontsize=24,
    )
    first_panel = heatmap(permutedims(labels[:, :, centre[3]]); options...,
                          title="A   XY", titlelocation=:left, xlabel="x", ylabel="y")
    second_panel = heatmap(permutedims(labels[:, centre[2], :]); options...,
                           title="B   XZ", titlelocation=:left, xlabel="x", ylabel="z")
    third_panel = heatmap(permutedims(labels[centre[1], :, :]); options...,
                          title="C   YZ", titlelocation=:left, xlabel="y", ylabel="z")
    combined = plot(first_panel, second_panel, third_panel; layout=(1, 3),
                    size=(2400, 800), dpi=dpi, background_color=:white)
    paths = save_plot_formats(combined, output_dir, prefix, formats)
    return (paths=paths, slice_indices=centre, panels=("XY", "XZ", "YZ"))
end

"""Render three-dimensional sampling centres over the genotype surface."""
function plot_sampling_positions(
    state::TumourState{3},
    sampling::SamplingResult{3};
    output_dir::AbstractString,
    prefix::AbstractString="sampling_3d",
    formats::Vector{Symbol}=[:pdf, :png],
    dpi::Int=600,
)
    return plot_tumour(label_lattice(state); output_dir=output_dir, prefix=prefix,
                       formats=formats, dpi=dpi, sampling=sampling)
end

"""Deprecated US-spelling alias for `plot_tumour`."""
function plot_tumor_3d(args...; kwargs...)
    Base.depwarn("plot_tumor_3d is deprecated; use plot_tumour", :plot_tumor_3d)
    return plot_tumour(args...; kwargs...)
end
