using Colors
using Plots

const WT_COLOR = RGB(0.0, 0.0, 1.0)
const MT_COLOR = RGB(1.0, 0.0, 0.0)
const EMPTY_COLOR = RGB(1.0, 1.0, 1.0)

"""
    label_lattice(state) -> Array{Int,D}

Return a new genotype-labelled lattice with `0=empty`, `1=WT`, and `2=MT`.
The tumour state's cell-ID lattice is never modified.
"""
function label_lattice(state::TumourState{D}) where {D}
    labels = zeros(Int, size(state.lattice))
    for index in eachindex(state.lattice)
        cell_id = state.lattice[index]
        cell_id == 0 && continue
        labels[index] = cell_id in state.mutant_ids ? 2 : 1
    end
    return labels
end

"""Save `figure` under `output_dir/prefix` for every symbol in `formats` and return paths."""
function save_plot_formats(figure, output_dir, prefix, formats)
    mkpath(output_dir)
    paths = String[]
    for format in formats
        format in (:pdf, :png, :svg) || throw(ArgumentError("unsupported plot format $format"))
        path = joinpath(output_dir, "$prefix.$(format)")
        savefig(figure, path)
        push!(paths, path)
    end
    return paths
end

"""Mutate `figure` by overlaying neutral borders and labels from two-dimensional `sampling`."""
function overlay_samples_2d!(figure, sampling::SamplingResult{2})
    for sample in sampling.samples
        x_range, y_range = sample.indices.indices
        xs = [first(x_range), last(x_range), last(x_range), first(x_range), first(x_range)]
        ys = [first(y_range), first(y_range), last(y_range), last(y_range), first(y_range)]
        plot!(figure, xs, ys; color=:black, linewidth=1.2, label=false)
        annotate!(figure, sample.center[1], sample.center[2], text(
            "$(sampling.method):$(sample.level)",
            7,
            :black,
            :center,
        ))
    end
    return figure
end

"""
    plot_tumour(labels::AbstractMatrix; output_dir, prefix, formats, dpi, sampling)

Render a publication-style two-dimensional genotype map with WT in pure blue,
MT in pure red, empty sites white, raw lattice coordinates, and no large title.
Optional sampling borders are neutral and do not alter cell colours.
"""
function plot_tumour(
    labels::AbstractMatrix{<:Integer};
    output_dir::AbstractString,
    prefix::AbstractString="tumour_2d",
    formats::Vector{Symbol}=[:pdf, :png],
    dpi::Int=600,
    sampling::Union{Nothing,SamplingResult{2}}=nothing,
)
    all(label -> label in 0:2, labels) ||
        throw(ArgumentError("labels must use 0=empty, 1=WT, and 2=MT"))
    colour_map = cgrad([EMPTY_COLOR, WT_COLOR, MT_COLOR], 3; categorical=true)
    figure = heatmap(
        axes(labels, 1),
        axes(labels, 2),
        permutedims(labels);
        c=colour_map,
        clim=(0, 2),
        colorbar=false,
        aspect_ratio=:equal,
        xlabel="x",
        ylabel="y",
        title="",
        grid=false,
        framestyle=:box,
        background_color=:white,
        fontfamily="Helvetica",
        guidefontsize=18,
        tickfontsize=14,
        legend=:topright,
        legend_background_color=:transparent,
        legend_foreground_color=:transparent,
        size=(900, 900),
        dpi=dpi,
    )
    scatter!(figure, [NaN], [NaN]; markercolor=WT_COLOR, markerstrokewidth=0,
             markersize=7, label="WT")
    scatter!(figure, [NaN], [NaN]; markercolor=MT_COLOR, markerstrokewidth=0,
             markersize=7, label="MT")
    sampling === nothing || overlay_samples_2d!(figure, sampling)
    paths = save_plot_formats(figure, output_dir, prefix, formats)
    return (paths=paths, dimension=2, colours=(WT=WT_COLOR, MT=MT_COLOR))
end

"""Label and render a two-dimensional tumour state with `PlottingConfig`."""
function plot_tumour(
    state::TumourState{2},
    config::PlottingConfig;
    output_dir::AbstractString,
    prefix::AbstractString="tumour_2d",
    sampling::Union{Nothing,SamplingResult{2}}=nothing,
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

"""Render two-dimensional sampling positions over the labelled tumour."""
function plot_sampling_positions(
    state::TumourState{2},
    sampling::SamplingResult{2};
    output_dir::AbstractString,
    prefix::AbstractString="sampling_2d",
    formats::Vector{Symbol}=[:pdf, :png],
    dpi::Int=600,
)
    return plot_tumour(
        label_lattice(state);
        output_dir=output_dir,
        prefix=prefix,
        formats=formats,
        dpi=dpi,
        sampling=sampling,
    )
end
