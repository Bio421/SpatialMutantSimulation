using CSV
using DataFrames
using TOML

length(ARGS) == 1 || error("usage: verify_outputs.jl OUTPUT_ROOT")
root = only(ARGS)
isdir(root) || error("verification root does not exist: $root")

function find_one(root, dimension, filename)
    dimension_root = joinpath(root, "dimension_$(dimension)d")
    matches = String[]
    for (directory, _, files) in walkdir(dimension_root), file in files
        file == filename && push!(matches, joinpath(directory, file))
    end
    length(matches) == 1 || error(
        "expected one $filename for dimension $dimension, found $(length(matches))",
    )
    return only(matches)
end

function load_verification_pairs(root, dimension, method)
    return CSV.read(find_one(root, dimension, "$(method)_pairs.csv.gz"), DataFrame)
end

for dimension in (2, 3), method in ("random", "grid", "margin")
    pairs = load_verification_pairs(root, dimension, method)
    @assert nrow(pairs) > 0
    @assert all(pairs.distance .>= 0)
    @assert all(x -> ismissing(x) || 0.0 <= x <= 1.0, pairs.ji)
    @assert all(ismissing, pairs.ji[pairs.empty_union])
    forbidden_column = Symbol("normalized", "_distance")
    @assert forbidden_column ∉ propertynames(pairs)
end

for dimension in (2, 3)
    metadata_path = find_one(root, dimension, "run_metadata.toml")
    metadata = TOML.parsefile(metadata_path)
    @assert metadata["status"] == "complete"
    @assert metadata["mutation_filter"] == "none"
    @assert metadata["method_execution_count"] == 1
    @assert metadata["raw_distance"] == "euclidean_lattice"
    @assert metadata["population"] == (dimension == 2 ? 1_000 : 3_000)
    @assert length(metadata["figure_paths"]) == 2
    @assert all(path -> isfile(joinpath(dirname(metadata_path), path)), metadata["figure_paths"])
end

println("VERIFIED dimensions=2,3 methods=random,grid,margin")
