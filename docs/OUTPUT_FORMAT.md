# Output format

Each single-tumour run is stored under
`dimension_<D>d/p_<p>/fmut_<target>/tumour_<id>`. Distances are raw Euclidean
lattice distances and are never normalized. JI is the
Poisson-mutation-burden-weighted Jaccard index.

`run_metadata.toml` is published last and records the status, parameters,
random seeds, mutation-filter setting, Julia version, and metric definitions.
It also records `figure_paths`, `method_execution_count=1`, and
`raw_distance="euclidean_lattice"`.
`tumour_summary.csv` records one row for the tumour. Accepted runs additionally
contain one `*_samples.csv.gz` and one `*_pairs.csv.gz` file for each of
`random`, `grid`, and `margin`, plus `sampling_summary.csv`.

Sampling must be complete before these outputs can be published. The default
sampling entry point raises `IncompleteSamplingError` if any requested count
cannot be reached. `save_results` also rejects incomplete diagnostic sampling
results before creating or replacing an output directory.

Pair files contain dimension, `p`, target and realized `f_mut`, tumour and
sample identifiers, method, level, x/y/z coordinates, raw `distance`, weighted
`ji`, `empty_union`, sample MT fractions, mutation filter, and sampling seed.
Two-dimensional z coordinates are missing. A true zero JI is stored as `0.0`;
only a zero-weight empty union is missing and has `empty_union=true`.

`sampling_summary.csv` uses unchanged bins
`floor(distance / bin_width) * bin_width` and reports pair counts, valid-JI and
empty-union counts, mean, median, 5th percentile, and 95th percentile.

For a completed run with `make_plots=true`, configured figure files are written
in the tumour directory and their basenames are listed in `figure_paths`.
Regular 3D tumour figures use solid exposed voxel faces: internal faces shared
by occupied neighbours are omitted, while faces bordering true empty lattice
sites are retained. This prevents scatter-marker gaps from being mistaken for
empty biological space. WT is blue, MT is red, and the three panels use common
limits and fixed cameras. Extinct, rejected, and failed runs do not create
figures.

Statuses are `complete`, `rejected_fraction`, `extinct`, or
`simulation_failed`. Extinct/rejected/failed runs have metadata and tumour
summary but no sample, pair, or sampling-summary files. If enabled,
`tumour_state.jld2` stores the auditable lattice state.
