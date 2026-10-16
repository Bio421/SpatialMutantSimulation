# SpatialTumorGrowth

SpatialTumorGrowth is a Julia package and command-line workflow for simulating
two- and three-dimensional spatial tumour growth. Simulations are configured
with TOML files and can include random, grid, and margin sampling for analysing
spatial mutation similarity.

中文说明：[README.zh-CN.md](README.zh-CN.md)

## Features

- Two- and three-dimensional lattice-based tumour growth with WT and MT cells.
- Reproducible independent simulations with explicit random seeds.
- Random, grid, and margin sampling in a common workflow.
- Raw Euclidean sample distances and mutation-burden-weighted Jaccard indices.
- Structured CSV, JLD2, TOML, PDF, PNG, and SVG output.
- Parallel batch execution for independent tumours.

Each invocation of `bin/run_simulation.jl` produces one independent tumour.

## Example results

Two-dimensional tumour: `N=100000`, `p=1`, target `f_mut=0.70`, realized
`f_mut=0.70182`, seed `20260836`. WT is blue and MT is red.

<p align="center">
  <img src="docs/images/standard_result_2d_N100000_fmut0p7.png" width="58%" alt="Two-dimensional simulated tumour with 100000 cells">
</p>

Three-dimensional tumour: `N=300000`, `p=1`, target `f_mut=0.70`, realized
`f_mut=0.67808`, seed `149868097`. WT is blue and MT is red; panels A-C show
the same solid-voxel tumour from three viewing angles.

<p align="center">
  <img src="docs/images/standard_result_3d_N300000_fmut0p7.png" width="100%" alt="Three-dimensional simulated tumour with 300000 cells">
</p>

## Requirements

- Julia 1.12 (Julia 1.12.6 is recommended)
- Git

### Install Julia on macOS

Install Juliaup and Julia 1.12.6:

```bash
curl -fsSL https://install.julialang.org | sh
juliaup add 1.12.6
juliaup default 1.12.6
julia +1.12.6 --version
```

Restart the terminal if `juliaup` is not available immediately after
installation.

### Install Julia on Windows

Install Juliaup from the Microsoft Store, then install Julia 1.12.6:

```powershell
winget install --name Julia --id 9NJNWW8PVKMN -e -s msstore
juliaup add 1.12.6
juliaup default 1.12.6
julia +1.12.6 --version
```

## Quick start

Clone the repository and install the project dependencies:

```bash
git clone https://github.com/Bio421/SpatialMutantSimulation.git
cd SpatialMutantSimulation
julia +1.12.6 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

For headless plotting, set the GR backend before running a simulation:

```bash
export GKSwstype=100
```

The repository provides two standard presets:

| Preset | Dimension | Final population | Random samples | Sampling methods |
|---|---:|---:|---:|---|
| `config/presets/2d.toml` | 2D | 100,000 | 100 | random, grid, margin |
| `config/presets/3d.toml` | 3D | 300,000 | 300 | random, grid, margin |

Validate a preset before starting the simulation:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 --validate-only
```

`--validate-only` reads the TOML file, checks its values, and prints the run
settings without growing a tumour or writing simulation results.

Run one three-dimensional tumour:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1
```

Use `config/presets/2d.toml` in the same command to run the two-dimensional
preset. Each independent tumour must use a unique positive `--tumour-id`.

An output directory can be selected from the command line:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 \
  --output-root results/my_run
```

Add `--overwrite` only when an existing output directory for the same tumour
should be replaced.

## Configuration

Create a configuration from the closest preset and edit the copy:

```bash
cp config/presets/3d.toml config/my_3d.toml
vim config/my_3d.toml
```

In Vim, press `i` to edit. Press `Esc`, enter `:wq`, and press Enter to save and
quit. Enter `:q!` to quit without saving.

Frequently used settings are listed below:

| Section | Key | Description |
|---|---|---|
| `simulation` | `dimension` | Spatial dimension: `2` or `3` |
| `simulation` | `end_population` | Final living-cell count `N` |
| `simulation` | `push_radius` | Euclidean pushing/search distance `p` |
| `simulation` | `mutant_start_population` | Population `n1` at which MT is introduced |
| `simulation` | `mt_fitness` | Additive MT birth-rate advantage |
| `simulation` | `target_fmut` | Requested terminal MT fraction |
| `simulation` | `fmut_tolerance` | Accepted half-width around `target_fmut` |
| `simulation` | `master_seed` | Root seed for reproducible independent runs |
| `sampling` | `methods` | Unique subset of `random`, `grid`, and `margin` |
| `sampling` | `sample_shape` | Sample dimensions: two values in 2D, three in 3D |
| `sampling` | `random_sample_count` | Number of requested random samples `Q` |
| `sampling` | `minimum_occupancy` | Minimum occupied fraction for an accepted sample |
| `sampling` | `mutation_filter` | `"none"` retains all mutations; a number applies a frequency threshold |
| `sampling` | `distance_bin_width` | Bin width for raw Euclidean distances |
| `output` | `root` | Default output root |
| `output` | `make_plots` | Enable or disable tumour figures |
| `plotting` | `formats` | Output formats selected from PDF, PNG, and SVG |

For example, the following values define a 3D run with `N=300000`, `p=5`,
`n1=100`, target `f_mut=0.35`, and 300 random samples:

```toml
[simulation]
dimension = 3
end_population = 300000
push_radius = 5
mutant_start_population = 100
target_fmut = 0.35

[sampling]
sample_shape = [5, 5, 4]
random_sample_count = 300
mutation_filter = "none"

[output]
root = "results/3d_p5_fmut035"
```

Keep the other required keys from the copied preset. `target_fmut` is an
acceptance criterion, not a forced outcome: a terminal MT fraction outside
`target_fmut ± fmut_tolerance` is recorded as `rejected_fraction`.

Validate and run the new configuration:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1 --validate-only
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1
```

See [docs/PARAMETERS.md](docs/PARAMETERS.md) for every setting, its accepted
range, and the preset defaults.

## Exact sample counts

Successful sampling returns the configured number of valid, non-overlapping
regions at every sampling level, not just the same total across levels. Grid
and margin sampling retain the existing placement when it is complete. If a
level is incomplete, the code tries disjoint valid tilings with shifted origins
and assigns blocks near the original target positions. Random sampling also
searches shifted tilings when its initial search is incomplete. Neither block
size nor minimum occupancy is relaxed, and blocks are never duplicated.

If no sufficient placement is found, `sample_tumour` throws
`IncompleteSamplingError` before constructing samples or pairs. The Julia API
option `require_complete=false` is for diagnostic inspection of partial
placements only; `save_results` refuses to publish incomplete outputs. These
safeguards do not regenerate or change previously published results.

## Output files

Results are written below `[output].root`, or below the path supplied with
`--output-root`. A single tumour uses the following directory layout:

```text
<output-root>/
└── dimension_3d/
    └── p_5/
        └── fmut_0.35/
            └── tumour_0001/
```

| File | Description |
|---|---|
| `run_metadata.toml` | Run status, parameters, seeds, metric definitions, and figure names |
| `tumour_summary.csv` | One-row summary of population, MT fraction, iterations, and status |
| `tumour_state.jld2` | Lattice and lineage state when `save_state=true` |
| `<method>_samples.csv.gz` | Sample IDs, centres, occupancy, MT fraction, mutation IDs, and sampling seed |
| `<method>_pairs.csv.gz` | Sample-pair coordinates, raw Euclidean distance, Jaccard index, MT fractions, and sampling seed |
| `sampling_summary.csv` | Pair counts and Jaccard-index statistics by distance bin |
| `tumour.pdf`, `tumour.png`, `tumour.svg` | Tumour figures in the configured formats |

`<method>` is `random`, `grid`, or `margin`. Only enabled methods produce their
corresponding sample and pair files. A true zero Jaccard index is stored as
`0.0`; only an empty mutation union is stored as missing.

Every run ends with one of four statuses:

| Status | Meaning |
|---|---|
| `complete` | The final population and requested MT-fraction interval were reached |
| `rejected_fraction` | Growth finished, but the realized MT fraction was outside the accepted interval |
| `extinct` | The living-cell population reached zero |
| `simulation_failed` | The configured simulation limit was reached before completion |

All statuses retain `run_metadata.toml` and `tumour_summary.csv`. Sampling files
and figures are produced only for `complete` runs. See
[docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md) for the complete schemas and
metric definitions.

## Batch execution

A batch configuration runs multiple independent tumours. Each `[[jobs]]`
entry selects a configuration and a unique tumour ID:

```toml
max_parallel = 4

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 1

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 2
```

Save the file as `config/batches/my_batch.toml`, then validate and run it:

```bash
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml --validate-only
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml \
  --output-root results/batch --max-parallel 4
```

The batch runner writes `batch_status.csv` and one child-process log per job
under `logs/`. It records each terminal status and does not retry a tumour.

## Tests

Run the complete test suite:

```bash
julia +1.12.6 --project=. -e 'using Pkg; Pkg.test()'
```

Small end-to-end checks are available for both dimensions:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/2d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_2d --overwrite
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/3d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_3d --overwrite
```

## Citation and license

Citation metadata are provided in [CITATION.cff](CITATION.cff). This project is
released under the [MIT License](LICENSE).
