# SpatialTumorGrowth

Julia code for running one independent two- or three-dimensional spatial tumour
simulation from a TOML configuration file.

The complete workflow below is written for macOS with zsh or bash. Windows is
covered only for Julia installation.

中文说明：[README.zh-CN.md](README.zh-CN.md)

## Example simulation results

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

## 1. Install

### macOS

Install Juliaup:

```bash
curl -fsSL https://install.julialang.org | sh
```

Close and reopen Terminal, then install Julia 1.12.6:

```bash
juliaup add 1.12.6
juliaup default 1.12.6
julia +1.12.6 --version
```

Clone the repository and enter its root directory:

```bash
git clone https://github.com/Bio421/SpatialMutantSimulation.git
cd SpatialMutantSimulation
```

Install and precompile the dependencies, then select headless plotting for the
current Terminal session:

```bash
julia +1.12.6 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
export GKSwstype=100
```

### Windows installation only

Install Juliaup from the Microsoft Store with `winget`, then install Julia
1.12.6:

```powershell
winget install --name Julia --id 9NJNWW8PVKMN -e -s msstore
juliaup add 1.12.6
juliaup default 1.12.6
```

The remaining commands in this README use macOS shell syntax.

## 2. Run one tumour

The supplied presets are:

- `config/presets/2d.toml`: 2D, `N=100000`, 100 random samples.
- `config/presets/3d.toml`: 3D, `N=300000`, 300 random samples.

Validate a configuration without starting a simulation:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/2d.toml --tumour-id 1 --validate-only
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 --validate-only
```

Remove `--validate-only` to run exactly one tumour:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1
```

Use a different output root when needed:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 \
  --output-root results/my_run
```

Each independent tumour must have a unique positive `--tumour-id`. Add
`--overwrite` only when intentionally replacing that tumour's existing output.

## 3. Find the output files

Outputs are written below `[output].root`, or below the directory passed with
`--output-root`. One tumour uses this directory structure:

```text
<output-root>/
└── dimension_3d/
    └── p_5/
        └── fmut_0.35/
            └── tumour_0001/
```

The tumour directory can contain:

| File | Contents |
|---|---|
| `run_metadata.toml` | Run status, parameters, seeds, and generated figure names |
| `tumour_summary.csv` | One-row tumour-level summary |
| `tumour_state.jld2` | Saved lattice and lineage state when `save_state=true` |
| `random_samples.csv.gz` | Random sample locations and sample statistics |
| `grid_samples.csv.gz` | Grid sample locations and sample statistics |
| `margin_samples.csv.gz` | Margin sample locations and sample statistics |
| `random_pairs.csv.gz` | Random-sample pair distances and JI values |
| `grid_pairs.csv.gz` | Grid-sample pair distances and JI values |
| `margin_pairs.csv.gz` | Margin-sample pair distances and JI values |
| `sampling_summary.csv` | Distance-bin summary when `save_summary=true` |
| `tumour.pdf`, `tumour.png` | Tumour figures when `make_plots=true` |

Only enabled sampling methods produce sample and pair files. Extinct, rejected,
or failed tumours retain metadata and the tumour summary but do not produce
sampling files or figures. A batch output root also contains `batch_status.csv`
and one child-process log per job under `logs/`.

## 4. Set parameters

Do not edit the supplied presets directly. Copy the closest preset and edit the
copy:

```bash
cp config/presets/3d.toml config/my_3d.toml
vim config/my_3d.toml
```

In Vim, press `i` to edit, press `Esc`, type `:wq`, and press Enter to save and
quit. Use `:q!` to quit without saving.

The commonly changed TOML keys are:

| Section | Key | Meaning |
|---|---|---|
| `simulation` | `dimension` | `2` or `3` |
| `simulation` | `end_population` | Final living-cell count `N` |
| `simulation` | `push_radius` | Euclidean pushing/search distance `p` |
| `simulation` | `mutant_start_population` | Population `n1` at which MT is introduced |
| `simulation` | `mt_fitness` | Additive MT birth-rate advantage |
| `simulation` | `target_fmut` | Requested terminal MT fraction, from `0.0` to `1.0` |
| `simulation` | `fmut_tolerance` | Allowed half-width around `target_fmut` |
| `simulation` | `master_seed` | Root seed for reproducible independent runs |
| `sampling` | `methods` | Any unique subset of `random`, `grid`, `margin` |
| `sampling` | `sample_shape` | Sample dimensions; two values for 2D, three for 3D |
| `sampling` | `random_sample_count` | Number of requested random samples `Q` |
| `sampling` | `grid_line_counts` | Spatial levels used by grid and margin sampling |
| `sampling` | `minimum_occupancy` | Minimum occupied fraction of an accepted sample |
| `sampling` | `max_attempts` | Maximum placement attempts |
| `sampling` | `mutation_filter` | `"none"` keeps all mutations; a value in `[0,1]` applies a within-sample frequency threshold |
| `sampling` | `distance_bin_width` | Raw Euclidean-distance bin width |
| `output` | `root` | Output root directory |
| `output` | `make_plots` | `true` or `false` |
| `output` | `overwrite` | Allow replacement of the same tumour directory |
| `plotting` | `formats` | Any unique subset of `"pdf"`, `"png"`, `"svg"` |
| `plotting` | `dpi` | Raster output resolution |

For example, after copying `3d.toml`, set `p=5`, target `f_mut=0.35`,
`N=300000`, `n1=100`, and 300 random samples by changing these existing lines:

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

Keep the other required keys from the copied preset. Then validate and run it:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1 --validate-only
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1
```

All keys, ranges, and defaults are listed in
[docs/PARAMETERS.md](docs/PARAMETERS.md).

## 5. Run independent tumours in parallel

Create a batch TOML file. Every `[[jobs]]` entry runs one independent tumour:

```toml
max_parallel = 4

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 1

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 2
```

Validate the batch, then run it:

```bash
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml --validate-only
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml \
  --output-root results/batch --max-parallel 4
```

## 6. Test the code

Run the complete test suite:

```bash
julia +1.12.6 --project=. -e 'using Pkg; Pkg.test()'
```

Run small end-to-end 2D and 3D checks:

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/2d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_2d --overwrite
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/3d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_3d --overwrite
```
