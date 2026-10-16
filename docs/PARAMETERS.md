# Configuration parameters

One TOML file describes exactly one tumour model and one execution of each enabled sampling method. Numeric intervals below are enforced when the configuration is loaded.

## `[simulation]`

| Field / TOML key | Julia type | 2D default | 3D default | Valid values | Units and effect |
|---|---|---:|---:|---|---|
| dimension | `Int` | 2 | 3 | 2 or 3 | Lattice dimension |
| end_population | `Int` | 100000 | 300000 | >0 | Terminal living-cell count `N` |
| birth_rate | `Float64` | 1.0 | 1.0 | ≥0 | WT per-cell birth rate |
| death_rate | `Float64` | 0.2 | 0.2 | ≥0 | Per-cell death rate |
| push_radius | `Int` | 1 | 1 | >0 | Maximum raw Euclidean search distance `p` |
| mutant_start_population | `Int` | 100 | 100 | >0 | Population threshold `n₁`; a value above `N` disables focal MT introduction |
| mutation_rate | `Float64` | 10.0 | 10.0 | ≥0 | Poisson mean passenger burden per division ID |
| mt_fitness | `Float64` | 0.5 | 0.5 | any finite value yielding nonnegative MT birth | Additive MT birth-rate advantage |
| target_fmut | `Float64` | 0.5 | 0.5 | [0,1] | Requested terminal MT fraction |
| fmut_tolerance | `Float64` | 0.03 | 0.03 | [0,1] | Half-width of target band; the band may extend beyond [0,1] at an endpoint |
| trigger_mode | `Symbol` | `final` | `final` | `final`, `cross` | Accept at `N`, or upon guarded target crossing |
| cross_min_fraction | `Float64` | 0.33 | 0.33 | [0,1] | Minimum fraction of `N` before cross acceptance |
| initial_lattice_side | `Int` | 20 | 20 | >0 | Initial side length in lattice sites |
| max_events | `Int` | 1000000 | 3000000 | >0 | Safety limit on stochastic events |
| master_seed | `UInt64` | 20260826 | 20260826 | 0…2⁶⁴−1 | Root deterministic seed |
| rng_policy | `Symbol` | `split` | `split` | `split`, `legacy_2d`, `legacy_3d` | Independent or historical RNG ordering |

For mutant count `M` and WT count `W`, the four event propensities are

```math
r_{M,b}=(b+s)M,\quad r_{W,b}=bW,\quad r_{M,d}=dM,\quad r_{W,d}=dW.
```

An event is drawn proportionally to these propensities. If the population becomes zero, the terminal status is `extinct`; no sampling or retry occurs.

## `[sampling]`

| Field / TOML key | Julia type | 2D default | 3D default | Valid values | Units and effect |
|---|---|---:|---:|---|---|
| methods | `Vector{Symbol}` | all three | all three | unique subset of `random`, `grid`, `margin` | Each enabled method runs once |
| sample_shape | `NTuple{D,Int}` | `[10,10]` | `[5,5,4]` | each axis >0 | Block dimensions in lattice sites |
| random_sample_count | `Int` | 100 | 300 | >0 | Requested non-overlapping random blocks |
| grid_line_counts | `Vector{Int}` | 2…16 | 2…16 | nonempty; unique values >0 | Grid/margin sampling levels |
| minimum_occupancy | `Float64` | 0.90 | 0.90 | [0,1] | Required occupied fraction of a block |
| max_attempts | `Int` | 20000 | 60000 | >0 | Placement search safety limit |
| mutation_filter | `Union{Nothing,Float64}` | `none` | `none` | `"none"` or [0,1] | Optional within-sample mutation-frequency threshold |
| distance_bin_width | `Float64` | 5.0 | 5.0 | >0 | Raw-distance summary bin width |

Every successful call obtains exactly the requested number at each level.
Complete original placements are unchanged. Incomplete levels are recovered
using shifted, non-overlapping valid tilings near their original targets.
If this bounded search still cannot supply enough regions, `sample_tumour`
throws `IncompleteSamplingError`; it never relaxes shape or occupancy or
duplicates samples. `require_complete=false` is a Julia API option for
inspecting partial placements, not a production-output configuration.

For occupied sample cells with lineage sets `L₁,…,Lₙ`, an optional numeric threshold `q` retains mutation `m` when

```math
\frac{\#\{i:m\in L_i\}}{n}\ge q.
```

With `mutation_filter="none"`, all observed mutation IDs are retained. Sample-centre distance is never normalized:

```math
d(\mathbf{x},\mathbf{y})=\sqrt{\sum_{k=1}^{D}(x_k-y_k)^2}.
```

If mutation ID `m` has stored Poisson burden `w_m`, weighted JI is

```math
JI(A,B)=\frac{\sum_{m\in A\cap B}w_m}{\sum_{m\in A\cup B}w_m}.
```

A zero numerator with positive denominator is `0.0`. A zero-weight union is `missing` with `empty_union=true`. Bins start at `floor(d / distance_bin_width) * distance_bin_width`.

## `[output]`

| Field / TOML key | Julia type | 2D default | 3D default | Valid values | Effect |
|---|---|---:|---:|---|---|
| root | `String` | `results/2d` | `results/3d` | nonempty path | Root output directory |
| save_pairs | `Bool` | true | true | Boolean | Write per-method pair files |
| save_summary | `Bool` | true | true | Boolean | Write binned summaries |
| save_state | `Bool` | true | true | Boolean | Write auditable JLD2 state, including terminal extinct state |
| make_plots | `Bool` | true | true | Boolean | Enable configured figures in workflows |
| overwrite | `Bool` | false | false | Boolean | Permit replacement of this exact tumour directory |

## `[plotting]`

| Field / TOML key | Julia type | 2D default | 3D default | Valid values | Effect |
|---|---|---:|---:|---|---|
| formats | `Vector{Symbol}` | PDF, PNG | PDF, PNG | unique subset of PDF/PNG/SVG | Saved figure formats |
| dpi | `Int` | 600 | 600 | >0 | Raster resolution |
| show_sampling | `Bool` | true | true | Boolean | Overlay neutral sampling marks |

WT is fixed to pure blue and MT to pure red. Three-dimensional views default to
solid exposed voxel faces with common centred cubic bounds and camera angles
`(38,22)`, `(158,22)`, and `(278,22)`. A face between two occupied voxels is
internal and is not rendered; a face next to a genuinely empty lattice site is
retained. This removes artificial scatter-marker gaps without filling true
empty space. `plot_sampling_positions` overlays sample centres as black
diamonds. Rendering mode is an API option rather than a TOML field: pass
`rendering=:surface_markers` to `plot_tumour` only when the older marker view is
required. `plot_tumour_publication_exact` remains the separate historical exact
reproduction entry point.

## External batch configuration

| Field / TOML key | Julia type | Default | Valid values | Effect |
|---|---|---:|---|---|
| max_parallel | `Int` | 1 | >0 | Maximum independent child processes |
| jobs[].config_path | `String` | — | existing single-tumour TOML | Child configuration |
| jobs[].tumour_id | `Int` | — | >0; unique per resolved config | Deterministic independent tumour ID |

Batch execution records child status but never retries, replaces, or aggregates scientific results.
