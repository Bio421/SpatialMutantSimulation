# SpatialTumorGrowth 2D/3D Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox - [ ] syntax for tracking.

**Goal:** Build a reproducible Julia package that runs the validated two- and three-dimensional spatial tumour models through one configuration, simulation, sampling, output, and plotting interface.

**Architecture:** A dimension-neutral core owns lineage, event, mutation, Jaccard, seed, configuration, output, and orchestration logic. Geometry2D and Geometry3D preserve the dimension-specific Euclidean search and pushing rules, while strategy modules implement random, grid, and margin sampling once per independent tumour.

**Tech Stack:** Julia 1.12.6 via Juliaup; Random, Statistics, Dates, SHA, TOML, Printf, LinearAlgebra; ArgParse, CSV, CodecZlib, Colors, Combinatorics, DataFrames, Distributions, JLD2, Plots, StatsBase; Test for verification.

**Spec:** docs/design/spatial-tumour-growth-design.md

## Global Constraints

- Work only inside E:/spatial_simulation/sim3d_github except for read-only execution of the listed baselines in E:/spatial_simulation.
- Do not alter the original two-dimensional or three-dimensional scientific algorithms before their fixtures are captured.
- Do not initialize Git, create commits, configure remotes, or push. Review checkpoints replace commit steps in this plan.
- Use Juliaup with Julia 1.12.6 and lock package versions in Manifest.toml.
- Code and docstrings are English; README documentation is English and Chinese.
- Two-dimensional production defaults are N=100_000, sample shape 10x10, and 100 random samples.
- Three-dimensional production defaults are N=300_000, sample shape 5x5x4, and 300 random samples.
- Both dimensions default to random, grid, and margin sampling, each executed once per independent tumour.
- More repeats are represented by more independent tumours, not repeated sampling of the same tumour.
- The default mutation filter is none; a numeric within-sample frequency threshold is optional.
- Jaccard similarity is weighted by the Poisson mutation burden attached to lineage mutation identifiers.
- Retain ordinary zero-intersection JI as 0.0 and represent an empty weighted union separately as missing plus empty_union=true.
- Use raw Euclidean lattice distance only. Do not add normalized-distance fields or alter the existing distance-bin width.
- The core must not contain fixed p or f_mut values; presets and user configuration provide them.
- WT is blue and MT is red in publication plots.
- Use apply_patch for file content changes.

### Development-shell Julia command

The current Codex PowerShell PATH does not expose the Juliaup shim. Before running any command in this plan, set and verify:

~~~powershell
$JuliaExe = 'C:\Users\Zixua\.julia\juliaup\julia-1.12.6+0.x64.w64.mingw32\bin\julia.exe'
& $JuliaExe --version
~~~

Expected: julia version 1.12.6. The generated repository scripts and README must remain portable and discover Julia through Juliaup; they must not contain this development-machine absolute path.

---

## File and responsibility map

### Package entry and shared types

- **src/SpatialTumorGrowth.jl**: package entry, includes, exports, and no import-time side effects.
- **src/Types.jl**: CellLineage, TumourState, configuration, result, sample, and pair types.
- **src/Config.jl**: single-run and external-batch TOML parsing, validation, and metadata conversion.
- **src/Presets.jl**: programmatic 2D and 3D defaults matching the TOML presets.

### Scientific core and geometry

- **src/Core/Events.jl**: population event rates, event selection, and one-shot MT trigger.
- **src/Core/Lineage.jl**: lineage construction and lineage identifier traversal.
- **src/Core/Mutations.jl**: Poisson weights and optional within-sample mutation filtering.
- **src/Core/Similarity.jl**: weighted Jaccard and empty-union handling.
- **src/Core/Seeds.jl**: stable SplitMix64 seed derivation.
- **src/Geometry/Geometry2D.jl**: 2D shells, nearest empty site, push path, movement, and lattice expansion.
- **src/Geometry/Geometry3D.jl**: 3D versions preserving the current p=50 search optimization.
- **src/Simulation.jl**: dimension-dispatched tumour growth without file output.

### Sampling, persistence, and presentation

- **src/Sampling/Sampling.jl**: common sample extraction, pair generation, and strategy dispatch.
- **src/Sampling/RandomSampling.jl**: constrained, non-overlapping random patches.
- **src/Sampling/GridSampling.jl**: lines_num=2:16 grid layouts.
- **src/Sampling/MarginSampling.jl**: margin layouts matched to grid sample counts.
- **src/Output.jl**: schema conversion, compressed CSV, metadata, optional JLD2, atomic publication, and completeness.
- **src/Run.jl**: one-tumour orchestration with deterministic growth and method seeds.
- **src/Plotting/Plotting2D.jl**: 2D tumour and sampling-position figures.
- **src/Plotting/Plotting3D.jl**: blue WT/red MT surface and slice figures.

### Commands, presets, documentation, and tests

- **bin/run_simulation.jl**: one condition and tumour CLI.
- **bin/run_batch.jl**: external controller that starts independent single-tumour processes.
- **scripts/run_autopilot.ps1**: Juliaup launcher and independent-tumour concurrency limit.
- **config/presets/2d.toml**, **3d.toml**, **legacy_2d.toml**, **legacy_3d.toml**: current defaults and exact legacy modes.
- **test/fixtures/**: immutable hashes and compact baseline snapshots.
- **test/test_*.jl**: focused tests aligned with the module boundaries.
- **docs/PARAMETERS.md**, **docs/OUTPUT_FORMAT.md**, **README.md**, **README.zh-CN.md**: user documentation.

---

### Task 1: Freeze baselines and create a loadable Julia package

**Files:**
- Create: baseline-files.sha256 under test/fixtures/
- Create: Project.toml
- Create: src/SpatialTumorGrowth.jl
- Create: test/runtests.jl
- Create: test/test_package.jl
- Create: legacy/README.md
- Move without editing after hash verification: sampling.jl to legacy/sampling2d_legacy.jl

**Interfaces:**
- Consumes: the seven baseline files and hashes listed below.
- Produces: a loadable SpatialTumorGrowth module with VERSION = v"0.1.0-DEV".

- [ ] **Step 1: Verify the immutable baseline hashes**

Run:

~~~powershell
$baselinePaths = @(
  'E:\spatial_simulation\sim3d_github\sampling.jl'
  'E:\spatial_simulation\sampling3d.jl'
  'E:\spatial_simulation\sampling3d_core.jl'
  'E:\spatial_simulation\sampling3d_io.jl'
  'E:\spatial_simulation\run3d_batch.jl'
  'E:\spatial_simulation\run3d_autopilot.ps1'
  'E:\spatial_simulation\sim3d_conditions.toml'
)
Get-FileHash -Algorithm SHA256 -LiteralPath $baselinePaths
~~~

Expected hashes:

~~~text
sampling.jl             FE373D2E3A60BE7600483B57C5085F98708C9649EAC56FF3477B85D32AD19389
sampling3d.jl           5A1FECCF05C5776039F1C2025DCF258E5214FE85F0C3D802BB237007A2CC6AA4
sampling3d_core.jl      77DD11F6EF1FF073FAF933AE6BC6B3F5A34F4BF49791238B9F81DBF522C12E9F
sampling3d_io.jl        95EBBBA059A7E7AAE18C056CEC6CA275B682B0EA3AA56D1B45D5979A7BB0CFD9
run3d_batch.jl          9E6BA5DC59B5274BB7967D9BAF9FF2CEB2EB5DCBC822DE395643BAC6C0532353
run3d_autopilot.ps1     244D0A30052620A23CF636A2717921375F9AB9EBED2C1A175A1E96F473B138F3
sim3d_conditions.toml   BDDAE921D5954F5E14BE919EABA63AF8CBCA2CDFCEC8A28B54B950015467F386
~~~

If any hash differs, stop and inspect that file before proceeding because the reference changed after planning.

- [ ] **Step 2: Save the hash manifest and archive the added 2D script**

Write the exact hash block above to test/fixtures/baseline-files.sha256. Move sampling.jl to legacy/sampling2d_legacy.jl without modifying its bytes, then verify its SHA256 remains FE373D2E3A60BE7600483B57C5085F98708C9649EAC56FF3477B85D32AD19389.

legacy/README.md must state that the file is a read-only scientific reference, is not loaded by the package, and must not be edited to fix package behavior.

- [ ] **Step 3: Write the failing package-load test**

~~~julia
# test/runtests.jl
using Test
using SpatialTumorGrowth

include("test_package.jl")
~~~

~~~julia
# test/test_package.jl
@testset "package entry has no side effects" begin
    @test SpatialTumorGrowth.VERSION == v"0.1.0-DEV"
    @test !isdefined(SpatialTumorGrowth, :task_id)
    @test !isdefined(SpatialTumorGrowth, :OUTPUT_DIR)
end
~~~

- [ ] **Step 4: Run the test to verify the package does not yet load**

Run:

~~~powershell
& $JuliaExe --project=. -e "using Pkg; Pkg.test()"
~~~

Expected: failure because Project.toml and the package entry do not exist.

- [ ] **Step 5: Create Project.toml and the minimal package entry**

Project.toml starts with:

~~~toml
name = "SpatialTumorGrowth"
uuid = "2200417d-24f8-45ac-9608-01875400f23c"
authors = ["Zixuan Yang"]
version = "0.1.0-DEV"

[deps]
ArgParse = "c7e460c6-2fb9-53a9-8c5b-16f535851c63"
CSV = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
CodecZlib = "944b1d66-785c-5afd-91f1-9de20f533193"
Colors = "5ae59095-9a9b-59fe-a467-6f913c188581"
Combinatorics = "861a8166-3701-5b0c-9a16-15d98fcdc6aa"
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
Dates = "ade2ca70-3891-5945-98fb-dc099432e06a"
Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
JLD2 = "033835bb-8acc-5ee8-8aae-3f567f8a3819"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
SHA = "ea8e919c-243c-51af-8825-aaa63cd721ce"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
StatsBase = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
TOML = "fa267f1f-6049-4f14-aa54-33bafae1ed76"

[compat]
julia = "1.12"

[extras]
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[targets]
test = ["Test"]
~~~

~~~julia
module SpatialTumorGrowth

const VERSION = v"0.1.0-DEV"

export VERSION

end
~~~

- [ ] **Step 6: Instantiate, lock, and rerun the test**

Run:

~~~powershell
& $JuliaExe --project=. -e "using Pkg; Pkg.instantiate(); Pkg.resolve(); Pkg.test()"
~~~

Expected: Manifest.toml is created and test_package passes.

- [ ] **Step 7: Review checkpoint**

Confirm that no output directory was created by using SpatialTumorGrowth and that the archived 2D hash is unchanged.

---

### Task 2: Capture compact legacy fixtures before refactoring

**Files:**
- Create: scripts/generate_legacy_fixtures.jl
- Create: test/fixtures/legacy_2d/core.toml
- Create: test/fixtures/legacy_3d/core.toml
- Create: test/test_fixture_integrity.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: legacy/sampling2d_legacy.jl and the read-only 3D baselines in E:/spatial_simulation.
- Produces: deterministic fixture fields for nearest-site search, push paths, lineage IDs, weighted JI, and compact growth summaries.

- [ ] **Step 1: Write the fixture-integrity test before generating files**

~~~julia
# test/test_fixture_integrity.jl
using SHA
using TOML

@testset "legacy fixtures are complete" begin
    root = joinpath(@__DIR__, "fixtures")
    two_d = TOML.parsefile(joinpath(root, "legacy_2d", "core.toml"))
    three_d = TOML.parsefile(joinpath(root, "legacy_3d", "core.toml"))
    required = Set(["seed", "nearest_distance2", "nearest_coordinate",
                    "push_path", "lineage_ids", "weighted_ji",
                    "empty_union_ji"])
    @test required ⊆ Set(keys(two_d))
    @test required ⊆ Set(keys(three_d))
    @test two_d["dimension"] == 2
    @test three_d["dimension"] == 3
end
~~~

Add include("test_fixture_integrity.jl") to test/runtests.jl.

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: failure because the fixture TOML files do not exist.

- [ ] **Step 3: Implement the fixture generator**

The generator must:

1. Refuse to run unless the hashes from Task 1 match.
2. Load the 2D baseline into a Legacy2D module with ARGS set to 1, 5, 100, 10, 0.5, 10.
3. Load sampling3d_core.jl into a separate Legacy3DCore module.
4. Seed each deterministic call with UInt64(20260826).
5. Use fully occupied 11x11 and 11x11x11 lattices with explicitly opened nearest sites.
6. Construct the lineage root 0 -> child 4 -> leaf 9 and record legacy lineage IDs [9,4], excluding root 0; also record weighted JI for weights [1,2,3,4,5] and the empty-union result.
7. Write TOML using TOML.print with sorted keys.

The core of the script is:

~~~julia
const WORKSPACE = normpath(joinpath(@__DIR__, "..", ".."))
const PROJECT = normpath(joinpath(@__DIR__, ".."))

module Legacy2D
empty!(ARGS)
append!(ARGS, ["1", "5", "100", "10", "0.5", "10"])
include(joinpath(Main.PROJECT, "legacy", "sampling2d_legacy.jl"))
end

module Legacy3DCore
include(joinpath(Main.WORKSPACE, "sampling3d_core.jl"))
end

function write_fixture(path, values)
    mkpath(dirname(path))
    open(path, "w") do io
        TOML.print(io, values; sorted=true)
    end
end
~~~

Use explicit test lattices:

~~~julia
tissue2 = ones(Int, 11, 11)
tissue2[6, 6] = 1
tissue2[9, 10] = 0

tissue3 = ones(Int, 11, 11, 11)
tissue3[6, 6, 6] = 1
tissue3[9, 10, 6] = 0
~~~

Record missing JI as the string "missing" and record empty_union_ji as true so TOML does not need a missing-value convention.

- [ ] **Step 4: Generate fixtures in a clean Julia process**

Run:

~~~powershell
& $JuliaExe --project=. scripts/generate_legacy_fixtures.jl
~~~

Expected: two TOML files are created and the generator prints their SHA256 values.

- [ ] **Step 5: Rerun fixture integrity**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: test_fixture_integrity passes.

- [ ] **Step 6: Review checkpoint**

Read both fixture files and confirm that all distance fields are squared integer search distances or raw Euclidean distances; neither fixture may contain a normalized-distance key.

---

### Task 3: Add typed configuration, presets, and result containers

**Files:**
- Create: src/Types.jl
- Create: src/Config.jl
- Create: src/Presets.jl
- Create: config/presets/2d.toml
- Create: config/presets/3d.toml
- Create: config/presets/legacy_2d.toml
- Create: config/presets/legacy_3d.toml
- Create: test/test_config.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: only TOML dictionaries and standard Julia values.
- Produces: SimulationConfig{D}, SamplingConfig{D}, OutputConfig, PlottingConfig, RunConfig{D}, BatchJob, BatchConfig, TumourState{D}, SimulationResult{D}, SampleRecord{D}, PairRecord{D}, SamplingResult{D}, and RunResult{D}.
- Produces: load_config(path)::RunConfig, load_batch_config(path)::BatchConfig, validate(config), default_2d(), and default_3d().

- [ ] **Step 1: Write failing configuration tests**

~~~julia
# test/test_config.jl
@testset "dimension presets" begin
    c2 = load_config(joinpath(@__DIR__, "..", "config", "presets", "2d.toml"))
    @test c2.simulation isa SimulationConfig{2}
    @test c2.simulation.end_population == 100_000
    @test c2.sampling.sample_shape == (10, 10)
    @test c2.sampling.random_sample_count == 100
    @test c2.sampling.methods == [:random, :grid, :margin]
    @test c2.sampling.mutation_filter === nothing
    @test c2.sampling.grid_line_counts == collect(2:16)

    c3 = load_config(joinpath(@__DIR__, "..", "config", "presets", "3d.toml"))
    @test c3.simulation isa SimulationConfig{3}
    @test c3.simulation.end_population == 300_000
    @test c3.sampling.sample_shape == (5, 5, 4)
    @test c3.sampling.random_sample_count == 300
    @test c3.sampling.methods == [:random, :grid, :margin]
    @test c3.sampling.mutation_filter === nothing
end

@testset "single-run parsing and validation" begin
    legacy3 = load_config(joinpath(@__DIR__, "..", "config", "presets",
                                   "legacy_3d.toml"))
    @test legacy3 isa RunConfig{3}
    @test_throws ArgumentError SamplingConfig{2}(
        [:random], (10, 10), 100, collect(2:16), 1.01, 20_000, nothing, 5.0)
    @test_throws ArgumentError SamplingConfig{3}(
        [:random], (5, 5, 4), 300, collect(2:16), 0.90, 60_000, -0.1, 5.0)
end
~~~

The legacy_3d fixture expands four p values times five target f_mut values, hence 20 conditions; it does not create tumours during parsing.

- [ ] **Step 2: Run the focused tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: undefined configuration types and missing preset files.

- [ ] **Step 3: Define stable types in Types.jl**

Use these exact field names and order:

~~~julia
struct CellLineage
    parent_info::Union{Nothing,CellLineage}
    divide_id::UInt32
    generation::Int
end

mutable struct TumourState{D}
    lattice::Array{Int,D}
    cell_lineages::Vector{CellLineage}
    mutant_ids::Set{Int}
    primary_count::Int
    mutant_count::Int
    division_count::Int
    event_count::Int
    mutation_weights::Vector{Int}
end

struct SimulationConfig{D}
    end_population::Int
    birth_rate::Float64
    death_rate::Float64
    push_radius::Int
    mutant_start_population::Int
    mutation_rate::Float64
    mt_fitness::Float64
    target_fmut::Float64
    fmut_tolerance::Float64
    trigger_mode::Symbol
    cross_min_fraction::Float64
    initial_lattice_side::Int
    max_events::Int
end

struct SamplingConfig{D}
    methods::Vector{Symbol}
    sample_shape::NTuple{D,Int}
    random_sample_count::Int
    grid_line_counts::Vector{Int}
    minimum_occupancy::Float64
    max_attempts::Int
    mutation_filter::Union{Nothing,Float64}
    distance_bin_width::Float64
end

struct OutputConfig
    root::String
    save_pairs::Bool
    save_summary::Bool
    save_state::Bool
    make_plots::Bool
    overwrite::Bool
end

struct PlottingConfig
    formats::Vector{Symbol}
    dpi::Int
    show_sampling::Bool
end

struct RunConfig{D}
    simulation::SimulationConfig{D}
    sampling::SamplingConfig{D}
    output::OutputConfig
    plotting::PlottingConfig
    master_seed::UInt64
    rng_policy::Symbol
end

struct BatchJob
    config_path::String
    tumour_id::Int
end

struct BatchConfig
    jobs::Vector{BatchJob}
    max_parallel::Int
end
~~~

Define the result records with these exact fields:

~~~julia
struct SampleRecord{D}
    id::Int
    level::Int
    center::NTuple{D,Int}
    indices::CartesianIndices{D}
    mutation_ids::Set{Int}
    mutant_fraction::Float64
    occupied::Int
    occupancy::Float64
end

struct PairRecord{D}
    level::Int
    sample_i::Int
    sample_j::Int
    center_i::NTuple{D,Int}
    center_j::NTuple{D,Int}
    distance::Float64
    ji::Union{Missing,Float64}
    empty_union::Bool
    sample_mut_frac_i::Float64
    sample_mut_frac_j::Float64
end

struct SamplingResult{D}
    method::Symbol
    status::Symbol
    requested::Int
    samples::Vector{SampleRecord{D}}
    pairs::Vector{PairRecord{D}}
    attempts::Int
    seed::UInt64
    reason::Union{Nothing,String}
end

struct SimulationResult{D}
    status::Symbol
    state::TumourState{D}
    realized_fmut::Union{Missing,Float64}
    target_fmut::Float64
    population::Int
    iterations::Int
    seed::UInt64
    reason::Union{Nothing,String}
end

struct RunResult{D}
    tumour_id::Int
    simulation::SimulationResult{D}
    sampling::Dict{Symbol,SamplingResult{D}}
end
~~~

- [ ] **Step 4: Implement validation before TOML parsing**

Validation must enforce positive N, p, n1, sample axes, sample count, placement max attempts, distance-bin width, tumour_id, and batch max_parallel; mutation rate and birth/death rates must be non-negative; target and tolerance bands must stay within [0,1]; minimum occupancy must be in [0,1]; mutation_filter is nothing or a number in [0,1]; methods are unique members of (:random, :grid, :margin); rng_policy is one of (:split, :legacy_2d, :legacy_3d); batch jobs have unique positive tumour IDs and existing config paths; and the tuple length is enforced by SamplingConfig{D}.

The constructor must copy methods and grid_line_counts so callers cannot mutate the validated input vectors after construction.

- [ ] **Step 5: Implement single-run and batch TOML parsing**

load_config(path) reads one dimension, one push_radius, and one target_fmut and returns one RunConfig{D}. The string "none" maps to nothing; a TOML number maps to Float64. load_batch_config reads only external job entries consisting of config_path and tumour_id; it never merges multiple tumours into one RunResult.

The parsing boundary is:

~~~julia
function load_config(path::AbstractString)
    raw = TOML.parsefile(path)
    dimension = Int(raw["simulation"]["dimension"])
    dimension in (2, 3) || throw(ArgumentError(
        "simulation.dimension must be 2 or 3"))
    return dimension == 2 ? _load_config(Val(2), raw, path) :
                            _load_config(Val(3), raw, path)
end
~~~

- [ ] **Step 6: Write the four presets**

2d.toml and 3d.toml each describe one tumour condition with one p and one target f_mut plus the confirmed production sampling sizes. legacy_2d.toml explicitly sets mutation_filter=0.02 and target_fmut=0.7. legacy_3d.toml selects one legacy 3D condition. Multi-condition or multi-tumour runs are represented by separate BatchJob entries that each point to a single-tumour config. Current 2D and 3D presets set methods=["random","grid","margin"] and contain no sampling-replicate count field.

- [ ] **Step 7: Include and export the configuration API**

SpatialTumorGrowth.jl includes Types.jl, Config.jl, and Presets.jl in that order. Export only the stable types, load_config, validate, default_2d, and default_3d.

- [ ] **Step 8: Run configuration tests**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: package, fixture integrity, and configuration tests pass without creating result files.

- [ ] **Step 9: Review checkpoint**

Inspect both current presets and confirm there is no sampling_replicates=10 field. Confirm no normalized distance option exists.

---

### Task 4: Implement lineage, mutation, event, seed, and Jaccard core

**Files:**
- Create: src/Core/Lineage.jl
- Create: src/Core/Mutations.jl
- Create: src/Core/Similarity.jl
- Create: src/Core/Seeds.jl
- Create: src/Core/Events.jl
- Create: test/test_core.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: CellLineage and SimulationConfig{D}.
- Produces: child_lineage, lineage_ids, mutation_ids_for_sample, generate_mutation_weights, weighted_jaccard, derive_seed, population_rates, choose_event, and should_introduce_mutant.

- [ ] **Step 1: Write the failing core tests**

~~~julia
# test/test_core.jl
using Random

@testset "lineage traversal and filtering" begin
    root = CellLineage(nothing, UInt32(1), 1)
    child = CellLineage(root, UInt32(2), 2)
    leaf = CellLineage(child, UInt32(3), 3)
    @test lineage_ids(leaf) == [3, 2]

    lineages = [[1, 2, 99], [1, 2], [1, 3]]
    @test mutation_ids_for_sample(lineages, nothing) == Set([1, 2, 3, 99])
    @test mutation_ids_for_sample(lineages, 2 / 3) == Set([1, 2])
end

@testset "weighted Jaccard keeps true zero values" begin
    weights = [2, 3, 5, 7]
    ji, empty_union = weighted_jaccard(Set([1, 4]), Set([1, 2]), weights)
    @test ji == 2 / 12
    @test !empty_union

    ji, empty_union = weighted_jaccard(Set([1]), Set([2]), weights)
    @test ji == 0.0
    @test !empty_union

    ji, empty_union = weighted_jaccard(Set{Int}(), Set{Int}(), weights)
    @test ismissing(ji)
    @test empty_union
end

@testset "stable independent seeds" begin
    seed = derive_seed(UInt64(20260819), 50, 8000, 1, 1)
    @test seed == derive_seed(UInt64(20260819), 50, 8000, 1, 1)
    @test seed != derive_seed(UInt64(20260819), 50, 8000, 1, 2)
    @test seed != derive_seed(UInt64(20260819), 10, 8000, 1, 1)
end

@testset "one-shot mutant trigger" begin
    @test !should_introduce_mutant(99, 100, true, false)
    @test should_introduce_mutant(100, 100, true, false)
    @test !should_introduce_mutant(100, 100, false, false)
    @test !should_introduce_mutant(100, 100, true, true)
end
~~~

- [ ] **Step 2: Run the focused suite and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: the new core functions are undefined.

- [ ] **Step 3: Implement lineage and mutation helpers**

~~~julia
child_lineage(parent::CellLineage, divide_id::UInt32) =
    CellLineage(parent, divide_id, parent.generation + 1)

function lineage_ids(cell::CellLineage)
    ids = Int[]
    node = cell
    while node.parent_info !== nothing
        push!(ids, Int(node.divide_id))
        node = node.parent_info
    end
    return ids
end

function mutation_ids_for_sample(lineages, threshold::Union{Nothing,Float64})
    isempty(lineages) && return Set{Int}()
    threshold === nothing &&
        return Set(Int(id) for lineage in lineages for id in lineage)
    counts = Dict{Int,Int}()
    for lineage in lineages, id in unique(lineage)
        counts[Int(id)] = get(counts, Int(id), 0) + 1
    end
    required = threshold * length(lineages)
    return Set(id for (id, count) in counts if count >= required)
end

generate_mutation_weights(n::Integer, rate::Real, rng::AbstractRNG) =
    rand(rng, Poisson(rate), n)
~~~

Filtering is within each sample: the denominator is the number of occupied cells in that sample, not the tumour population and not the number of mutation identifiers.

- [ ] **Step 4: Port weighted Jaccard exactly**

~~~julia
function weighted_jaccard(a, b, weights::AbstractVector)
    intersection_weight = sum((weights[Int(id)] for id in a if id in b);
                              init=zero(eltype(weights)))
    union_ids = union(a, b)
    union_weight = sum((weights[Int(id)] for id in union_ids);
                       init=zero(eltype(weights)))
    union_weight == 0 && return (missing, true)
    return (Float64(intersection_weight / union_weight), false)
end
~~~

Do not substitute epsilon for zero and do not coerce missing empty unions to zero.

- [ ] **Step 5: Port stable seed derivation exactly**

~~~julia
@inline function splitmix64(value::UInt64)
    value += 0x9e3779b97f4a7c15
    value = (value ⊻ (value >> 30)) * 0xbf58476d1ce4e5b9
    value = (value ⊻ (value >> 27)) * 0x94d049bb133111eb
    return value ⊻ (value >> 31)
end

function derive_seed(base_seed::Integer, components::Integer...)
    state = splitmix64(UInt64(base_seed))
    for component in components
        state = splitmix64(state ⊻ UInt64(component))
    end
    return state
end
~~~

- [ ] **Step 6: Implement event rates and preserve RNG consumption**

population_rates returns mutant birth, WT birth, mutant death, WT death in that order. choose_event consumes one uniform draw for the legacy exponential waiting time even though elapsed time is not currently returned, then consumes a second uniform draw for event choice.

~~~julia
function population_rates(mutants::Int, wildtype::Int, config)
    return (
        (config.birth_rate + config.mt_fitness) * mutants,
        config.birth_rate * wildtype,
        config.death_rate * mutants,
        config.death_rate * wildtype,
    )
end

function choose_event(mutants::Int, wildtype::Int, config, rng::AbstractRNG)
    rates = population_rates(mutants, wildtype, config)
    total = sum(rates)
    total > 0 || return (:no_event, :none)
    rand(rng)
    r = rand(rng) * total
    limits = cumsum(collect(rates))
    index = findfirst(limit -> r <= limit, limits)
    return ((index <= 2 ? :divide : :death),
            (index in (1, 3) ? :mutant : :wildtype))
end
~~~

- [ ] **Step 7: Add complete English docstrings and exports**

Each helper documents arguments, return values, mutation-filter semantics, RNG consumption, and empty-union behavior. Keep splitmix64 internal; export the remaining stable functions required by tests and later tasks.

- [ ] **Step 8: Run all tests**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: all core tests pass and the fixture files remain unchanged.

- [ ] **Step 9: Review checkpoint**

Compare weighted_jaccard and derive_seed with E:/spatial_simulation/sampling3d_core.jl. Confirm the expressions and integer conversions are identical.

---

### Task 5: Implement exact 2D and 3D Euclidean geometry

**Files:**
- Create: src/Geometry/Geometry2D.jl
- Create: src/Geometry/Geometry3D.jl
- Create: test/test_geometry_2d.jl
- Create: test/test_geometry_3d.jl
- Modify: src/Types.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: Array{Int,D}, integer origins, p, and explicit AbstractRNG.
- Produces: EuclideanShell{D}, build_euclidean_shells(Val(D), p), nearest_empty_candidates, choose_nearest_empty, build_push_path, move_cells_along_path!, and expand_lattice.

- [ ] **Step 1: Write a dimension-independent reference search in tests**

~~~julia
function reference_nearest_candidates(tissue::AbstractArray{<:Integer,D},
                                      origin::NTuple{D,Int}, p::Int) where {D}
    candidates = Tuple{Int,NTuple{D,Int}}[]
    ranges = ntuple(_ -> -p:p, D)
    for offset in Iterators.product(ranges...)
        distance2 = sum(abs2, offset)
        (distance2 == 0 || distance2 > p^2) && continue
        coordinate = ntuple(i -> origin[i] + offset[i], D)
        checkbounds(Bool, tissue, coordinate...) || continue
        tissue[coordinate...] == 0 || continue
        push!(candidates, (distance2, coordinate))
    end
    isempty(candidates) && return (distance2=nothing, candidates=NTuple{D,Int}[])
    best = minimum(first, candidates)
    return (distance2=best,
            candidates=[coordinate for (d, coordinate) in candidates if d == best])
end
~~~

- [ ] **Step 2: Write failing 2D geometry tests**

Test p in (1,5,10,50), boundary origins, no-space results, fixture equivalence, and that a singleton nearest candidate consumes no RNG:

~~~julia
@testset "2D nearest empty search" begin
    for p in (1, 5, 10, 50)
        side = 2p + 5
        origin = (p + 3, p + 3)
        tissue = fill(1, side, side)
        tissue[origin[1] + p, origin[2]] = 0
        expected = reference_nearest_candidates(tissue, origin, p)
        actual = nearest_empty_candidates(
            tissue, origin, build_euclidean_shells(Val(2), p))
        @test Set(actual.candidates) == Set(expected.candidates)
        @test actual.distance2 == expected.distance2
    end

    tissue = fill(1, 5, 5)
    tissue[4, 3] = 0
    a = MersenneTwister(1234)
    b = MersenneTwister(1234)
    @test choose_nearest_empty(
        tissue, (3, 3), build_euclidean_shells(Val(2), 1), a).coordinate == (4, 3)
    @test rand(a, UInt64) == rand(b, UInt64)
end
~~~

- [ ] **Step 3: Write failing 3D geometry tests**

Mirror the 2D test with origins and arrays of length three, and include the current p=50 candidate cases (0,0,-50), (0,0,50), and (30,40,0). Compare candidates as ordered vectors as well as sets because tie order affects the fixed-seed choice.

- [ ] **Step 4: Run geometry tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: EuclideanShell and geometry methods are undefined.

- [ ] **Step 5: Define the shared shell type and nearest-site API**

~~~julia
struct EuclideanShell{D}
    distance2::Int
    offsets::Vector{NTuple{D,Int}}
end

function choose_nearest_empty(tissue, origin, shells, rng::AbstractRNG)
    nearest = nearest_empty_candidates(tissue, origin, shells)
    isempty(nearest.candidates) &&
        return (coordinate=nothing, distance2=nothing, n_candidates=0)
    index = length(nearest.candidates) == 1 ? 1 :
            floor(Int, rand(rng) * length(nearest.candidates)) + 1
    return (coordinate=nearest.candidates[index],
            distance2=nearest.distance2,
            n_candidates=length(nearest.candidates))
end
~~~

- [ ] **Step 6: Port 2D shell order and movement**

Geometry2D loops dx outermost and dy innermost exactly as legacy/sampling2d_legacy.jl. build_push_path preserves the legacy diagonal/axis step construction and shuffle! call. move_cells_along_path! reverses the path once and copies IDs in the same direction as move_cells_along_path. expand_lattice centers the old matrix in a floor(1.25*side) square.

Use explicit coordinate loops rather than Iterators.product in production so equal-distance candidate order matches the baseline.

- [ ] **Step 7: Port 3D shell order and movement**

Geometry3D loops dx outermost, dy next, and dz innermost exactly as sampling3d_core.jl. build_push_path preserves the current order: full 3D diagonals, plane diagonals in (1,2), (1,3), (2,3), pure axes, shuffle!, and cumulative coordinate construction. expand_lattice centers the old array in a floor(1.25*side) cube.

- [ ] **Step 8: Compare against fixtures and legacy randomized cases**

Run 5 randomized arrays for p=1,5,10 and 3 arrays for p=50 in each dimension. Compare nearest squared distance, ordered candidates, selected coordinate for fixed seeds, push path, and lattice after movement.

- [ ] **Step 9: Run all tests**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: both geometry suites and all earlier suites pass.

- [ ] **Step 10: Review checkpoint**

Use a source diff focused on the old and new push-direction bodies. Any changed shuffle position, loop order, tie order, or singleton RNG use must be treated as a scientific regression.

---

### Task 6: Build the dimension-dispatched simulation engine

**Files:**
- Create: src/Simulation.jl
- Create: test/test_simulation.jl
- Create: test/test_legacy_equivalence.jl
- Create: test/helpers.jl
- Create: test/fixtures/legacy_2d/simulation.toml
- Create: test/fixtures/legacy_3d/simulation.toml
- Modify: scripts/generate_legacy_fixtures.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: SimulationConfig{D}, geometry functions, event helpers, and an explicit RNG.
- Produces: initialize_tumour, population, select_live_cell, apply_birth!, apply_death!, realized_fmut, accepts_target, crossed_target, maybe_expand_lattice!, build_simulation_result, finalize_simulation, and run_simulation(config; rng, seed)::SimulationResult{D}.

- [ ] **Step 1: Extend the fixture generator with compact growth snapshots**

For the 2D baseline, include legacy/sampling2d_legacy.jl in a clean process, seed Random with UInt32(20260826), and call main(400). Store outcome tuple length, primary and mutant counts, division count, event count, occupied count, realized f_mut, mutant ID hash, and lattice hash.

For the 3D baseline, execute sampling3d.jl in a separate Julia process with:

~~~text
ARGS = ["1", "5", "100", "10", "0.0", "6"]
SIM3D_SEED = "20260826"
SIM3D_MLIST = "0"
SIM3D_RANDOM_Q = "4"
SIM3D_RANDOM_REPS = "1"
SIM3D_NOPLOT = "1"
~~~

Call main(400; output_dir=mktempdir(), tumour_id=1) and store status, population, iterations, f_mut, target f_mut, and sampling completion. Store SHA256 of canonical comma-separated integer arrays, not Julia object hashes, because object hashes are session-dependent.

- [ ] **Step 2: Write failing simulation tests**

~~~julia
@testset "small 2D simulation is reproducible" begin
    config = small_simulation_config(Val(2);
        end_population=400, push_radius=5, target_fmut=0.7)
    a = run_simulation(config; rng=MersenneTwister(20260826),
                       seed=UInt64(20260826))
    b = run_simulation(config; rng=MersenneTwister(20260826),
                       seed=UInt64(20260826))
    @test a.status == b.status
    @test a.population == b.population
    @test a.iterations == b.iterations
    @test a.realized_fmut == b.realized_fmut
    @test a.state.lattice == b.state.lattice
end

@testset "terminal states are explicit" begin
    extinct = run_simulation(extinction_config(Val(3));
        rng=MersenneTwister(7), seed=UInt64(7))
    @test extinct.status in (:extinct, :complete, :rejected_fraction)
    @test extinct.population >= 0
    @test extinct.iterations <= extinction_config(Val(3)).max_events
end
~~~

small_simulation_config and extinction_config live in test/helpers.jl and construct complete typed configurations with no file output.

test_legacy_equivalence.jl loads both simulation.toml fixture files, runs the matching legacy RNG policy, constructs canonical comma-separated lattice and mutant-ID byte sequences, hashes them with SHA.sha256, and compares every recorded scalar and SHA256 string. Include this file from test/runtests.jl immediately after test_simulation.jl.

- [ ] **Step 3: Run simulation tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: run_simulation and simulation helpers are undefined.

- [ ] **Step 4: Implement initialization and live-cell selection**

initialize_tumour creates an initial side^D zero lattice, places cell ID 1 at ntuple(_ -> div(side,2)+1,D), creates a root CellLineage with divide_id zero, and sets WT count to one.

select_live_cell preserves legacy rejection sampling: draw one coordinate per dimension uniformly from the full lattice until the occupied cell has the requested genotype. Return nothing immediately when the requested genotype population is zero.

Define population(state)=state.primary_count+state.mutant_count and realized_fmut(state)=state.mutant_count/population(state), with missing or an explicit zero only for the extinct state. build_simulation_result creates the typed result and never writes files.

- [ ] **Step 5: Implement birth and death transitions**

apply_birth! must:

1. Find and choose the nearest empty site with the prebuilt shells.
2. Return (false, introduced) without modifying state if no site is available inside p.
3. Build and shuffle the exact pushing path.
4. Move lattice cell IDs along the path.
5. Create two child lineage nodes using one new divide ID.
6. Introduce MT only on the first eligible WT division at population >= n1.
7. Update mutant_ids and WT/MT counters in the same order as the baseline.

apply_death! clears the selected lattice site, removes the ID from mutant_ids when needed, and decrements the matching counter.

- [ ] **Step 6: Implement the growth loop without I/O**

~~~julia
function run_simulation(config::SimulationConfig{D};
                        rng::AbstractRNG,
                        seed::UInt64) where {D}
    validate(config)
    state = initialize_tumour(config)
    shells = build_euclidean_shells(Val(D), config.push_radius)
    introduced = false

    while population(state) < config.end_population &&
          state.event_count < config.max_events
        event, genotype = choose_event(
            state.mutant_count, state.primary_count, config, rng)
        event == :no_event && return build_simulation_result(
            :extinct, state, config, seed; reason="total event rate is zero")
        coordinate = select_live_cell(state, genotype, rng)
        coordinate === nothing && continue
        if event == :divide
            birth_succeeded, introduced = apply_birth!(
                state, coordinate, genotype, introduced, config, shells, rng)
        else
            apply_death!(state, coordinate, genotype)
        end
        state.event_count += 1
        maybe_expand_lattice!(state, coordinate, config)
        crossed_target(state, config) && break
    end

    result = finalize_simulation(state, config, seed)
    if result.status == :complete
        state.mutation_weights = generate_mutation_weights(
            state.division_count, config.mutation_rate, rng)
    end
    return result
end
~~~

Preserve the unused exponential-time uniform draw in choose_event. Generate mutation weights only for accepted tumours, after growth and target classification, using the same growth RNG position as the legacy mode.

- [ ] **Step 7: Implement final status rules**

realized_fmut is mutant_count divided by the actual living population. An empty population returns status extinct. accepts_target uses [target-tolerance, target+tolerance). crossed_target returns true only for trigger_mode=:cross, population >= cross_min_fraction*end_population, and accepts_target=true. maybe_expand_lattice! ports the exact edge threshold and 1.25 centering rule for D. A final or cross-trigger accepted result returns complete. The neutral legacy special case is retained only by legacy_3d.toml through rng_policy=:legacy_3d; normal configurations use the same target-band rule for all fitness values. A result outside the band returns rejected_fraction while retaining its state for audit. Reaching max_events returns simulation_failed with reason="maximum event count reached".

- [ ] **Step 8: Match compact fixtures**

Run the 2D and 3D fixed-seed cases under the corresponding legacy RNG policy. Compare every stored scalar and canonical hash. For the split RNG policy, compare two identical invocations rather than requiring equality with the legacy single-stream sampling order.

- [ ] **Step 9: Run all tests**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: core, geometry, and simulation tests pass; no production-sized simulation starts.

- [ ] **Step 10: Review checkpoint**

Inspect one 2D and one 3D fixed-seed event trace containing the first 50 events. Verify event kind, genotype, selected coordinate, chosen empty coordinate, population, and MT count against the legacy trace.

---

### Task 7: Implement random, grid, and margin sampling in both dimensions

**Files:**
- Create: src/Sampling/Sampling.jl
- Create: src/Sampling/RandomSampling.jl
- Create: src/Sampling/GridSampling.jl
- Create: src/Sampling/MarginSampling.jl
- Create: test/test_sampling.jl
- Modify: test/helpers.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: TumourState{D}, SamplingConfig{D}, method Symbol, and explicit RNG.
- Produces: sample_regions, extract_sample, random_regions, grid_regions, margin_regions, classify_margin_pair, pair_records, and sample_tumour(state, method, config; rng, seed)::SamplingResult{D}.

- [ ] **Step 1: Write shared sample-shape and distance tests**

~~~julia
@testset "raw Euclidean distance only" begin
    @test euclidean_distance((1, 1), (4, 5)) == 5.0
    @test euclidean_distance((1, 1, 1), (3, 4, 7)) == 7.0
    @test :normalized_distance ∉ fieldnames(PairRecord{2})
    @test :normalized_distance ∉ fieldnames(PairRecord{3})
end

@testset "sample mutation filtering" begin
    state = synthetic_tumour_2d()
    no_filter = extract_sample(state, CartesianIndices((1:10, 1:10)), nothing, 1, 1)
    filtered = extract_sample(state, CartesianIndices((1:10, 1:10)), 0.50, 1, 1)
    @test 99 in no_filter.mutation_ids
    @test 99 ∉ filtered.mutation_ids
    @test no_filter.occupied == count(!iszero, state.lattice[1:10, 1:10])
end
~~~

- [ ] **Step 2: Write failing random-sampling tests**

~~~julia
@testset "confirmed random defaults" begin
    two_d = filled_state(Val(2), (120, 120))
    result2 = sample_tumour(two_d, :random, default_2d().sampling;
                            rng=MersenneTwister(11), seed=UInt64(11))
    @test result2.method == :random
    @test result2.requested == 100
    @test length(result2.samples) == 100
    @test all(s -> map(length, s.indices) == (10, 10), result2.samples)

    three_d = filled_state(Val(3), (50, 50, 50))
    result3 = sample_tumour(three_d, :random, default_3d().sampling;
                            rng=MersenneTwister(12), seed=UInt64(12))
    @test result3.requested == 300
    @test length(result3.samples) == 300
    @test all(s -> map(length, s.indices) == (5, 5, 4), result3.samples)
end
~~~

Also test deterministic coordinates for the same seed, different coordinates for a different seed, no overlapping index ranges, occupancy >=0.90, and sampling_incomplete after a fixed maximum attempt count.

- [ ] **Step 3: Write failing grid and margin tests**

For each D in (2,3) and every lines_num in 2:16:

1. Confirm grid uses exactly that level value.
2. In 2D split lines as n_x=floor(lines/2), n_y=lines-n_x and request (n_x+1)(n_y+1) blocks.
3. In 3D split lines as n_x=floor(lines/3), then n_y=floor((lines-n_x)/2), n_z=lines-n_x-n_y and request (n_x+1)(n_y+1)(n_z+1) blocks.
4. Confirm margin requests the same block count as grid at that level.
5. Confirm each method appears once in a Dict keyed by :random, :grid, :margin; there is no replicate axis.

~~~julia
@testset "all methods run once" begin
    state = filled_state(Val(2), (220, 220))
    config = default_2d().sampling
    results = Dict(method => sample_tumour(
        state, method, config; rng=MersenneTwister(i), seed=UInt64(i))
        for (i, method) in enumerate(config.methods))
    @test Set(keys(results)) == Set([:random, :grid, :margin])
    @test length(results) == 3
end
~~~

- [ ] **Step 4: Run sampling tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: sampling strategies and extraction functions are undefined.

- [ ] **Step 5: Implement dimension-generic sample extraction**

~~~julia
euclidean_distance(a::NTuple{D,<:Real}, b::NTuple{D,<:Real}) where {D} =
    sqrt(sum((b[i] - a[i])^2 for i in 1:D))

function extract_sample(state::TumourState{D},
                        indices::CartesianIndices{D},
                        mutation_filter::Union{Nothing,Float64},
                        id::Int,
                        level::Int) where {D}
    cell_ids = [cell_id for cell_id in vec(state.lattice[indices])
                if !iszero(cell_id)]
    lineages = [lineage_ids(state.cell_lineages[cell_id])
                for cell_id in cell_ids]
    mutation_ids = mutation_ids_for_sample(lineages, mutation_filter)
    mutant_count = count(cell_id -> cell_id in state.mutant_ids, cell_ids)
    occupied = length(cell_ids)
    fraction = occupied == 0 ? 0.0 : mutant_count / occupied
    center = ntuple(i -> round(Int, (first(indices.indices[i]) +
                                     last(indices.indices[i])) / 2), D)
    return SampleRecord(id, level, center, indices, mutation_ids, fraction,
                        occupied, occupied / length(indices))
end
~~~

- [ ] **Step 6: Implement constrained random regions**

Generate start indices uniformly inside the occupied bounding box while keeping the entire configured shape within lattice bounds. Reject overlaps and samples below minimum_occupancy. Stop at random_sample_count or max_attempts. Return accepted regions, attempts, and complete status. Do not hard-code 10x10 or 5x5x4 inside the algorithm.

Overlap is:

~~~julia
function regions_overlap(a::CartesianIndices{D},
                         b::CartesianIndices{D}) where {D}
    return all(i -> !(last(a.indices[i]) < first(b.indices[i]) ||
                      first(a.indices[i]) > last(b.indices[i])), 1:D)
end
~~~

- [ ] **Step 7: Port grid placement for both dimensions**

Use the legacy axis split and block-center formulas. Try the exact block center first. If occupancy or overlap fails, use the dimension-specific outward search from the baseline. Preserve 2D circular fallback ordering and 3D golden-angle spherical fallback ordering. Enforce non-overlap within one lines_num level, then reset placement state for the next level because levels are alternative distance layouts. Record rejected requested positions through result status and reason instead of printing.

- [ ] **Step 8: Port margin placement for both dimensions**

For each level, request grid_sample_count(Val(D), level) samples including the centre. Use one method RNG to choose the common angular offset. In 2D place candidates around a circle; in 3D use the current spherical direction rule. Apply the same shape, boundary, occupancy, and overlap checks as random sampling. Reset overlap tracking between levels, matching the grid rule.

- [ ] **Step 9: Generate weighted pair records**

~~~julia
function pair_records(samples::Vector{SampleRecord{D}},
                      weights::AbstractVector) where {D}
    rows = PairRecord{D}[]
    for i in eachindex(samples), j in (i + 1):length(samples)
        a, b = samples[i], samples[j]
        a.level == b.level || continue
        ji, empty_union = weighted_jaccard(
            a.mutation_ids, b.mutation_ids, weights)
        push!(rows, PairRecord(
            a.level, a.id, b.id, a.center, b.center,
            euclidean_distance(a.center, b.center), ji, empty_union,
            a.mutant_fraction, b.mutant_fraction))
    end
    return rows
end
~~~

Do not bin, normalize, clamp, or replace JI values in this function.

- [ ] **Step 10: Implement strategy dispatch and statuses**

sample_tumour validates method membership, creates all requested regions for that method, extracts SampleRecord values, creates PairRecord values, and returns complete only when every configured level meets its requested count. A partial result retains samples, pairs, attempts, and a concise reason.

- [ ] **Step 11: Run all tests**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: all three methods pass for both dimensions, true zero JI is present in the synthetic pair test, and no normalized-distance field exists.

- [ ] **Step 12: Review checkpoint**

Compare one fixed-seed 2D layout and one 3D layout with the legacy functions. Confirm sample-shape axis order, centre definition, occupancy denominator, and line-level labels.

---

### Task 8: Add schema-stable, atomic output

**Files:**
- Create: src/Output.jl
- Create: test/test_output.jl
- Create: docs/OUTPUT_FORMAT.md
- Modify: test/helpers.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: RunResult{D} and OutputConfig.
- Produces: condition_tumour_dir, samples_dataframe, pairs_dataframe, summarize_pairs, atomic_publish, save_results, outputs_complete, and metadata_dict.

- [ ] **Step 1: Write failing schema tests**

~~~julia
@testset "pair schema preserves zero and dimension" begin
    run = synthetic_run_result_with_zero_ji()
    table = pairs_dataframe(run, :grid)
    required = Set([:dimension, :p, :target_fmut, :tumour_id, :method,
                    :level, :sample_i, :sample_j, :x_i, :y_i, :z_i,
                    :x_j, :y_j, :z_j, :distance, :ji, :empty_union,
                    :sample_mut_frac_i, :sample_mut_frac_j,
                    :tumour_fmut, :mutation_filter, :sampling_seed])
    @test required ⊆ Set(propertynames(table))
    @test any(==(0.0), skipmissing(table.ji))
    @test all(ismissing, table.z_i[table.dimension .== 2])
    @test :normalized_distance ∉ propertynames(table)
end
~~~

- [ ] **Step 2: Write failing atomic-publication tests**

Create a temporary tumour directory, force a writer exception, and assert the final file is absent and temporary files are removed. Then write a complete synthetic RunResult and assert metadata plus all configured method files exist. Assert overwrite=false rejects a second publication.

- [ ] **Step 3: Run output tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: output functions are undefined.

- [ ] **Step 4: Implement stable paths and DataFrame schemas**

condition_tumour_dir produces:

~~~text
dimension_2d/p_5/fmut_0.50/tumour_0001
dimension_3d/p_5/fmut_0.50/tumour_0001
~~~

Use fixed two-decimal target formatting and four-digit tumour IDs. For 2D, z columns are Union{Missing,Int} and contain missing. Include method and level in every sample and pair row. Store raw distance in a column named distance; do not create d_norm.

- [ ] **Step 5: Port distance-bin summaries without changing width**

summarize_pairs(df; bin_width) uses floor(distance/bin_width)*bin_width for bin_start, retains rows with ji=0.0, excludes missing empty unions only from numeric aggregates, and reports n_pairs, n_valid_ji, n_empty_union, mean_ji, median_ji, q05_ji, and q95_ji. Use the configured default 5.0.

- [ ] **Step 6: Implement same-filesystem atomic publication**

~~~julia
function atomic_publish(writer::Function, final_path::AbstractString)
    mkpath(dirname(final_path))
    temporary, handle = mktemp(dirname(final_path); cleanup=false)
    close(handle)
    try
        writer(temporary)
        mv(temporary, final_path; force=false)
    catch
        isfile(temporary) && rm(temporary)
        rethrow()
    end
    return final_path
end
~~~

Temporary path creation uses the operating-system-backed mktemp helper and never consumes a simulation or sampling RNG.

- [ ] **Step 7: Implement save_results**

For each configured method write method_samples.csv.gz and method_pairs.csv.gz, then sampling_summary.csv, tumour_summary.csv, and run_metadata.toml. Save tumour_state.jld2 only when save_state=true. Publish run_metadata.toml last with the single tumour's final status; outputs_complete checks the required files for that status. A single invocation never appends another tumour to the same RunResult or output directory.

- [ ] **Step 8: Document every output column**

docs/OUTPUT_FORMAT.md defines path layout, type, units, missing-value rule, mutation-filter rule, empty-union rule, and status meaning. State explicitly that distance is raw Euclidean lattice distance and ji is Poisson-burden weighted.

- [ ] **Step 9: Run all tests**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: output tests pass with zero-JI rows unchanged and no temporary files after forced failure.

- [ ] **Step 10: Review checkpoint**

Open the generated synthetic CSV and metadata files. Confirm the method list contains exactly random, grid, margin once and no rep_01 through rep_10 filenames are created.

---

### Task 9: Add the single-tumour runner and an external batch launcher

**Files:**
- Create: src/Run.jl
- Create: bin/run_simulation.jl
- Create: bin/run_batch.jl
- Create: config/batches/example.toml
- Create: scripts/run_autopilot.ps1
- Create: test/test_run.jl
- Create: test/test_cli.jl
- Modify: test/helpers.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: RunConfig{D}, run_simulation, sample_tumour, save_results.
- Produces: method_seed, run_tumour(config; tumour_id)::RunResult{D}, one single-tumour CLI, and an external process launcher for multiple independent jobs.

- [ ] **Step 1: Write failing seed-separation and single-result tests**

~~~julia
@testset "tumour and method streams are stable" begin
    config = small_run_config(Val(2))
    growth = method_seed(config, 1, :growth)
    seeds = [method_seed(config, 1, method) for method in config.sampling.methods]
    @test length(unique([growth; seeds])) == 4
    @test seeds == [method_seed(config, 1, method)
                    for method in (:random, :grid, :margin)]
    @test method_seed(config, 1, :random) != method_seed(config, 2, :random)
end

@testset "one call returns one tumour" begin
    result = run_tumour(small_run_config(Val(2)); tumour_id=1)
    @test result.tumour_id == 1
    @test result isa RunResult{2}
    if result.simulation.status == :complete
        @test Set(keys(result.sampling)) == Set([:random, :grid, :margin])
        @test length(result.sampling) == 3
    end
    @test !hasproperty(result, :tumours)
    @test !hasproperty(result, :attempts)
end
~~~

- [ ] **Step 2: Run runner tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: Run functions are undefined.

- [ ] **Step 3: Implement explicit per-tumour seed codes**

~~~julia
const METHOD_SEED_CODE = Dict(
    :growth => 0,
    :random => 1,
    :grid => 2,
    :margin => 3,
)

function method_seed(config::RunConfig, tumour_id::Integer, method::Symbol)
    target_code = round(Int, config.simulation.target_fmut * 10_000)
    return derive_seed(
        config.master_seed,
        config.simulation.push_radius,
        target_code,
        tumour_id,
        METHOD_SEED_CODE[method],
    )
end
~~~

For rng_policy=:legacy_2d or :legacy_3d, route only the matching single-tumour fixture through the compatibility adapter. The normal split policy uses the function above.

- [ ] **Step 4: Implement one-tumour orchestration**

~~~julia
function run_tumour(config::RunConfig{D}; tumour_id::Integer) where {D}
    tumour_id > 0 || throw(ArgumentError("tumour_id must be positive"))
    growth_seed = method_seed(config, tumour_id, :growth)
    simulation = run_simulation(
        config.simulation;
        rng=MersenneTwister(growth_seed),
        seed=growth_seed,
    )
    sampling = Dict{Symbol,SamplingResult{D}}()
    if simulation.status == :complete
        for method in config.sampling.methods
            seed = method_seed(config, tumour_id, method)
            sampling[method] = sample_tumour(
                simulation.state, method, config.sampling;
                rng=MersenneTwister(seed), seed=seed)
        end
    end
    return RunResult(tumour_id, simulation, sampling)
end
~~~

The method loop runs exactly once and returns exactly one RunResult. It does not retry, search for another acceptable tumour, fill a quota, or create a vector of tumours.

- [ ] **Step 5: Implement the single-tumour CLI**

bin/run_simulation.jl accepts --config, --tumour-id, --output-root, --validate-only, and --overwrite. It loads one RunConfig, optionally overrides output settings, calls run_tumour once, calls save_results once, prints the final status, and exits. It resolves repository-relative paths from its own location.

Dry-run test:

~~~powershell
& $JuliaExe --project=. bin/run_simulation.jl --config config/presets/3d.toml --tumour-id 1 --validate-only
~~~

Expected: a summary containing dimension, N, p, target f_mut, one tumour ID, random/grid/margin once, mutation_filter=none, and the resolved output directory. No result directory is created.

- [ ] **Step 6: Define an external batch file**

config/batches/example.toml contains only independent child jobs:

~~~toml
max_parallel = 4

[[jobs]]
config_path = "../presets/2d.toml"
tumour_id = 1

[[jobs]]
config_path = "../presets/2d.toml"
tumour_id = 2
~~~

load_batch_config resolves each config path relative to the batch file, requires unique positive tumour IDs per resolved config path, and returns BatchConfig. It does not combine child RunResult values.

- [ ] **Step 7: Implement the external batch controller**

bin/run_batch.jl accepts --batch-config, --output-root, --max-parallel, and --validate-only. For each BatchJob it constructs a child command equivalent to:

~~~powershell
& $JuliaExe --project=. bin/run_simulation.jl --config CONFIG --tumour-id ID --output-root OUTPUT
~~~

Run at most max_parallel child processes concurrently. Each child is a fresh Julia process and produces one tumour result. Record child exit code, tumour ID, config path, and status in batch_status.csv. Do not add a scientific retry or target-frequency quota loop.

- [ ] **Step 8: Implement the Juliaup PowerShell launcher**

run_autopilot.ps1 accepts BatchConfig, OutputRoot, JuliaChannel defaulting to 1.12.6, ThreadsPerTumour, and MaxParallel. It validates paths with Resolve-Path -LiteralPath, passes JULIA_NUM_THREADS to each child, and invokes bin/run_batch.jl through the Juliaup julia launcher. Do not hard-code E: or a user profile path.

- [ ] **Step 9: Run tests and CLI dry runs**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
& $JuliaExe --project=. bin/run_simulation.jl --config config/presets/2d.toml --tumour-id 1 --validate-only
& $JuliaExe --project=. bin/run_simulation.jl --config config/presets/3d.toml --tumour-id 1 --validate-only
& $JuliaExe --project=. bin/run_batch.jl --batch-config config/batches/example.toml --validate-only
~~~

Expected: all pass without starting a production run. Batch validation reports two child jobs, and each child command contains one tumour ID.

- [ ] **Step 10: Review checkpoint**

Run a batch fixture containing two tiny jobs. Confirm there are two separate single-tumour output directories and no aggregate RunResult, internal quota, automatic replacement attempt, or multi-tumour data object.

---

### Task 10: Add publication-quality 2D and 3D plotting

**Files:**
- Create: src/Plotting/Plotting2D.jl
- Create: src/Plotting/Plotting3D.jl
- Create: examples/plot_tumour_2d.jl
- Create: examples/plot_tumour_3d.jl
- Create: test/test_plotting.jl
- Modify: src/SpatialTumorGrowth.jl
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: TumourState{2}, TumourState{3}, SamplingResult{D}, PlottingConfig, and output directory.
- Produces: label_lattice, plot_tumour for D=2 and D=3, plot_sampling_positions, plot_tumour_slices, and saved PDF/PNG paths.

- [ ] **Step 1: Write failing colour and layout tests**

~~~julia
@testset "publication colour contract" begin
    @test WT_COLOR == RGB(0.0, 0.0, 1.0)
    @test MT_COLOR == RGB(1.0, 0.0, 0.0)
    labels2 = [0 1 2; 1 2 0]
    figure2 = plot_tumour(labels2; output_dir=mktempdir(), prefix="two_d")
    @test length(figure2.paths) == 2
    @test all(isfile, figure2.paths)

    labels3 = zeros(Int, 8, 8, 8)
    labels3[2:7, 2:7, 2:7] .= 1
    labels3[5:7, 5:7, 5:7] .= 2
    figure3 = plot_tumour(labels3; output_dir=mktempdir(), prefix="three_d")
    @test figure3.cameras == ((38, 22), (158, 22), (278, 22))
    @test length(figure3.paths) == 2
    @test all(isfile, figure3.paths)
end
~~~

- [ ] **Step 2: Write failing plotting-isolation test**

Seed a dedicated simulation RNG, record its next UInt64 in a control RNG, call every plotting function without passing that RNG, then assert the simulation RNG still produces the control value. The plotting API must not accept or close over a simulation or sampling RNG.

- [ ] **Step 3: Run plotting tests and verify failure**

Run:

~~~powershell
$env:GKSwstype = '100'
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: plotting constants and methods are undefined.

- [ ] **Step 4: Implement genotype labelling**

label_lattice returns an integer array with 0=empty, 1=WT, and 2=MT by checking each positive cell ID against state.mutant_ids. It must not modify state.lattice.

- [ ] **Step 5: Implement 2D plotting**

Render a square-aspect heatmap or scatter raster with empty sites transparent/white, WT pure blue, and MT pure red. When show_sampling=true, overlay block borders and method/level labels without changing cell colours. Use a shared WT/MT legend, Helvetica-compatible font, no large title, raw lattice coordinates, and panel labels when multiple views are combined.

- [ ] **Step 6: Port and clean the 3D publication renderer**

Port _surface_voxels, _smoothed_occupancy, _publication_ticks, _view_shaded_colours, plot_tumor_3d, and plot_tumor_slices from sampling3d.jl. Rename tumor to tumour at the public boundary and retain a deprecated alias. Use cameras (38,22), (158,22), and (278,22), common centered cubic bounds, A-C labels, one shared legend, and blue/red hue classes. Lighting may alter brightness only.

- [ ] **Step 7: Add output format handling**

PlottingConfig formats defaults to [:pdf,:png], PNG defaults to 600 dpi, and path creation is explicit. Return a named tuple containing paths and view metadata so tests do not inspect Plots internals.

- [ ] **Step 8: Add executable examples**

Each example loads a small saved JLD2 state or constructs a documented synthetic state, renders into examples/output, and prints the created paths. It must run from any current directory using paths derived from @__DIR__.

- [ ] **Step 9: Run plotting tests and inspect raster output**

Run:

~~~powershell
$env:GKSwstype = '100'
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: PDF and PNG files exist, no clipping warning is emitted, and the plotting-isolation test passes.

Render the PNGs and visually verify blue WT, red MT, equal 3D scale, legible labels, and no large title.

- [ ] **Step 10: Review checkpoint**

Compare the 3D output to the current publication plot. Confirm the MT/WT colour assignment is fixed across surface, slices, legend, and sampling overlays.

---

### Task 11: Complete documentation, licensing, metadata, and CI configuration

**Files:**
- Create: README.md
- Create: README.zh-CN.md
- Create: docs/PARAMETERS.md
- Create: LICENSE
- Create: CITATION.cff
- Create: .gitignore
- Create: .github/workflows/ci.yml
- Create: test/test_documentation.jl
- Modify: every created source file that lacks a parameter-complete docstring
- Modify: test/runtests.jl

**Interfaces:**
- Consumes: the final public API, presets, CLI names, and output schema.
- Produces: bilingual instructions, complete Julia docstrings, MIT licensing, citation metadata, ignore rules, and a non-production CI workflow.

- [ ] **Step 1: Write failing documentation tests**

~~~julia
@testset "public API is documented" begin
    public_names = (
        :load_config, :validate, :default_2d, :default_3d,
        :run_simulation, :sample_tumour, :run_tumour,
        :save_results, :plot_tumour,
    )
    for name in public_names
        value = getfield(SpatialTumorGrowth, name)
        @test Base.Docs.hasdoc(SpatialTumorGrowth, name)
        @test value !== nothing
    end
end

@testset "named package functions and types have docstrings" begin
    undocumented = Symbol[]
    for name in names(SpatialTumorGrowth; all=true, imported=false)
        Base.isidentifier(String(name)) || continue
        value = getfield(SpatialTumorGrowth, name)
        value isa Union{Function,DataType} || continue
        parentmodule(value) === SpatialTumorGrowth || continue
        Base.Docs.hasdoc(SpatialTumorGrowth, name) || push!(undocumented, name)
    end
    @test isempty(undocumented)
end

@testset "repository metadata exists" begin
    root = normpath(joinpath(@__DIR__, ".."))
    for file in ("README.md", "README.zh-CN.md", "LICENSE", "CITATION.cff",
                 joinpath("docs", "PARAMETERS.md"),
                 joinpath("docs", "OUTPUT_FORMAT.md"))
        @test isfile(joinpath(root, file))
    end
end
~~~

- [ ] **Step 2: Run documentation tests and verify failure**

Run:

~~~powershell
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: missing files or missing public docstrings.

- [ ] **Step 3: Document every named function and public type**

Use Julia standard docstrings with signature, Arguments, Keywords, Returns, Throws, Mutates, Reproducibility, and dimension notes where applicable. Internal one-line helpers still document every parameter and return value. State explicitly on stochastic functions which AbstractRNG they consume.

Add deprecated bindings for divition_ids, check_if_marigin_sample, and plot_tumor_3d that call lineage_ids, classify_margin_pair, and plot_tumour respectively while emitting Base.depwarn.

- [ ] **Step 4: Write the English and Chinese README files**

Both README files contain:

1. Model purpose and shared 2D/3D architecture.
2. Juliaup 1.12.6 setup and Pkg.instantiate.
3. A quick Pkg.test command.
4. 2D and 3D validate-only commands.
5. Single-tumour and batch commands.
6. Exact default N, shapes, and random sample counts.
7. A statement that random, grid, and margin each run once per independent tumour.
8. Default no-filter behavior and the numeric filter option.
9. Weighted JI definition, true zero handling, and empty union.
10. Raw Euclidean distance and unchanged bin width.
11. Output and plotting examples.
12. Reproducibility, legacy presets, limitations, license, and citation.

- [ ] **Step 5: Write PARAMETERS.md**

Provide one table per config type with field name, TOML key, Julia type, 2D default, 3D default, valid range, units, and effect. Include exact equations for population rates, raw Euclidean distance, within-sample mutation-frequency filtering, and Poisson-weighted JI.

- [ ] **Step 6: Add MIT license and citation**

LICENSE uses the standard MIT text with:

~~~text
Copyright (c) 2026 Zixuan Yang
~~~

CITATION.cff uses cff-version 1.2.0, message "If you use this software, please cite it using the metadata from this file.", type software, title SpatialTumorGrowth, and author family-names Yang, given-names Zixuan. Do not add email, ORCID, DOI, repository URL, or release date.

- [ ] **Step 7: Add ignore and CI files without Git operations**

.gitignore excludes results/, attempts/, logs, status files, generated example figures, coverage files, Julia scratch files, and temporary publication files while retaining config presets and compact fixtures.

ci.yml checks out the eventual repository, installs Julia 1.12, instantiates Project.toml, sets GKSwstype=100, and runs Pkg.test on Windows and Ubuntu. It must not invoke bin/run_simulation.jl or bin/run_batch.jl without --validate-only and must not run production presets.

- [ ] **Step 8: Run documentation and full tests**

Run:

~~~powershell
$env:GKSwstype = '100'
& $JuliaExe --project=. test/runtests.jl
~~~

Expected: all documentation and source tests pass.

- [ ] **Step 9: Review checkpoint**

Follow both README quick-start sections from the repository root. Confirm every command uses relative paths and neither documentation page implies that ten sampling repeats occur within one tumour.

---

### Task 12: Perform final scientific and repository verification

**Files:**
- Create: test/fixtures/config/2d_small.toml
- Create: test/fixtures/config/3d_small.toml
- Create: scripts/verify_outputs.jl
- Create: docs/VERIFICATION.md
- Modify: files found by the verification scans only when a concrete failure identifies them

**Interfaces:**
- Consumes: the completed package and all tests.
- Produces: two deterministic end-to-end outputs in a temporary directory and a verification report containing commands, versions, hashes, and results.

- [ ] **Step 1: Add deterministic end-to-end configs**

Both configs use death_rate=0, mutant_start_population greater than end_population, target_fmut=0, fmut_tolerance=0.01, methods=["random","grid","margin"], mutation_filter="none", grid_line_counts=[2,3], and save_state=true. Each file describes one tumour only.

The 2D config uses N=1_000, sample_shape=[4,4], random_sample_count=5. The 3D config uses N=3_000, sample_shape=[3,3,3], random_sample_count=5. These are verification fixtures, not production defaults.

- [ ] **Step 2: Verify package instantiation and tests from a clean depot view**

Run:

~~~powershell
$env:GKSwstype = '100'
& $JuliaExe --project=. -e "using Pkg; Pkg.instantiate(); Pkg.precompile(); Pkg.test()"
~~~

Expected: exit code 0 with every testset passing.

- [ ] **Step 3: Run both small end-to-end configurations**

Run:

~~~powershell
$verificationRoot = Join-Path $env:TEMP 'spatial-tumour-growth-verification'
& $JuliaExe --project=. bin/run_simulation.jl --config test/fixtures/config/2d_small.toml --tumour-id 1 --output-root $verificationRoot
& $JuliaExe --project=. bin/run_simulation.jl --config test/fixtures/config/3d_small.toml --tumour-id 1 --output-root $verificationRoot
~~~

Expected: one complete 2D tumour and one complete 3D tumour, each with random, grid, and margin sample/pair files, metadata, summary, and JLD2 state.

- [ ] **Step 4: Verify scientific output invariants**

scripts/verify_outputs.jl accepts the verification root as ARGS[1], locates exactly one pair file per dimension and method, loads it with CSV.read, and asserts:

~~~julia
using CSV
using DataFrames
using TOML

length(ARGS) == 1 || error("usage: verify_outputs.jl OUTPUT_ROOT")
root = only(ARGS)

function load_verification_pairs(root, dimension, method)
    dimension_root = joinpath(root, "dimension_$(dimension)d")
    matches = String[]
    for (directory, _, files) in walkdir(dimension_root), file in files
        file == "$(method)_pairs.csv.gz" &&
            push!(matches, joinpath(directory, file))
    end
    length(matches) == 1 || error(
        "expected one $(method) pair file for dimension $(dimension)")
    return CSV.read(only(matches), DataFrame)
end

for dimension in (2, 3), method in ("random", "grid", "margin")
    pairs = load_verification_pairs(root, dimension, method)
    @assert all(pairs.distance .>= 0)
    @assert all(x -> ismissing(x) || 0.0 <= x <= 1.0, pairs.ji)
    @assert all(ismissing, pairs.ji[pairs.empty_union])
    @assert :normalized_distance ∉ propertynames(pairs)
end
~~~

The same script loads both run_metadata.toml files and confirms mutation_filter="none", method_execution_count=1, and raw_distance="euclidean_lattice".

Run:

~~~powershell
& $JuliaExe --project=. scripts/verify_outputs.jl $verificationRoot
~~~

Expected: exit code 0 with no assertion failure.

- [ ] **Step 5: Scan for prohibited defaults and paths**

Run:

~~~powershell
rg -n "sampling_replicates|RANDOM_REPS|rep_0" src config/presets/2d.toml config/presets/3d.toml bin scripts
rg -n "normalized_distance|d_norm" src config bin scripts
rg -n "E:\\|C:\\Users" src config bin scripts README.md README.zh-CN.md docs/PARAMETERS.md docs/OUTPUT_FORMAT.md
~~~

Expected: no matches. Legacy fixtures, archived baseline, and internal planning documents are excluded from this scan because they document the read-only source environment rather than runtime behavior.

- [ ] **Step 6: Verify baseline compatibility**

Regenerate fixtures in a temporary directory and compare SHA256 and parsed values with test/fixtures/legacy_2d and test/fixtures/legacy_3d. Run the legacy-policy regression tests and require exact equality for all stored fields.

- [ ] **Step 7: Verify figures visually and mechanically**

Render the end-to-end PDF pages to PNG, inspect them for clipping and scale, and confirm pure blue WT, pure red MT, readable labels, no large title, and consistent 3D views. Check PDF and PNG paths recorded in metadata exist.

- [ ] **Step 8: Write VERIFICATION.md**

Record Julia version, Manifest project hash, operating system, thread count, test command, testset totals, fixture hashes, end-to-end output paths relative to the temporary root, and pass/fail for every acceptance criterion. Do not claim production N=100k or N=300k simulations were run.

- [ ] **Step 9: Final no-Git checkpoint**

Confirm no .git directory was created under sim3d_github and no git commit, remote, or push command was executed. Report the project as locally prepared for later GitHub publication.

---

## Execution order and review gates

Execute Tasks 1 through 12 in order. Each task ends with an independently testable deliverable and a reviewer checkpoint. A later task may not weaken an earlier scientific regression test to make a failure disappear; investigate the behavioral difference and either restore the baseline or document an explicitly approved configuration difference.

No production simulation starts as part of this plan. Production runs require a separate user instruction after the package, regression suite, and small end-to-end verification all pass.
