using Test
using SpatialTumorGrowth

include("helpers.jl")
include("test_package.jl")
include("test_fixture_integrity.jl")
include("test_config.jl")
include("test_core.jl")
include("test_geometry_2d.jl")
include("test_geometry_3d.jl")
include("test_simulation.jl")
include("test_legacy_equivalence.jl")
include("test_sampling.jl")
include("test_sampling_counts.jl")
include("test_output.jl")
include("test_run.jl")
include("test_cli.jl")
include("test_plotting.jl")
include("test_documentation.jl")
