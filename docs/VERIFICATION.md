# Verification report

This report records local verification through 2026-08-27. Only small deterministic fixtures (`N=1,000` in 2D and `N=3,000` in 3D) were run; production `N=100,000/300,000` simulations were not run and are not part of CI.

## Environment and commands

- Julia: 1.12.6 through Juliaup
- Operating system: Windows (`NT x86_64-w64-mingw32`)
- Threads in the verification process: 1; the external batch checkpoint used two concurrent child processes
- Manifest project hash: `8786636dfa2ac2e5d4ae85d316ddecca1a2a181b`
- Full test command: `julia +1.12.6 --project=. -e "using Pkg; Pkg.instantiate(); Pkg.precompile(); Pkg.test()"`
- End-to-end configs: `test/fixtures/config/2d_small.toml`, `test/fixtures/config/3d_small.toml`
- Output verifier: `scripts/verify_outputs.jl`

## Test and baseline evidence

- Direct full suite: 45 testsets and 361 assertions, zero failures/errors.
- Legacy trace comparison: the first 700 two-dimensional events matched exactly.
- Fixture SHA256:
  - 2D core: `0F6725E4FE3AF20BB1C0789294F42CD97B9402F38B7F6F80037947D6B622A991`
  - 3D core: `7E7D8B7D648C0B1C980A489A321DEF8BD28ABBF44C7AC48608B47CC711F6C159`
  - 2D simulation: `F0A5DC89933D9E5CBC4A2B1BC65E05D09513DC309B60BC2AAEF58BF966529BD9`
  - 3D simulation: `5ABAD1713159E991D05C5A0438CE326FBC93ED3BBBECC20635F8EB4E7A021B34`

## End-to-end evidence

Temporary verification root: `tmp/final_verification_20260826_233208` (ignored by Git).

- 2D output: `dimension_2d/p_5/fmut_0.00/tumour_0001`
- 3D output: `dimension_3d/p_5/fmut_0.00/tumour_0001`
- Both terminal statuses: `complete`; populations: 1,000 and 3,000.
- Each dimension contains exactly one random, grid, and margin sample file and pair file.
- `mutation_filter="none"`, `method_execution_count=1`, and `raw_distance="euclidean_lattice"` are present in both metadata files.
- All pair distances are nonnegative; every nonmissing JI is in `[0,1]`; missing JI occurs only when `empty_union=true`; no normalized-distance column exists.
- PDF and PNG paths in metadata exist. Both PDFs were rasterized and inspected: bounds and labels are unclipped, the 3D panels share scale, and no large title is present. The synthetic publication example additionally confirms fixed blue WT and red MT surface classes.

The external batch checkpoint used `config/batches/verification.toml`. It created two separate single-tumour directories (`tumour_0101` and `tumour_0201`); both child exit codes were zero and both statuses were `complete`.

## Solid 3D voxel rendering

The regular 3D plotting route now defaults to solid exposed voxel faces. The
geometry tests confirm that one occupied voxel has six exposed faces, two
face-adjacent occupied voxels have ten exposed faces, and their shared internal
face is absent. Routing tests confirm the same default for direct 3D plotting,
`PlottingConfig`, and sampling-position plots.

An existing complete `N=3,000`, `p=5`, `f_mut=0.00` state was rendered with
1,702 exposed faces to PDF and PNG. The PDF was independently rasterized and
compared visually with the PNG: cell surfaces were contiguous, no
scatter-marker gaps remained, and true lattice-space indentations were
preserved. The state is neutral, so the rendered tumour is WT blue; the MT red
class is covered by the colour and rendering tests.

## Historical publication-figure reproduction

`examples/reproduce_publication_3d_exact.jl` rebuilt the historical QA figure
from the same 300,000-coordinate occupancy CSV and the same artificial 65th
percentile MT projection rule. It reproduced 68,154 surface voxels, including
23,424 MT surface voxels. The original and reproduced 9450x3150 PNG files were
byte-identical with SHA256
`CDA0B78AB86B917692571E4FC75517C9E76948BD0BA2C7ECAEB8BC0FACCF001A`.
Independent 72-dpi rendering of both PDFs produced pixel-identical 2700x900
images; the PDF container sizes differ by one byte because their creation
metadata were written at different times.

This historical exact-reproduction function intentionally retains its original
marker-based appearance. It is not the default renderer for new 3D simulation
outputs.

## Acceptance results

- No `sampling_replicates`, `RANDOM_REPS`, or repeat-file default appears in current runtime source/configuration.
- No normalized-distance runtime field or hard-coded local drive/user path appears in current source, configuration, launchers, or public documentation.
- Extinct tumours terminate normally with metadata/summary and no sampling, JI, plot, retry, or replacement.
- Random, grid, and margin execute once per independent accepted tumour, with default mutation filtering disabled.
- Raw Euclidean distance, unchanged bin width, weighted JI, true-zero preservation, and empty-union missing values are covered by tests and end-to-end checks.
- Completed 3D simulations with plotting enabled default to solid exposed voxel faces; true empty sites remain visible and the older marker renderer requires an explicit API option.
- No `.git` directory exists below this project, and no commit, remote, or push operation was performed.

Status: locally prepared for later GitHub publication.
