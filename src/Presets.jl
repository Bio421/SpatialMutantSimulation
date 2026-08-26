const PRESET_DIRECTORY = normpath(joinpath(@__DIR__, "..", "config", "presets"))

"""Return a fresh copy of the current two-dimensional single-tumour preset."""
default_2d() = load_config(joinpath(PRESET_DIRECTORY, "2d.toml"))

"""Return a fresh copy of the current three-dimensional single-tumour preset."""
default_3d() = load_config(joinpath(PRESET_DIRECTORY, "3d.toml"))
