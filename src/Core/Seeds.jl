"""Mix one `UInt64` value with SplitMix64 and return the deterministic result."""
@inline function splitmix64(value::UInt64)
    value += 0x9e3779b97f4a7c15
    value = (value ⊻ (value >> 30)) * 0xbf58476d1ce4e5b9
    value = (value ⊻ (value >> 27)) * 0x94d049bb133111eb
    return value ⊻ (value >> 31)
end

"""
    derive_seed(base_seed, components...) -> UInt64

Derive a stable, session-independent seed from an integer master seed and an
ordered sequence of integer run identifiers using SplitMix64.
"""
function derive_seed(base_seed::Integer, components::Integer...)
    state = splitmix64(UInt64(base_seed))
    for component in components
        state = splitmix64(state ⊻ UInt64(component))
    end
    return state
end
