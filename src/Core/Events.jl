using Random

"""
    population_rates(mutants, wildtype, config) -> NTuple{4,Float64}

Return mutant birth, wild-type birth, mutant death, and wild-type death rates,
in that order, for the current living populations.
"""
function population_rates(mutants::Int, wildtype::Int, config)
    return (
        (config.birth_rate + config.mt_fitness) * mutants,
        config.birth_rate * wildtype,
        config.death_rate * mutants,
        config.death_rate * wildtype,
    )
end

"""
    choose_event(mutants, wildtype, config, rng) -> (event, population)

Choose a birth or death event for mutant or wild-type cells. For compatibility,
the function first consumes one uniform draw for the legacy exponential waiting
time and then consumes a second uniform draw for event selection. If all rates
are zero, it returns `(:no_event, :none)` without consuming a draw.
"""
function choose_event(
    mutants::Int,
    wildtype::Int,
    config,
    rng::AbstractRNG,
)
    rates = population_rates(mutants, wildtype, config)
    total = sum(rates)
    total > 0 || return (:no_event, :none)
    rand(rng)
    r = rand(rng) * total
    limits = cumsum(collect(rates))
    index = findfirst(limit -> r <= limit, limits)
    return (
        index <= 2 ? :divide : :death,
        index in (1, 3) ? :mutant : :wildtype,
    )
end

"""
    should_introduce_mutant(population, n1, wildtype_parent, introduced) -> Bool

Return true exactly once when population reaches `n1`, the dividing parent is
wild type, and the focal mutant has not already been introduced.
"""
should_introduce_mutant(
    population::Integer,
    n1::Integer,
    wildtype_parent::Bool,
    introduced::Bool,
) = population >= n1 && wildtype_parent && !introduced
