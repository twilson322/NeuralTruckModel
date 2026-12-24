# The load on the trailer. The truck's own scales give its mass. How high it sits decides when the
# truck tips, and nothing on the truck measures that.

const LOAD_MASSES = (14_000.0, 31_000.0) # kg of the loaded trailer
const LOAD_HEIGHTS = (1.6, 2.6)          # m of its center of mass

struct Load
    mass::Float64
    height::Float64
end

function random_load(rng)
    between((low, high)) = low + (high - low) * rand(rng)
    return Load(between(LOAD_MASSES), between(LOAD_HEIGHTS))
end

function loaded(truck::Truck, load::Load)
    share = load.mass / truck.trailer_mass
    kept = (name => getfield(truck, name) for name in fieldnames(Truck))
    return Truck(;
        kept...,
        trailer_mass=load.mass,
        trailer_height=load.height,
        trailer_inertia=share * truck.trailer_inertia,
        trailer_roll_inertia=share * truck.trailer_roll_inertia,
    )
end

"The load as inputs of the network, both of ordinary size."
load_inputs(load::Load) = [(load.mass - 22_500) / 5_000, (load.height - 2.1) / 0.3]

"What the guard knows about the height of its load: a weight for every height it could have."
struct Belief
    mass::Float64
    heights::Vector{Float64}
    evidence::Vector{Float64} # logarithm of the weights
end

Belief(mass) = Belief(mass, collect(range(LOAD_HEIGHTS...; length=11)), zeros(11))

function weights(belief::Belief)
    shares = exp.(belief.evidence .- maximum(belief.evidence))
    return shares ./ sum(shares)
end

function mean_and_spread(belief::Belief)
    shares = weights(belief)
    middle = dot(shares, belief.heights)
    return middle, sqrt(dot(shares, (belief.heights .- middle) .^ 2))
end

"The load to plan for: higher than expected, by more the less the guard knows."
function cautious(belief::Belief)
    CAUTION = 1.65 # standard deviations, for 95% on one side
    middle, spread = mean_and_spread(belief)
    return Load(belief.mass, min(middle + CAUTION * spread, last(belief.heights)))
end

best_guess(belief::Belief) = Load(belief.mass, first(mean_and_spread(belief)))
