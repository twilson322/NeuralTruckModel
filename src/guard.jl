# The guard at the pedals. It drives as fast as it can while every predicted load transfer, with its
# bounds, stays under a limit.

const LIMIT = 0.8            # of the load transfer, so that a fifth of the weight stays on both sides
const RETREAT = -2.5         # m/s2, the braking that must always remain a way out
const COMMITTED = 5          # steps before that braking could begin
const PEDALS = [1.0, 0.6, 0.2, -0.3, -0.9, -1.6, -2.5, -3.5]

"Every pedal position now, followed by braking."
plans() = [step <= COMMITTED ? push : min(push, RETREAT) for step in 1:HORIZON, push in PEDALS]

"What a guard uses to look ahead. Gives the largest load transfer it has to expect, step by plan."
abstract type Foresight end

"The learned truck. A factor of 0 trusts it blindly."
struct Learned <: Foresight
    ensemble::Ensemble
    bounds::Bounds
end

function expect(foresight::Learned, road, spot, seen, pushes, load, factor)
    outlook = foresee(foresight.ensemble, road, spot, seen, pushes, load_inputs(load))
    miss = foresight.bounds.usual_miss
    return abs.(outlook.transfer) .+ factor .* hypot.(miss, outlook.spread)
end

"The formula from a textbook, for a truck that is one stiff block in a steady bend."
struct Textbook <: Foresight
    share_per_g::Float64 # load transfer at a side acceleration of 1 g
end

function Textbook(truck::Truck)
    mass = truck.tractor_mass + truck.trailer_mass
    height =
        (truck.tractor_mass * truck.tractor_height + truck.trailer_mass * truck.trailer_height) /
        mass
    return Textbook(2 * height / truck.track)
end

function expect(foresight::Textbook, road, spot, seen, pushes, load, factor)
    transfer = zeros(size(pushes))
    for plan in axes(pushes, 2)
        speed, along = seen[SPEED], spot.along
        for step in axes(pushes, 1)
            speed = clamp(speed + STEP * pushes[step, plan], 0.5, TOP_SPEED)
            along += STEP * speed
            side = speed^2 * curvature_at(road, along) / GRAVITY
            transfer[step, plan] = abs(side) * foresight.share_per_g
        end
    end
    return transfer
end

"""
Picks the pedal. It plans for a high load at first, and finds out while driving how high the load
is. A `fixed` load switches that off.
"""
struct Guard{F<:Foresight}
    foresight::F
    road::Road
    belief::Belief
    fixed::Union{Nothing,Load}
    factor::Float64
    watched::Vector{NTuple{3,Vector{Float64}}} # seen, commands, and roll and load transfer now
end

Guard(foresight, road, mass; fixed=nothing, factor=0.0) =
    Guard(foresight, road, Belief(mass), fixed, factor, NTuple{3,Vector{Float64}}[])

const WATCH = 10 # steps between two looks at the load

function (guard::Guard)(seen, spot, transfer)
    load = something(guard.fixed, cautious(guard.belief))
    steer = steer_along(guard.road, spot, seen[SPEED])
    push = choose_push(guard, seen, spot, load)
    if isnothing(guard.fixed)
        push!(guard.watched, (seen, [steer, push], [seen[ROLL], transfer]))
        length(guard.watched) > WATCH && look_at_the_load!(guard)
    end
    return steer, push, load
end

function choose_push(guard::Guard, seen, spot, load)
    expected = expect(guard.foresight, guard.road, spot, seen, plans(), load, guard.factor)
    for (plan, push) in enumerate(PEDALS)
        too_fast = push > 0 && seen[SPEED] + push * COMMITTED * STEP > TOP_SPEED
        too_fast || maximum(view(expected, :, plan)) > LIMIT || return push
    end
    return PEDALS[end]
end

"""
Miss of the network over a second that says nothing about the load, for the roll in rad and for the
load transfer. Several times its usual miss, because the same small error comes back all the time.
"""
const SURPRISES = [0.014, 0.1]

"""
Drives the last second again on the network, once for every height the load could have. Heights that
explain what the sensors saw gain weight.
"""
function look_at_the_load!(guard::Guard)
    (; belief, watched) = guard
    (; networks, scales) = guard.foresight.ensemble
    network = first(networks)
    count = length(belief.heights)
    states = repeat(watched[1][1], 1, count)
    commands = zeros(COMMANDS, count)
    for (k, height) in enumerate(belief.heights)
        commands[3:4, k] = load_inputs(Load(belief.mass, height))
    end
    transfer, scratch = zeros(count), Scratch(network, count)
    for step in 1:WATCH
        commands[1:2, :] .= watched[step][2]
        predict!(states, transfer, scratch, network, scales, commands)
        roll_seen, transfer_seen = watched[step + 1][3]
        for k in 1:count
            misses = [states[ROLL, k] - roll_seen, transfer[k] - transfer_seen] ./ SURPRISES
            belief.evidence[k] -= 0.5 * sum(abs2, misses) / WATCH
        end
    end
    deleteat!(watched, 1:WATCH)
end
