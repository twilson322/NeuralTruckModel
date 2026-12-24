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

function expect(foresight::Learned, road, spot, seen, pushes, factor)
    outlook = foresee(foresight.ensemble, road, spot, seen, pushes)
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

function expect(foresight::Textbook, road, spot, seen, pushes, factor)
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

"What the guard saw at one moment, and what it did."
struct Moment
    seen::Vector{Float64}
    spot::Spot
    push::Float64
    transfer::Float64
end

"""
Picks the pedal. With `learning` above 0 it checks its own past predictions while it drives, and
widens or narrows its bounds until they hold as often as they should.
"""
mutable struct Guard{F<:Foresight}
    foresight::F
    road::Road
    factor::Float64
    learning::Float64
    past::Vector{Moment}
end

Guard(foresight, road; factor=0.0, learning=0.0) = Guard(foresight, road, factor, learning, Moment[])

const LOOK_BACK = 20 # steps

function (guard::Guard)(seen, spot, transfer)
    push = choose_push(guard, seen, spot)
    if guard.learning > 0
        push!(guard.past, Moment(seen, spot, push, transfer))
        learn_from_the_past!(guard)
    end
    return steer_along(guard.road, spot, seen[SPEED]), push
end

function choose_push(guard::Guard, seen, spot)
    expected = expect(guard.foresight, guard.road, spot, seen, plans(), guard.factor)
    for (plan, push) in enumerate(PEDALS)
        too_fast = push > 0 && seen[SPEED] + push * COMMITTED * STEP > TOP_SPEED
        too_fast || maximum(view(expected, :, plan)) > LIMIT || return push
    end
    return PEDALS[end]
end

const WANTED_MISSES = 0.05

"Adaptive conformal inference: every miss widens the bounds, and every hit narrows them a little."
function learn_from_the_past!(guard::Guard{Learned})
    length(guard.past) > LOOK_BACK || return
    length(guard.past) > LOOK_BACK + 1 && popfirst!(guard.past)
    (; ensemble, bounds) = guard.foresight
    (; seen, spot) = guard.past[1]
    pushes = [moment.push for moment in guard.past[1:LOOK_BACK]]
    outlook = foresee(ensemble, guard.road, spot, seen, reshape(pushes, :, 1))
    truth = [moment.transfer for moment in guard.past[2:end]]
    miss = view(bounds.usual_miss, 1:LOOK_BACK)
    score = worst_score(miss, (vec(outlook.transfer) .- truth, vec(outlook.spread)))
    guard.factor = adjusted(guard.factor, score > guard.factor, guard.learning)
end

adjusted(factor, missed, learning) = factor * exp(learning * (missed - WANTED_MISSES))
