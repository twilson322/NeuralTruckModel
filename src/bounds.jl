# How far ahead the learned truck can be trusted, and by how much it may be wrong.
#
# This is split conformal prediction. Drives that were not used for training show how large the
# errors are compared with what the ensemble expects of itself. The bounds then hold a whole
# prediction with the wanted probability, for drives like those.

const HORIZON = 50 # steps, which is 5 s

"Predicted load transfer of several plans, one column each, with the disagreement of the ensemble."
struct Outlook
    transfer::Matrix{Float64} # step, plan
    spread::Matrix{Float64}
end

"""
Looks ahead along the road for several pedal plans at once, one column of `pushes` each. The driver
keeps steering along the road. `load` holds the inputs of the network for the load.
"""
function foresee(ensemble::Ensemble, road::Road, spot::Spot, seen, pushes, load)
    count, plans = size(pushes)
    sum_, squares = zeros(count, plans), zeros(count, plans)
    states, before = zeros(SEEN, plans), zeros(SEEN, plans)
    commands, transfer = zeros(COMMANDS, plans), zeros(plans)
    commands[3:4, :] .= load
    spots = fill(spot, plans)
    for network in ensemble.networks
        scratch = Scratch(network, plans)
        states .= seen
        fill!(spots, spot)
        for step in 1:count
            for plan in 1:plans
                commands[1, plan] = steer_along(road, spots[plan], states[SPEED, plan])
                commands[2, plan] = pushes[step, plan]
            end
            before .= states
            predict!(states, transfer, scratch, network, ensemble.scales, commands)
            for plan in 1:plans
                middle(place) = 0.5 * (before[place, plan] + states[place, plan])
                spots[plan] =
                    move(road, spots[plan], middle(SPEED), middle(SIDE_SPEED), middle(YAW_RATE))
                sum_[step, plan] += transfer[plan]
                squares[step, plan] += transfer[plan]^2
            end
        end
    end
    members = length(ensemble.networks)
    average = sum_ ./ members
    return Outlook(average, sqrt.(max.(squares ./ members .- average .^ 2, 0.0)))
end

struct Bounds
    usual_miss::Vector{Float64} # for every step ahead
    factor::Float64
end

"A moment of a drive from which the learned truck can be compared with what happened next."
struct Check
    road::Road
    drive::Drive
    first::Int
end

function errors_and_spread(ensemble, check::Check)
    recording = check.drive.recording
    last = check.first + HORIZON - 1
    outlook = foresee(
        ensemble, check.road, check.drive.spots[check.first], recording.states[:, check.first],
        recording.commands[2:2, check.first:last]', recording.commands[3:4, check.first],
    )
    truth = check.drive.transfer[(check.first + 1):(last + 1)]
    return vec(outlook.transfer) .- truth, vec(outlook.spread)
end

"One random moment of every drive, so that the checks do not depend on each other."
function random_checks(rng, roads, drives)
    long = [k for k in eachindex(drives) if steps(drives[k].recording) > HORIZON + 10]
    return [
        Check(roads[k], drives[k], rand(rng, 1:(steps(drives[k].recording) - HORIZON))) for
        k in long
    ]
end

"Largest error of a prediction, in units of what the bounds expect before scaling."
worst_score(usual_miss, (errors, spread)) = maximum(abs.(errors) ./ hypot.(usual_miss, spread))

"""
Bounds that hold a whole prediction with the given probability. Half of the results give the usual
size of the errors, and the other half the factor.
"""
function bounds_from(results; probability=0.95)
    half = length(results) ÷ 2
    misses = reduce(hcat, [abs.(errors) for (errors, _) in results[1:half]])
    usual_miss = [quantile(step, 0.68) for step in eachrow(misses)]
    scores = sort([worst_score(usual_miss, result) for result in results[(half + 1):end]])
    place = ceil(Int, (length(scores) + 1) * probability)
    place <= length(scores) || error("too few checks for this probability")
    return Bounds(usual_miss, scores[place])
end

look_back(ensemble, checks::Vector{Check}) =
    in_parallel(check -> errors_and_spread(ensemble, check), checks)

calibrate(ensemble, checks::Vector{Check}; probability=0.95) =
    bounds_from(look_back(ensemble, checks); probability)

"Share of whole predictions that stay inside the bounds, and of single moments that do."
function coverage(ensemble, bounds::Bounds, checks::Vector{Check})
    results = look_back(ensemble, checks)
    inside = [
        abs.(errors) .<= bounds.factor .* hypot.(bounds.usual_miss, spread) for
        (errors, spread) in results
    ]
    return mean(all.(inside)), mean(mean.(inside))
end

function in_parallel(work, items)
    results = Vector{Any}(undef, length(items))
    Threads.@threads for index in eachindex(items)
        results[index] = work(items[index])
    end
    return [results...]
end
