# Drives of the truck, and what its sensors record.

"Random errors of the sensors, for every seen state and for the load transfer."
const SENSOR_NOISE = [0.05, 0.02, 0.002, 0.001, 0.002, 0.001, 0.003, 0.0005, 0.03]
const TRANSFER_NOISE = 0.01

sense(rng, state) = state[1:SEEN] .+ SENSOR_NOISE .* randn(rng, SEEN)
sense_transfer(rng, transfer) = transfer + TRANSFER_NOISE * randn(rng)

"Everything about one drive along a road."
struct Drive
    recording::Recording
    spots::Vector{Spot}
    transfer::Vector{Float64} # without sensor errors
    tipped::Bool
    finished::Bool
end

duration(drive::Drive) = STEP * steps(drive.recording)

"""
Drives along a road until its end, or until the truck tips over. `choose` gets what the sensors see
now and gives the steering, the pedal, and the load that it reckons with.
"""
function drive(rng, truck::Truck, road::Road, choose; speed=15.0, most_seconds=200.0)
    state = standing_start(speed)
    spot = Spot(0.0, 0.0, 0.0)
    transfer = 0.0
    seen, spots = [sense(rng, state)], [spot]
    transfers, sensed = [0.0], [sense_transfer(rng, 0.0)]
    commands = Vector{Vector{Float64}}()
    finished = false
    while !has_tipped(state) && !finished && length(commands) < most_seconds / STEP
        steer, push, load = choose(seen[end], spot, sensed[end])
        push!(commands, [steer; push; load_inputs(load)])
        next, transfer = drive_on(truck, state, steer, push)
        middle(place) = 0.5 * (state[place] + next[place])
        spot = move(road, spot, middle(SPEED), middle(SIDE_SPEED), middle(YAW_RATE))
        state = next
        push!(seen, sense(rng, state))
        push!(spots, spot)
        push!(transfers, transfer)
        push!(sensed, sense_transfer(rng, transfer))
        finished = spot.along >= road_length(road) - 60
    end
    recording = Recording(reduce(hcat, seen), reduce(hcat, commands), sensed)
    return Drive(recording, spots, transfers, has_tipped(state), finished)
end

const TOP_SPEED = 25.0 # m/s
const MOST_PUSH = 1.0  # m/s2
const MOST_BRAKE = -3.5

"""
A driver who aims for a random load transfer in every bend, sometimes too much, and never holds the
wheel quite still. That gives recordings of all kinds of driving.
"""
function bold_driver(rng, road::Road, load::Load)
    daring = 0.15 + 0.85 * rand(rng)
    # Side acceleration that roughly lifts the wheels of this load.
    at_the_limit = 0.8 * GRAVITY / Textbook(loaded(Truck(), load)).share_per_g
    wander = zeros(2)
    return function (seen, spot, _)
        speed = seen[SPEED]
        # The speed at which the sharpest bend ahead would give the wanted load transfer.
        sharpest = maximum(abs(curvature_at(road, spot.along + ahead)) for ahead in 0:5:60)
        wanted = min(TOP_SPEED, sqrt(daring * at_the_limit / max(sharpest, 1e-3)))
        wander .= 0.9 .* wander .+ [0.006, 0.4] .* randn(rng, 2)
        push = clamp(0.8 * (wanted - speed) + wander[2], MOST_BRAKE, MOST_PUSH)
        return steer_along(road, spot, speed) + wander[1], push, load
    end
end

"Drives with random loads that were weighed and measured before."
function record_drives(seed, count; meters=900)
    recordings = Vector{Recording}(undef, count)
    Threads.@threads for index in 1:count
        rng = Xoshiro(hash((seed, index)))
        road, load = random_road(rng, meters), random_load(rng)
        driver = bold_driver(rng, road, load)
        drive_ = drive(rng, loaded(Truck(), load), road, driver; speed=6 + 16 * rand(rng))
        recordings[index] = without_the_tip(drive_)
    end
    return recordings
end

"A truck that has begun to tip over cannot be saved, so the last second before it is left out."
function without_the_tip(drive::Drive)
    recording = drive.recording
    drive.tipped || return recording
    kept = max(1, steps(recording) - 10)
    return Recording(
        recording.states[:, 1:(kept + 1)], recording.commands[:, 1:kept],
        recording.transfer[1:(kept + 1)],
    )
end
