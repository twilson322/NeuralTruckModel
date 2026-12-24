# Learning the truck from recorded drives.

const COMMANDS = 4 # steering, pedal, and the mass and height of the load

"What the sensors saw on one drive, one column for every step."
struct Recording
    states::Matrix{Float64}
    commands::Matrix{Float64}
    transfer::Vector{Float64}
end

steps(recording::Recording) = size(recording.commands, 2)

"Turns physical units into numbers of similar size, and back."
struct Scales
    state_middle::Vector{Float64}
    state_size::Vector{Float64}
    command_size::Vector{Float64}
    change_size::Vector{Float64} # of the state in one step
end

function Scales(recordings::Vector{Recording})
    states = reduce(hcat, [r.states for r in recordings])
    commands = reduce(hcat, [r.commands for r in recordings])
    changes = reduce(hcat, [diff(r.states; dims=2) for r in recordings])
    spread(values) = vec(std(values; dims=2))
    return Scales(vec(mean(states; dims=2)), spread(states), spread(commands), spread(changes))
end

"Several learned trucks that started differently and saw different mixes of drives."
struct Ensemble
    networks::Vector{Network}
    scales::Scales
end

"Room for one step of a network, so that looking ahead does not ask for new memory."
struct Scratch
    layers::Vector{Matrix{Float64}}
end

Scratch(network::Network, plans) =
    Scratch([zeros(size(network.weights[1], 2), plans),
             (zeros(size(weight, 1), plans) for weight in network.weights)...])

"""
One step of a learned truck for a batch of states, one column each. Replaces the states by the next
ones and writes the load transfer there.
"""
function predict!(states, transfer, scratch::Scratch, network::Network, scales::Scales, commands)
    input, output = scratch.layers[1], scratch.layers[end]
    for plan in axes(states, 2)
        for k in 1:SEEN
            input[k, plan] = (states[k, plan] - scales.state_middle[k]) / scales.state_size[k]
        end
        for k in 1:COMMANDS
            input[SEEN + k, plan] = commands[k, plan] / scales.command_size[k]
        end
    end
    for k in eachindex(network.weights)
        value = scratch.layers[k + 1]
        mul!(value, network.weights[k], scratch.layers[k])
        value .+= network.offsets[k]
        k < length(network.weights) && (value .= tanh.(value))
    end
    for plan in axes(states, 2)
        for k in 1:SEEN
            states[k, plan] += scales.change_size[k] * output[k, plan]
        end
        transfer[plan] = output[SEEN + 1, plan]
    end
end

Base.@kwdef struct Lesson
    batches::Int
    rate::Float64
    rollout::Int # steps that the network predicts in a row
end

const LESSONS = [
    Lesson(; batches=6000, rate=3e-3, rollout=1),
    Lesson(; batches=6000, rate=1.5e-3, rollout=5),
    Lesson(; batches=8000, rate=8e-4, rollout=15),
    Lesson(; batches=8000, rate=2e-4, rollout=30),
]
const HIDDEN = [48, 48]
const BATCH = 128

function train(rng, recordings::Vector{Recording}, scales::Scales; lessons=LESSONS)
    network = random_network(rng, [SEEN + COMMANDS; HIDDEN; SEEN + 1])
    slopes, adam = blank(network), Adam(network)
    drawn = rand(rng, recordings, length(recordings)) # every network sees a different mix
    for lesson in lessons
        long_enough = filter(r -> steps(r) > lesson.rollout, drawn)
        for batch in 1:lesson.batches
            windows = random_windows(rng, long_enough, lesson.rollout)
            rollout_slopes!(slopes, network, scales, windows)
            fade = 0.5 * (1 + cos(pi * batch / lesson.batches))
            improve!(network, slopes, adam, lesson.rate * (0.05 + 0.95 * fade))
        end
    end
    return network
end

"Pieces of recordings: states and transfer have one more step than commands."
struct Windows
    states::Array{Float64,3}   # state, piece, step
    commands::Array{Float64,3}
    transfer::Matrix{Float64}  # piece, step
end

function random_windows(rng, recordings, count, pieces=BATCH)
    windows = Windows(
        zeros(SEEN, pieces, count + 1), zeros(COMMANDS, pieces, count), zeros(pieces, count + 1)
    )
    for piece in 1:pieces
        recording = rand(rng, recordings)
        copy_window!(windows, piece, recording, rand(rng, 1:(steps(recording) - count + 1)))
    end
    return windows
end

function copy_window!(windows::Windows, piece, recording, first)
    count = size(windows.commands, 3)
    windows.states[:, piece, :] = view(recording.states, :, first:(first + count))
    windows.commands[:, piece, :] = view(recording.commands, :, first:(first + count - 1))
    windows.transfer[piece, :] = view(recording.transfer, first:(first + count))
end

const TRANSFER_WEIGHT = 25.0

"Predicts every window from its first state and adds the slopes of the squared error."
function rollout_slopes!(slopes, network, scales, windows)
    count = size(windows.commands, 3)
    pieces = size(windows.states, 2)
    size_of_change = scales.change_size ./ scales.state_size
    state = (view(windows.states, :, :, 1) .- scales.state_middle) ./ scales.state_size
    passes = Vector{Any}(undef, count)
    misses = Vector{Matrix{Float64}}(undef, count)
    for step in 1:count
        output, layers =
            forward(network, [state; view(windows.commands, :, :, step) ./ scales.command_size])
        state = state .+ size_of_change .* view(output, 1:SEEN, :)
        target = (view(windows.states, :, :, step + 1) .- scales.state_middle) ./ scales.state_size
        miss = zeros(SEEN + 1, pieces)
        miss[1:SEEN, :] = state .- target
        miss[SEEN + 1, :] = TRANSFER_WEIGHT .* (output[SEEN + 1, :] .- windows.transfer[:, step + 1])
        passes[step], misses[step] = layers, miss
    end
    share = 1 / (count * pieces)
    by_state = zeros(SEEN, pieces)
    for step in count:-1:1
        by_state .+= share .* view(misses[step], 1:SEEN, :)
        by_output = [size_of_change .* by_state; share .* view(misses[step], SEEN + 1:SEEN + 1, :)]
        by_input = backward!(slopes, network, passes[step], by_output)
        by_state .+= view(by_input, 1:SEEN, :)
    end
end

function train_ensemble(seed, recordings::Vector{Recording}; members=5, lessons=LESSONS)
    scales = Scales(recordings)
    networks = Vector{Network}(undef, members)
    Threads.@threads for member in 1:members
        networks[member] = train(Xoshiro(seed + member), recordings, scales; lessons)
    end
    return Ensemble(networks, scales)
end
