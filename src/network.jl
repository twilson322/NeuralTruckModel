# A small neural network with its own training code.

struct Network
    weights::Vector{Matrix{Float64}}
    offsets::Vector{Vector{Float64}}
end

function random_network(rng, sizes)
    weights = [randn(rng, sizes[k + 1], sizes[k]) ./ sqrt(sizes[k]) for k in 1:(length(sizes) - 1)]
    weights[end] .*= 0.1 # starts close to "nothing changes"
    return Network(weights, [zeros(size(weight, 1)) for weight in weights])
end

parameters(network::Network) = [network.weights; network.offsets]
blank(network::Network) = Network(zero.(network.weights), zero.(network.offsets))

"Output for a batch, one column each, and the values of every layer that the slopes need."
function forward(network::Network, input)
    layers = [input]
    for (k, (weight, offset)) in enumerate(zip(network.weights, network.offsets))
        value = weight * layers[end] .+ offset
        push!(layers, k < length(network.weights) ? tanh.(value) : value)
    end
    return layers[end], layers
end

"Adds the slopes of the loss to `slopes`. Takes and gives the slope by output and by input."
function backward!(slopes::Network, network::Network, layers, by_output)
    by_value = by_output
    for k in length(network.weights):-1:1
        mul!(slopes.weights[k], by_value, layers[k]', 1.0, 1.0)
        slopes.offsets[k] .+= vec(sum(by_value; dims=2))
        by_input = network.weights[k]' * by_value
        k == 1 && return by_input
        by_value = by_input .* (1 .- layers[k] .^ 2)
    end
end

"The Adam method."
struct Adam
    averages::Vector{Array{Float64}}
    squares::Vector{Array{Float64}}
    count::Base.RefValue{Int}
end

Adam(network::Network) = Adam(zero.(parameters(network)), zero.(parameters(network)), Ref(0))

function improve!(network::Network, slopes::Network, adam::Adam, rate)
    keep_average, keep_square = 0.9, 0.999
    count = adam.count[] += 1
    scale = sqrt(1 - keep_square^count) / (1 - keep_average^count)
    for (values, slope, average, square) in
        zip(parameters(network), parameters(slopes), adam.averages, adam.squares)
        @. average = keep_average * average + (1 - keep_average) * slope
        @. square = keep_square * square + (1 - keep_square) * slope^2
        @. values -= rate * scale * average / (sqrt(square) + 1e-8)
        fill!(slope, 0.0)
    end
end
