"""
A neural network that learns how a loaded truck drives, bounds that say how wrong it can be, and a
guard that uses both to pick a safe speed.
"""
module NeuralTruck

using LinearAlgebra, Random, Statistics

include("truck.jl")
include("road.jl")
include("load.jl")
include("network.jl")
include("training.jl")
include("driving.jl")
include("bounds.jl")
include("guard.jl")

end
