using LinearAlgebra, NeuralTruck, OrdinaryDiffEqTsit5, Random, Statistics, Test

const T = NeuralTruck

"Drives at a constant steering angle until the turn is steady."
function steady_turn(truck, steer; speed=12.0, seconds=25)
    state, transfer = T.standing_start(speed), 0.0
    for _ in 1:round(Int, seconds / T.STEP)
        push = 0.8 * (speed - state[T.SPEED]) + truck.air_drag * speed^2 / 35_500
        state, transfer = T.drive_on(truck, state, steer, push)
    end
    return state, transfer
end

@testset "Truck" begin
    truck = T.Truck()
    weight = (truck.tractor_mass + truck.trailer_mass) * T.GRAVITY

    @testset "The axles carry the weight" begin
        @test sum(T.axle_loads(truck)) ≈ weight
        @test all(>(0), T.axle_loads(truck))
    end

    @testset "Without steering it drives straight" begin
        state = T.standing_start(20.0)
        for _ in 1:100
            state, _ = T.drive_on(truck, state, 0.0, 0.0)
        end
        @test all(abs.(state[[T.SIDE_SPEED, T.YAW_RATE, T.FOLD, T.ROLL]]) .< 1e-12)
        @test state[T.SPEED] < 20
    end

    @testset "Left and right are the same" begin
        left, transfer = steady_turn(truck, 0.03)
        right, other = steady_turn(truck, -0.03)
        @test transfer ≈ -other rtol = 1e-9
        @test left[T.YAW_RATE] ≈ -right[T.YAW_RATE] rtol = 1e-9
    end

    @testset "A slow bend agrees with the formula for a stiff block" begin
        stiff = T.Truck(; tractor_roll_stiffness=5e7, trailer_roll_stiffness=5e7, roll_damping=1e6)
        state, transfer = steady_turn(stiff, 0.03; speed=8.0, seconds=40)
        side = state[T.SPEED] * state[T.YAW_RATE] / T.GRAVITY
        @test transfer ≈ side * T.Textbook(stiff).share_per_g rtol = 0.03
    end

    @testset "Its own integrator agrees with a precise one" begin
        start = T.standing_start(18.0)
        slope(state, _, _) = T.motion(truck, state, 0.03, -0.5).change
        precise = solve(ODEProblem(slope, start, (0.0, 3.0)), Tsit5(); reltol=1e-10, abstol=1e-10)
        mine = start
        for _ in 1:30
            mine, _ = T.drive_on(truck, mine, 0.03, -0.5)
        end
        @test mine ≈ precise.u[end] rtol = 1e-6
    end

    @testset "It tips over when it turns too hard" begin
        state = T.standing_start(22.0)
        for _ in 1:80
            state, _ = T.drive_on(truck, state, 0.1, 0.0)
            T.has_tipped(state) && break
        end
        @test T.has_tipped(state)
    end
end

@testset "Road" begin
    @testset "A full circle leads back to its start" begin
        road = T.Road(fill(1 / 50, 400))
        spot = T.Spot(0.0, 0.0, 0.0)
        for _ in 1:200
            spot = T.move(road, spot, 10.0, 0.0, 10 / 50)
        end
        @test abs(spot.aside) < 1e-9 && abs(spot.heading) < 1e-9
        @test spot.along ≈ 200
    end

    @testset "A bend turns by its angle" begin
        @test sum(T.bend(80.0, -1.2, 30.0)) ≈ -1.2 rtol = 0.03
    end

    @testset "The driver stays in the lane" begin
        road = T.random_road(Xoshiro(4))
        load = T.Load(22_500.0, 2.1)
        steady(seen, spot, _) =
            (T.steer_along(road, spot, seen[T.SPEED]), 0.5 * (9 - seen[T.SPEED]), load)
        drive = T.drive(Xoshiro(5), T.Truck(), road, steady; speed=9.0, most_seconds=100.0)
        @test maximum(abs(spot.aside) for spot in drive.spots) < 0.6
    end
end

"Recordings of a made-up linear truck."
function toy_recordings(rng, count, length)
    pull = 0.9I(T.SEEN) + 0.02 .* randn(rng, T.SEEN, T.SEEN)
    push = 0.1 .* randn(rng, T.SEEN, T.COMMANDS)
    map(1:count) do _
        states = randn(rng, T.SEEN, length + 1)
        commands = randn(rng, T.COMMANDS, length)
        for k in 1:length
            states[:, k + 1] = pull * states[:, k] + push * commands[:, k]
        end
        T.Recording(states, commands, vec(0.3 .* states[1, :]))
    end
end

@testset "Learning" begin
    rng = Xoshiro(1)
    recordings = toy_recordings(rng, 20, 40)
    scales = T.Scales(recordings)

    @testset "Slopes match small changes" begin
        network = T.random_network(rng, [T.SEEN + T.COMMANDS, 6, 5, T.SEEN + 1])
        windows = T.random_windows(rng, recordings, 4, 3)
        slopes = T.blank(network)
        T.rollout_slopes!(slopes, network, scales, windows)
        function loss()
            state, total = windows.states[:, :, 1], 0.0
            transfer = zeros(3)
            scratch = T.Scratch(network, 3)
            for step in 1:4
                T.predict!(state, transfer, scratch, network, scales, windows.commands[:, :, step])
                miss = (state .- windows.states[:, :, step + 1]) ./ scales.state_size
                off = transfer .- windows.transfer[:, step + 1]
                total += sum(abs2, miss) + T.TRANSFER_WEIGHT * sum(abs2, off)
            end
            return 0.5 * total / 12
        end
        for (values, slope) in zip(T.parameters(network), T.parameters(slopes))
            place = rand(rng, eachindex(values))
            kept, small = values[place], 1e-5
            values[place] = kept + small
            up = loss()
            values[place] = kept - small
            down = loss()
            values[place] = kept
            @test (up - down) / 2small ≈ slope[place] rtol = 1e-4 atol = 1e-8
        end
    end

    @testset "It learns a simple truck" begin
        lessons = [T.Lesson(; batches=1500, rate=5e-3, rollout=1)]
        ensemble = T.train_ensemble(3, recordings; members=1, lessons)
        test = T.random_windows(rng, recordings, 1, 200)
        states, transfer = test.states[:, :, 1], zeros(200)
        network = ensemble.networks[1]
        T.predict!(states, transfer, T.Scratch(network, 200), network, scales, test.commands[:, :, 1])
        miss = (states .- test.states[:, :, 2]) ./ scales.state_size
        @test sqrt(mean(abs2, miss)) < 0.1
    end
end

@testset "Bounds" begin
    @testset "The factor covers the wanted share of new errors" begin
        rng = Xoshiro(2)
        make() = (0.1 .* randn(rng, T.HORIZON), zeros(T.HORIZON))
        shares = map(1:200) do _
            bounds = T.bounds_from([make() for _ in 1:400]; probability=0.9)
            mean(T.worst_score(bounds.usual_miss, make()) <= bounds.factor for _ in 1:200)
        end
        @test mean(shares) ≈ 0.9 atol = 0.02
    end
end

"A network that is right about everything except what the load changes: a higher load leans more."
function leaning_network()
    network = T.random_network(Xoshiro(5), [T.SEEN + T.COMMANDS, 4, T.SEEN + 1])
    foreach(values -> values .= 0, T.parameters(network))
    network.weights[1][1, T.SEEN + 4] = 0.1 # only the height of the load counts
    network.weights[2][end, 1] = 1.0        # and it moves the load transfer
    return network
end

@testset "Load" begin
    @testset "A higher load tips the truck sooner" begin
        transfer(height) = steady_turn(T.loaded(T.Truck(), T.Load(26_000.0, height)), 0.03)[2]
        @test transfer(1.7) < transfer(2.1) < transfer(2.5)
    end

    @testset "At first the guard plans for a high load" begin
        belief = T.Belief(26_000.0)
        @test T.best_guess(belief).height ≈ mean(T.LOAD_HEIGHTS)
        @test T.cautious(belief).height == last(T.LOAD_HEIGHTS)
    end

    @testset "It finds the height that explains what it saw" begin
        ones_ = ones(T.SEEN)
        scales = T.Scales(zeros(T.SEEN), ones_, ones(T.COMMANDS), ones_)
        ensemble = T.Ensemble([leaning_network()], scales)
        guard = T.Guard(T.Learned(ensemble, T.Bounds(zeros(T.HORIZON), 0.0)), T.Road(zeros(500)), 26_000.0)
        transfer = tanh(0.1 * (2.4 - 2.1) / 0.3) # what the network says for 2.4 m
        for _ in 1:40
            append!(guard.watched, [(zeros(T.SEEN), zeros(2), [0.0, transfer]) for _ in 1:(T.WATCH + 1)])
            T.look_at_the_load!(guard)
            empty!(guard.watched)
        end
        @test T.best_guess(guard.belief).height ≈ 2.4 atol = 0.05
        @test T.cautious(guard.belief).height > 2.4
    end
end

@testset "Guard" begin
    truck = T.Truck()
    road = T.Road([zeros(150); T.bend(60.0, 1.5, 30.0); zeros(150)])
    guard = T.Guard(T.Textbook(truck), road, 26_000.0; fixed=T.Load(26_000.0, 2.1))
    seen = [20.0; zeros(T.SEEN - 1)]
    @test guard(seen, T.Spot(0.0, 0.0, 0.0), 0.0)[2] == maximum(T.PEDALS)
    @test guard(seen, T.Spot(150.0, 0.0, 0.0), 0.0)[2] < 0
end
