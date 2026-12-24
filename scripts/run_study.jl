# Trains the learned truck and runs the experiments behind the results.
#
#     julia -t auto --project=. scripts/run_study.jl            everything, about 90 minutes
#     julia -t auto --project=. scripts/run_study.jl guards     one study, with the saved network

using LinearAlgebra, NeuralTruck, Random, Serialization, Statistics

const T = NeuralTruck
const TRUCK = T.Truck()
const SAVED = joinpath("results", "learned.jls")
BLAS.set_num_threads(1) # the threads work on different drives instead

include("json.jl")

"Random roads, and one drive on each."
function drives(seed, truck, count, make_driver)
    roads = [T.random_road(Xoshiro(hash((seed, k)))) for k in 1:count]
    results = T.in_parallel(1:count) do k
        T.drive(Xoshiro(hash((seed, k, "sensors"))), truck, roads[k], make_driver(roads[k]))
    end
    return roads, T.Drive[results...]
end

bold(road) = T.bold_driver(Xoshiro(hash(road.curvature)), road)
guarded(foresight; factor=0.0, learning=0.0) = road -> T.Guard(foresight, road; factor, learning)

"Trains the network, then measures its errors on drives by a guard that trusts it."
function learn()
    recordings = T.record_drives(1, TRUCK, 1200)
    println("recorded $(sum(T.steps, recordings)) steps")
    ensemble = T.train_ensemble(5, recordings)
    first_guess = T.Bounds(fill(0.05, T.HORIZON), 0.0)
    roads, results = drives("calibration", TRUCK, 400, guarded(T.Learned(ensemble, first_guess)))
    checks = T.random_checks(Xoshiro(4), roads, results)
    bounds = T.calibrate(ensemble, checks)
    serialize(SAVED, (ensemble.networks, ensemble.scales, bounds))
    hours = sum(T.steps, recordings) * T.STEP / 3600
    (; state_middle, state_size, command_size, change_size) = ensemble.scales
    save("network", (;
        hours,
        members=[(; weights=n.weights, offsets=n.offsets) for n in ensemble.networks],
        scales=(; state_middle, state_size, command_size, change_size),
        usual_miss=bounds.usual_miss,
        factor=bounds.factor,
    ))
end

function load_learned()
    networks, scales, bounds = deserialize(SAVED)
    return T.Learned(T.Ensemble(networks, scales), bounds)
end

"Errors by how far ahead, on bold drives and on guarded ones."
function accuracy(learned)
    textbook = T.Textbook(TRUCK)
    function errors(make_driver, seed)
        roads, results = drives(seed, TRUCK, 300, make_driver)
        checks = T.random_checks(Xoshiro(6), roads, results)
        network = [abs.(first(r)) for r in T.look_back(learned.ensemble, checks)]
        formula = map(checks) do check
            (; recording, spots, transfer) = check.drive
            last = check.first + T.HORIZON - 1
            pushes = recording.commands[2:2, check.first:last]'
            seen = recording.states[:, check.first]
            expected = T.expect(textbook, check.road, spots[check.first], seen, pushes, 0.0)
            abs.(vec(expected) .- abs.(transfer[(check.first + 1):(last + 1)]))
        end
        average(all) = vec(mean(reduce(hcat, all); dims=2))
        return (; network=average(network), textbook=average(formula))
    end
    save("accuracy", (;
        seconds=T.STEP .* (1:T.HORIZON),
        bold=errors(bold, "bold"),
        guarded=errors(guarded(learned; factor=learned.bounds.factor), "guarded"),
        band=learned.bounds.factor .* learned.bounds.usual_miss,
    ))
end

"How often the bounds hold on new roads, for different promises."
function promises(learned)
    (; ensemble, bounds) = learned
    calibration = drives("promise", TRUCK, 1600, guarded(learned; factor=bounds.factor))
    fresh = drives("fresh", TRUCK, 600, guarded(learned; factor=bounds.factor))
    old = T.look_back(ensemble, T.random_checks(Xoshiro(7), calibration...))
    new = T.random_checks(Xoshiro(8), fresh...)
    wanted = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
    held = [T.coverage(ensemble, T.bounds_from(old; probability=p), new)[1] for p in wanted]
    used, single = T.coverage(ensemble, bounds, new)
    reckless = T.random_checks(Xoshiro(9), drives("reckless", TRUCK, 400, bold)...)
    save("promises", (;
        wanted, held, used, single, checks=length(new),
        reckless=T.coverage(ensemble, bounds, reckless)[1],
    ))
end

function summary_of(results)
    over(drive) = mean(abs.(drive.transfer) .> T.LIMIT)
    return (;
        roads=length(results),
        tipped=mean(d.tipped for d in results),
        lifted=mean(maximum(abs.(d.transfer)) >= 1 for d in results),
        over_limit=mean(over(d) > 0 for d in results),
        time_over=mean(over.(results)),
        speed=mean(d.spots[end].along / T.duration(d) for d in results),
        aside=mean(maximum(abs(s.aside) for s in d.spots) for d in results if !d.tipped),
    )
end

function guards(learned)
    textbook = T.Textbook(TRUCK)
    factor = learned.bounds.factor
    kinds = [
        "textbook" => guarded(textbook),
        "blind" => guarded(learned),
        "bounds" => guarded(learned; factor),
        "learning" => guarded(learned; factor, learning=0.1),
    ]
    rows = map(kinds) do (name, make_driver)
        _, results = drives("guards", TRUCK, 200, make_driver)
        println(name, " ", summary_of(results))
        (; name, summary_of(results)...)
    end
    save("guards", rows)
end

"The same guards when the load is higher than in all the recordings."
function higher_loads(learned)
    factor = learned.bounds.factor
    heights = [2.05, 2.15, 2.25, 2.35, 2.45]
    rows = map(heights) do trailer_height
        truck = T.Truck(; trailer_height)
        results(learning) =
            summary_of(drives("loads", truck, 100, guarded(learned; factor, learning))[2])
        row = (; height=trailer_height, fixed=results(0.0), learning=results(0.1))
        println(row)
        row
    end
    save("loads", rows)
end

"Average miss of the load transfer over whole windows, with the commands that were given."
function window_error(network, scales, windows)
    states = windows.states[:, :, 1]
    transfer = zeros(size(states, 2))
    scratch = T.Scratch(network, size(states, 2))
    return mean(axes(windows.commands, 3)) do step
        T.predict!(states, transfer, scratch, network, scales, windows.commands[:, :, step])
        mean(abs.(transfer .- windows.transfer[:, step + 1]))
    end
end

"What less driving data does to the errors, with shorter lessons."
function less_data()
    lessons = [T.Lesson(l.batches ÷ 2, l.rate, l.rollout) for l in T.LESSONS]
    fresh = filter(r -> T.steps(r) > T.HORIZON, T.record_drives("less", TRUCK, 200))
    windows = T.random_windows(Xoshiro(10), fresh, T.HORIZON, 1000)
    rows = map([15, 50, 150, 500]) do count
        recordings = T.record_drives(1, TRUCK, count)
        ensemble = T.train_ensemble(6, recordings; members=2, lessons)
        error = mean(network -> window_error(network, ensemble.scales, windows), ensemble.networks)
        row = (; drives=count, hours=sum(T.steps, recordings) * T.STEP / 3600, error)
        println(row)
        row
    end
    save("less_data", rows)
end

"One road, driven by the guard with and without its bounds."
function one_road(learned)
    road = T.random_road(Xoshiro(21), 700)
    trace(factor) = T.drive(Xoshiro(22), TRUCK, road, guarded(learned; factor)(road))
    row(drive) = (;
        along=[s.along for s in drive.spots],
        transfer=abs.(drive.transfer),
        speed=drive.recording.states[T.SPEED, :],
    )
    save("one_road", (;
        curvature=road.curvature, blind=row(trace(0.0)), bounds=row(trace(learned.bounds.factor)),
    ))
end

"Seconds for one decision, and for the same look ahead with the exact equations."
function timing(learned)
    road = T.random_road(Xoshiro(1))
    guard = T.Guard(learned, road; factor=learned.bounds.factor)
    seen = T.standing_start(15.0)[1:T.SEEN]
    spot = T.Spot(200.0, 0.0, 0.0)
    exact() =
        for push in T.PEDALS
            state = T.standing_start(15.0)
            for _ in 1:T.HORIZON
                state, _ = T.drive_on(TRUCK, state, 0.01, push / 10)
            end
        end
    seconds(work, count) = (work(); @elapsed(for _ in 1:count; work(); end) / count)
    save("timing", (; decision=seconds(() -> guard(seen, spot, 0.0), 300), exact=seconds(exact, 30)))
end

camel(name) = replace(string(name), r"_(\w)" => s -> uppercase(s[2:2]))
parameters_of(truck) = (; (Symbol(camel(name)) => getfield(truck, name) for name in fieldnames(T.Truck))...)

"What the web page needs: the truck, two roads, and numbers to check its JavaScript against."
function page_data(learned)
    factor = learned.bounds.factor
    road = T.random_road(Xoshiro(109), 760)
    drive = T.drive(Xoshiro(34), TRUCK, road, guarded(learned; factor)(road); speed=12.0)
    curves = T.Road(0.6 .* T.random_road(Xoshiro(36), 420).curvature)
    state, spot = T.standing_start(15.0), T.Spot(0.0, 0.0, 0.0)
    shown = [[0.0; 0.0; 0.0; state[[T.FOLD, T.ROLL, T.TRACTOR_ROLL, T.STEER]]]]
    while spot.along < T.road_length(curves) - 45
        steer = T.steer_along(curves, spot, state[T.SPEED])
        next, _ = T.drive_on(TRUCK, state, steer, 0.8 * (15 - state[T.SPEED]))
        middle(place) = 0.5 * (state[place] + next[place])
        spot = T.move(curves, spot, middle(T.SPEED), middle(T.SIDE_SPEED), middle(T.YAW_RATE))
        state = next
        push!(shown, [spot.along; spot.aside; spot.heading;
                      state[[T.FOLD, T.ROLL, T.TRACTOR_ROLL, T.STEER]]])
    end

    # A moment in the first bend, for the check.
    place = findfirst(>(0.45), abs.(drive.transfer))
    seen, at = drive.recording.states[:, place], drive.spots[place]
    outlook = T.foresee(learned.ensemble, road, at, seen, fill(-0.9, T.HORIZON, 1))
    start = T.standing_start(18.0)
    turned, transfer = start, 0.0
    for _ in 1:30
        turned, transfer = T.drive_on(TRUCK, turned, 0.03, -0.5)
    end
    save("page", (;
        truck=parameters_of(TRUCK),
        higher_load=2.35,
        share_per_g=T.Textbook(TRUCK).share_per_g,
        road=road.curvature,
        opening=(; step=T.STEP, curvature=curves.curvature, rows=shown),
        check=(;
            seen, spot=[at.along, at.aside, at.heading],
            transfer=vec(outlook.transfer), spread=vec(outlook.spread),
            pedal=T.choose_push(T.Guard(learned, road; factor), seen, at),
            textbook_pedal=T.choose_push(T.Guard(T.Textbook(TRUCK), road), seen, at),
            state=turned, state_transfer=transfer,
        ),
    ))
end

const STUDIES = (; accuracy, promises, guards, higher_loads, one_road, timing, page_data)

mkpath("results")
wanted = isempty(ARGS) ? ["learn", "less_data", string.(keys(STUDIES))...] : ARGS
"learn" in wanted && learn()
"less_data" in wanted && less_data()
for (name, study) in pairs(STUDIES)
    string(name) in wanted || continue
    println("study $name took $(round(Int, @elapsed study(load_learned()))) s")
end
