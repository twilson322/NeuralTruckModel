# Trains the learned truck and runs the experiments behind the results.
#
#     julia -t auto --project=. scripts/run_study.jl            everything, about 2 hours
#     julia -t auto --project=. scripts/run_study.jl guards     one study, with the saved network

using LinearAlgebra, NeuralTruck, Random, Serialization, Statistics

const T = NeuralTruck
const AVERAGE = T.Load(22_500.0, 2.1)
const SAVED = joinpath("results", "learned.jls")
BLAS.set_num_threads(1) # the threads work on different drives instead

include("json.jl")

"Random roads and loads, and one drive on each. `make_driver` gets both."
function drives(seed, count, make_driver; load=nothing, most_seconds=200.0)
    roads = [T.random_road(Xoshiro(hash((seed, k)))) for k in 1:count]
    loads = [something(load, T.random_load(Xoshiro(hash((seed, k, "load"))))) for k in 1:count]
    results = T.in_parallel(1:count) do k
        truck = T.loaded(T.Truck(), loads[k])
        rng = Xoshiro(hash((seed, k, "sensors")))
        T.drive(rng, truck, roads[k], make_driver(roads[k], loads[k]); most_seconds)
    end
    return roads, T.Drive[results...]
end

bold(road, load) = T.bold_driver(Xoshiro(hash(road.curvature)), road, load)

# Every guard knows the mass of its load from the scales. They differ in what they take its height
# to be, and in whether they reckon with the misses of the network.
finds_out(foresight; factor=0.0) = (road, load) -> T.Guard(foresight, road, load.mass; factor)
assumes(foresight, height; factor=0.0) =
    (road, load) -> T.Guard(foresight, road, load.mass; fixed=T.Load(load.mass, height), factor)
is_told(foresight; factor=0.0) =
    (road, load) -> T.Guard(foresight, road, load.mass; fixed=load, factor)

"Trains the network, then measures its errors on drives by a guard that trusts it."
function learn()
    recordings = T.record_drives(1, 1500)
    println("recorded $(sum(T.steps, recordings)) steps")
    ensemble = T.train_ensemble(5, recordings)
    first_guess = T.Learned(ensemble, T.Bounds(fill(0.05, T.HORIZON), 0.0))
    roads, results = drives("calibration", 400, finds_out(first_guess))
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
    textbook = T.Textbook(T.loaded(T.Truck(), AVERAGE))
    function errors(make_driver, seed)
        roads, results = drives(seed, 300, make_driver)
        checks = T.random_checks(Xoshiro(6), roads, results)
        network = [abs.(first(r)) for r in T.look_back(learned.ensemble, checks)]
        formula = map(checks) do check
            (; recording, spots, transfer) = check.drive
            last = check.first + T.HORIZON - 1
            pushes = recording.commands[2:2, check.first:last]'
            seen = recording.states[:, check.first]
            expected =
                T.expect(textbook, check.road, spots[check.first], seen, pushes, AVERAGE, 0.0)
            abs.(vec(expected) .- abs.(transfer[(check.first + 1):(last + 1)]))
        end
        average(all) = vec(mean(reduce(hcat, all); dims=2))
        return (; network=average(network), textbook=average(formula))
    end
    save("accuracy", (;
        seconds=T.STEP .* (1:T.HORIZON),
        bold=errors(bold, "bold"),
        guarded=errors(finds_out(learned; factor=learned.bounds.factor), "guarded"),
        band=learned.bounds.factor .* learned.bounds.usual_miss,
    ))
end

"How often the bounds hold on new roads, for different promises."
function promises(learned)
    (; ensemble, bounds) = learned
    guard = finds_out(learned; factor=bounds.factor)
    # Only one moment of every drive counts, so half a minute of each is enough.
    calibration = drives("promise", 1600, guard; most_seconds=30.0)
    fresh = drives("fresh", 600, guard; most_seconds=30.0)
    old = T.look_back(ensemble, T.random_checks(Xoshiro(7), calibration...))
    new = T.random_checks(Xoshiro(8), fresh...)
    wanted = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
    held = [T.coverage(ensemble, T.bounds_from(old; probability=p), new)[1] for p in wanted]
    # The guard's own bounds were made from whole drives, so they are tested on whole drives.
    whole = T.random_checks(Xoshiro(11), drives("whole", 400, guard)...)
    used, single = T.coverage(ensemble, bounds, whole)
    reckless = T.random_checks(Xoshiro(9), drives("reckless", 400, bold; most_seconds=30.0)...)
    save("promises", (;
        wanted, held, used, single, checks=length(new), whole=length(whole),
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
    textbook = T.Textbook(T.loaded(T.Truck(), AVERAGE))
    factor = learned.bounds.factor
    kinds = [
        "textbook" => assumes(textbook, AVERAGE.height),
        "average" => assumes(learned, AVERAGE.height; factor),
        "blind" => finds_out(learned),
        "bounds" => finds_out(learned; factor),
        "told" => is_told(learned; factor),
    ]
    rows = map(kinds) do (name, make_driver)
        row = (; name, summary_of(drives("guards", 200, make_driver)[2])...)
        println(row)
        row
    end
    save("guards", rows)
end

"Heavy loads of every height, the last ones higher than any that the network has learned from."
function loads(learned)
    factor = learned.bounds.factor
    rows = map([1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8]) do height
        load = T.Load(last(T.LOAD_MASSES), height)
        results(make_driver) = summary_of(drives("loads", 40, make_driver; load)[2])
        row = (;
            height,
            average=results(assumes(learned, AVERAGE.height; factor)),
            finds_out=results(finds_out(learned; factor)),
        )
        println(row)
        row
    end
    save("loads", rows)
end

"What the guard thinks about the height of a load while it drives, and how often it is right."
function beliefs(learned)
    factor = learned.bounds.factor
    planned(drive) = drive.recording.commands[4, :] .* 0.3 .+ 2.1 # undoes `load_inputs`
    rows = map([1.7, 2.1, 2.5]) do height
        load = T.Load(26_000.0, height)
        _, results = drives("belief", 1, finds_out(learned; factor); load)
        (; height, planned=planned(results[1]))
    end
    loads = [T.random_load(Xoshiro(hash(("guards", k, "load")))) for k in 1:200]
    _, results = drives("guards", 200, finds_out(learned; factor))
    after(seconds) = [
        planned(drive)[min(end, round(Int, seconds / T.STEP))] - load.height for
        (drive, load) in zip(results, loads)
    ]
    settled = after(20.0)
    save("beliefs", (;
        step=T.STEP, rows,
        above=mean(>(-0.02), settled), # a centimeter or two does not matter
        room=mean(settled),
        start=mean(after(0.1)),
    ))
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
    fresh = filter(r -> T.steps(r) > T.HORIZON, T.record_drives("less", 200))
    windows = T.random_windows(Xoshiro(10), fresh, T.HORIZON, 1000)
    rows = map([15, 50, 150, 500]) do count
        recordings = T.record_drives(1, count)
        ensemble = T.train_ensemble(6, recordings; members=2, lessons)
        error = mean(network -> window_error(network, ensemble.scales, windows), ensemble.networks)
        row = (; drives=count, hours=sum(T.steps, recordings) * T.STEP / 3600, error)
        println(row)
        row
    end
    save("less_data", rows)
end

"Seconds for one decision, and for the same look ahead with the exact equations."
function timing(learned)
    road = T.random_road(Xoshiro(1))
    guard = T.Guard(learned, road, AVERAGE.mass; factor=learned.bounds.factor)
    seen = T.standing_start(15.0)[1:T.SEEN]
    spot = T.Spot(200.0, 0.0, 0.0)
    exact() =
        for push in T.PEDALS
            state = T.standing_start(15.0)
            for _ in 1:T.HORIZON
                state, _ = T.drive_on(T.Truck(), state, 0.01, push / 10)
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
    load = T.Load(26_000.0, 2.3)
    truck = T.loaded(T.Truck(), load)
    road = T.random_road(Xoshiro(109), 760)
    guard = T.Guard(learned, road, load.mass; factor)
    drive = T.drive(Xoshiro(34), truck, road, guard; speed=12.0)

    # A moment in the first bend, for the check.
    place = findfirst(>(0.45), abs.(drive.transfer))
    seen, at = drive.recording.states[:, place], drive.spots[place]
    outlook = T.foresee(learned.ensemble, road, at, seen, fill(-0.9, T.HORIZON, 1), T.load_inputs(load))
    pedal(foresight, factor) =
        T.choose_push(T.Guard(foresight, road, load.mass; factor), seen, at, load)
    turned, transfer = T.standing_start(18.0), 0.0
    for _ in 1:30
        turned, transfer = T.drive_on(truck, turned, 0.03, -0.5)
    end
    count = 60
    save("page", (;
        truck=parameters_of(T.Truck()),
        load=(;
            masses=collect(T.LOAD_MASSES),
            heights=collect(T.LOAD_HEIGHTS),
            average=(; AVERAGE.mass, AVERAGE.height),
            shown=(; load.mass, load.height),
        ),
        share_per_g=T.Textbook(T.loaded(T.Truck(), AVERAGE)).share_per_g,
        road=road.curvature,
        opening=opening_drive(),
        check=(;
            seen, spot=[at.along, at.aside, at.heading],
            transfer=vec(outlook.transfer), spread=vec(outlook.spread),
            pedal=pedal(learned, factor),
            textbook_pedal=pedal(T.Textbook(T.loaded(T.Truck(), AVERAGE)), 0.0),
            state=turned, state_transfer=transfer,
            drive=(;
                spots=[[s.along, s.aside, s.heading] for s in drive.spots[1:count]],
                states=[drive.recording.states[:, k] for k in 1:count],
                transfer=drive.recording.transfer[1:count],
                pedals=drive.recording.commands[2, 1:count],
                heights=drive.recording.commands[4, 1:count] .* 0.3 .+ 2.1,
            ),
        ),
    ))
end

"A calm drive along gentle bends, for the page's first picture."
function opening_drive()
    curves = T.Road(0.6 .* T.random_road(Xoshiro(36), 420).curvature)
    truck = T.loaded(T.Truck(), AVERAGE)
    state, spot = T.standing_start(15.0), T.Spot(0.0, 0.0, 0.0)
    shown = [[0.0; 0.0; 0.0; state[[T.FOLD, T.ROLL, T.TRACTOR_ROLL, T.STEER]]]]
    while spot.along < T.road_length(curves) - 45
        steer = T.steer_along(curves, spot, state[T.SPEED])
        next, _ = T.drive_on(truck, state, steer, 0.8 * (15 - state[T.SPEED]))
        middle(place) = 0.5 * (state[place] + next[place])
        spot = T.move(curves, spot, middle(T.SPEED), middle(T.SIDE_SPEED), middle(T.YAW_RATE))
        state = next
        push!(shown, [spot.along; spot.aside; spot.heading;
                      state[[T.FOLD, T.ROLL, T.TRACTOR_ROLL, T.STEER]]])
    end
    return (; step=T.STEP, curvature=curves.curvature, rows=shown)
end

const STUDIES = (; accuracy, promises, guards, loads, beliefs, timing, page_data)

mkpath("results")
wanted = isempty(ARGS) ? ["learn", "less_data", string.(keys(STUDIES))...] : ARGS
"learn" in wanted && learn()
"less_data" in wanted && less_data()
for (name, study) in pairs(STUDIES)
    string(name) in wanted || continue
    println("study $name took $(round(Int, @elapsed study(load_learned()))) s")
end
