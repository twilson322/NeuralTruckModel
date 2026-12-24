# The truck that stands in for the measured one: a tractor and semitrailer that can slide, fold and
# tip over. Everything else in this project only sees what sensors would see of it.

const GRAVITY = 9.81

Base.@kwdef struct Truck
    tractor_mass::Float64 = 8_500.0          # kg
    trailer_mass::Float64 = 27_000.0
    tractor_inertia::Float64 = 28_000.0      # kg m2, about the vertical axis
    trailer_inertia::Float64 = 270_000.0
    front_arm::Float64 = 1.6                 # m from the tractor's center to the front axle
    drive_arm::Float64 = 2.3                 # m back to the drive axles
    hitch_arm::Float64 = 2.0                 # m back to the hitch
    trailer_arm::Float64 = 5.6               # m from the hitch to the trailer's center
    trailer_axle_arm::Float64 = 9.0          # m from the hitch to the trailer's axles
    track::Float64 = 2.05                    # m between the outer tires, middle to middle
    tractor_height::Float64 = 1.0            # m of the center of mass
    trailer_height::Float64 = 2.05
    roll_center::Float64 = 0.7               # m
    tractor_roll_inertia::Float64 = 8_000.0  # kg m2
    trailer_roll_inertia::Float64 = 55_000.0
    tractor_roll_stiffness::Float64 = 0.9e6  # Nm/rad
    trailer_roll_stiffness::Float64 = 3.0e6
    hitch_roll_stiffness::Float64 = 1.2e6
    roll_damping::Float64 = 1.6e5            # Nms/rad, on both
    grip::Float64 = 0.75
    tire_stiffness::Float64 = 6.2            # per rad, share of the axle load
    tire_load_loss::Float64 = 0.12           # share of the grip that a lifted wheel costs
    tire_length::Float64 = 0.5               # m that a tire rolls to build up force
    steering_lag::Float64 = 0.12             # s
    pedal_lag::Float64 = 0.25                # s
    air_drag::Float64 = 6.0                  # N per (m/s)^2
end

"Loads on the front, drive and trailer axles in N."
function axle_loads(truck::Truck)
    on_hitch = truck.trailer_mass * GRAVITY * (1 - truck.trailer_arm / truck.trailer_axle_arm)
    on_trailer = truck.trailer_mass * GRAVITY - on_hitch
    wheelbase = truck.front_arm + truck.drive_arm
    on_front =
        (truck.tractor_mass * GRAVITY * truck.drive_arm +
         on_hitch * (truck.drive_arm - truck.hitch_arm)) / wheelbase
    on_drive = truck.tractor_mass * GRAVITY + on_hitch - on_front
    return (on_front, on_drive, on_trailer)
end

# Places in the truck's state.
const SPEED = 1           # m/s
const SIDE_SPEED = 2      # m/s, of the tractor's center
const YAW_RATE = 3        # rad/s
const FOLD = 4            # rad between tractor and trailer
const FOLD_RATE = 5
const ROLL = 6            # rad, of the trailer
const ROLL_RATE = 7
const STEER = 8           # rad at the front wheels
const PUSH = 9            # m/s2 from engine and brakes
const TRACTOR_ROLL = 10
const TRACTOR_ROLL_RATE = 11
const SLIPS = 12:14       # rad, of the front, drive and trailer tires
const TRUCK_STATES = 14
"The first states are the ones that sensors can see."
const SEEN = 9

const TruckState = Vector{Float64}

standing_start(speed) = [speed; zeros(TRUCK_STATES - 1)]

"Side force of an axle, as a share of its load."
function side_grip(truck::Truck, slip, transfer)
    most = truck.grip * (1 - truck.tire_load_loss * transfer^2)
    shape = 1.45
    return most * sin(shape * atan(truck.tire_stiffness * slip / (shape * most)))
end

struct Motion
    change::TruckState
    transfer::Float64
end

"""
How the state changes, and the load transfer: 0 when both sides carry the same, 1 or -1 when all
wheels of one side are in the air.
"""
function motion(truck::Truck, state, steer_command, push_command)
    speed, side_speed, yaw_rate = state[SPEED], state[SIDE_SPEED], state[YAW_RATE]
    fold, fold_rate = state[FOLD], state[FOLD_RATE]
    steer = state[STEER]
    sine, cosine = sincos(fold)
    trailer_rate = yaw_rate + fold_rate
    hitch, arm = truck.hitch_arm, truck.trailer_arm
    loads = axle_loads(truck)
    forward = max(speed, 3.0)

    # Slip angles that the tires will settle at, each in the frame of its own axle.
    axle_arm = truck.trailer_axle_arm
    trailer_forward = speed * cosine + (side_speed - hitch * yaw_rate) * sine
    trailer_side = -speed * sine + (side_speed - hitch * yaw_rate) * cosine - axle_arm * trailer_rate
    settled = (
        steer - atan(side_speed + truck.front_arm * yaw_rate, forward),
        -atan(side_speed - truck.drive_arm * yaw_rate, forward),
        -atan(trailer_side, max(trailer_forward, 3.0)),
    )
    transfer = clamp(roll_moment(truck, state) / wheel_moment(truck), -1.0, 1.0)
    side = ntuple(3) do axle
        loads[axle] * side_grip(truck, state[SLIPS[axle]], transfer)
    end

    mass = truck.tractor_mass + truck.trailer_mass
    drive = mass * state[PUSH] - truck.air_drag * speed^2
    # The forces and moments that work on: forward, sideways, yaw of both, fold of the trailer.
    trailer_moment = -axle_arm * side[3]
    pushes = [
        drive - side[1] * sin(steer) - side[3] * sine,
        side[1] * cos(steer) + side[2] + side[3] * cosine,
        truck.front_arm * side[1] * cos(steer) - truck.drive_arm * side[2] -
        hitch * side[3] * cosine + trailer_moment,
        trailer_moment,
    ]
    # How the trailer's center moves with each of the four.
    along = [1.0, 0.0, arm * sine, arm * sine]
    across = [0.0, 1.0, -hitch - arm * cosine, -arm * cosine]
    inertia = truck.trailer_mass * (along * along' + across * across')
    inertia[1, 1] += truck.tractor_mass
    inertia[2, 2] += truck.tractor_mass
    inertia[3, 3] += truck.tractor_inertia
    inertia[3:4, 3:4] .+= truck.trailer_inertia
    swing_along = hitch * yaw_rate^2 + arm * trailer_rate^2 * cosine
    swing_across = arm * trailer_rate^2 * sine
    pushes .-= truck.trailer_mass .* (along .* swing_along .+ across .* swing_across)
    accelerations = Symmetric(inertia) \ pushes

    tractor_side = accelerations[2]
    trailer_along = dot(along, accelerations) + swing_along
    trailer_across = dot(across, accelerations) + swing_across
    trailer_pull = trailer_across * cosine - trailer_along * sine

    change = zeros(TRUCK_STATES)
    change[SPEED] = accelerations[1] + side_speed * yaw_rate
    change[SIDE_SPEED] = accelerations[2] - speed * yaw_rate
    change[YAW_RATE] = accelerations[3]
    change[FOLD] = fold_rate
    change[FOLD_RATE] = accelerations[4]
    change[STEER] = (steer_command - steer) / truck.steering_lag
    change[PUSH] = (push_command - state[PUSH]) / truck.pedal_lag
    for axle in 1:3
        place = SLIPS[axle]
        change[place] = forward / truck.tire_length * (settled[axle] - state[place])
    end
    transfer = roll!(change, truck, state, tractor_side, trailer_pull)
    return Motion(change, transfer)
end

"Moment in Nm that the springs and dampers of both units take to the wheels."
roll_moment(truck::Truck, state) =
    truck.tractor_roll_stiffness * state[TRACTOR_ROLL] +
    truck.trailer_roll_stiffness * state[ROLL] +
    truck.roll_damping * (state[TRACTOR_ROLL_RATE] + state[ROLL_RATE])

"Moment in Nm at which all wheels of one side lift."
wheel_moment(truck::Truck) =
    (truck.tractor_mass + truck.trailer_mass) * GRAVITY * truck.track / 2

"Adds the roll of both units to the change, and gives the load transfer."
function roll!(change, truck::Truck, state, tractor_side, trailer_side)
    direct =
        truck.roll_center *
        (truck.tractor_mass * tractor_side + truck.trailer_mass * trailer_side)
    wanted = roll_moment(truck, state)
    most = wheel_moment(truck)
    held = clamp(wanted, -most - direct, most - direct)
    # Lifted wheels cannot hold the body any more, so it keeps only a share of its springs.
    share = abs(wanted) > 1.0 ? held / wanted : 1.0
    twist = truck.hitch_roll_stiffness * (state[ROLL] - state[TRACTOR_ROLL])
    units = (
        (TRACTOR_ROLL, TRACTOR_ROLL_RATE, truck.tractor_mass, truck.tractor_height,
         truck.tractor_roll_inertia, truck.tractor_roll_stiffness, tractor_side, twist),
        (ROLL, ROLL_RATE, truck.trailer_mass, truck.trailer_height,
         truck.trailer_roll_inertia, truck.trailer_roll_stiffness, trailer_side, -twist),
    )
    for (angle, rate, mass, height, inertia, stiffness, side, coupling) in units
        lever = height - truck.roll_center
        leaning = mass * lever * (side * cos(state[angle]) + GRAVITY * sin(state[angle]))
        springs = share * (stiffness * state[angle] + truck.roll_damping * state[rate])
        change[angle] = state[rate]
        change[rate] = (leaning - springs + coupling) / (inertia + mass * lever^2)
    end
    return clamp((wanted + direct) / most, -1.0, 1.0)
end

const TIPPED = 0.35 # rad of roll from which there is no way back

has_tipped(state) = abs(state[ROLL]) > TIPPED

const PLANT_STEP = 0.01 # s
"Time between two decisions, and between two steps of the network, in s."
const STEP = 0.1
const PLANT_STEPS = round(Int, STEP / PLANT_STEP)

"One step of the fourth-order Runge-Kutta method."
function plant_step(truck::Truck, state, steer_command, push_command)
    change(state) = motion(truck, state, steer_command, push_command).change
    h = PLANT_STEP
    first = change(state)
    second = change(state .+ 0.5h .* first)
    third = change(state .+ 0.5h .* second)
    fourth = change(state .+ h .* third)
    next = state .+ (h / 6) .* (first .+ 2 .* second .+ 2 .* third .+ fourth)
    next[SPEED] = max(next[SPEED], 0.5)
    return next
end

"Drives for one decision step. Gives the new state and the load transfer at its end."
function drive_on(truck::Truck, state, steer_command, push_command)
    for _ in 1:PLANT_STEPS
        state = plant_step(truck, state, steer_command, push_command)
    end
    return state, motion(truck, state, steer_command, push_command).transfer
end
