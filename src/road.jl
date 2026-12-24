# A winding road, and where the truck is on it.

"Curvature in 1/m, one value for every meter. Positive bends go left."
struct Road
    curvature::Vector{Float64}
end

road_length(road::Road) = length(road.curvature) - 1

function curvature_at(road::Road, place)
    place = clamp(place, 0.0, road_length(road) - 1e-9)
    before = floor(Int, place)
    share = place - before
    return (1 - share) * road.curvature[before + 1] + share * road.curvature[before + 2]
end

"A bend that turns by `angle` rad and gets tighter and wider over `ramp` meters."
function bend(radius, angle, ramp)
    steady = max(0.0, abs(angle) * radius - ramp)
    rise = range(0, 1; length=round(Int, ramp) + 1)
    shape = [rise; ones(round(Int, steady)); reverse(rise)]
    return sign(angle) / radius .* shape
end

"Bends of random radius and angle with straights between them."
function random_road(rng, meters=1500)
    between(low, high) = low + (high - low) * rand(rng)
    curvature = zeros(60)
    side = rand(rng, (-1, 1))
    while length(curvature) < meters
        radius = exp(between(log(45), log(300)))
        append!(curvature, bend(radius, side * deg2rad(between(25, 120)), between(20, 45)))
        append!(curvature, zeros(round(Int, between(5, 110))))
        side = rand(rng) < 0.7 ? -side : side
    end
    return Road(curvature[1:meters])
end

"Place along the road in m, m to the left of its middle, and heading in rad relative to it."
struct Spot
    along::Float64
    aside::Float64
    heading::Float64
end

"Moves along the road for one step. The speeds are averages over the step."
function move(road::Road, spot::Spot, speed, side_speed, yaw_rate)
    sine, cosine = sincos(spot.heading)
    curvature = curvature_at(road, spot.along)
    progress = (speed * cosine - side_speed * sine) / (1 - curvature * spot.aside)
    return Spot(
        spot.along + STEP * progress,
        spot.aside + STEP * (speed * sine + side_speed * cosine),
        spot.heading + STEP * (yaw_rate - curvature * progress),
    )
end

"The steering of a driver who looks ahead and corrects what is off."
function steer_along(road::Road, spot::Spot, speed)
    wheelbase, drift = 3.9, 0.004 # m, and more steering at speed because the tires slide
    lead = curvature_at(road, spot.along + 0.25 * speed) * (wheelbase + drift * speed^2)
    correction = -0.9 * spot.heading - 1.4 * spot.aside / max(speed, 5.0)
    return clamp(lead + correction, -0.45, 0.45)
end
