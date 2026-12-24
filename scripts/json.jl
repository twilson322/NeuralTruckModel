# Writes and reads study results as JSON, as far as this project needs it.

round_off(value::AbstractFloat) = isfinite(value) ? round(value; sigdigits=6) : error("not a number")

json(value::Bool) = string(value)
json(value::Integer) = string(value)
json(value::AbstractFloat) = string(Float64(round_off(value)))
json(value::AbstractString) = '"' * value * '"'
json(value::AbstractVector) = "[" * join(json.(value), ",") * "]"
json(value::AbstractMatrix) = json([collect(row) for row in eachrow(value)])
json(value::NamedTuple) =
    "{" * join(("\"$name\":" * json(value[name]) for name in keys(value)), ",") * "}"

save(name, value) = write(joinpath("results", "$name.json"), json(value) * "\n")
