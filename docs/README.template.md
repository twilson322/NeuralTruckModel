# Neural Truck Model

A neural network in Julia that learns how a loaded tractor and semitrailer leans in bends, bounds that say how wrong it can be, and a guard that picks a safe speed with both. The network, its training and the calibration are written from scratch, with only Julia's standard library.

The project is built in three parts:

1. **The network**: an ensemble of five small networks, trained through up to 30 steps in a row on {hours} hours of simulated driving with sensor noise.
2. **The bounds**: split conformal prediction, scaled by the ensemble's disagreement, which holds a whole 5 s forecast with 95% probability. Adaptive conformal inference adjusts the bounds while driving.
3. **The guard**: predictive control of the pedals, ten times a second. It takes the fastest pedal position for which the forecast plus bounds stays under a load transfer of 0.8 and braking stays possible.

Project page, with the network running live: {siteUrl}

## Results

- On {roads} random roads the guard with bounds exceeded the limit on {overBounds}. Without the bounds it did on {overBlind}, and with the textbook formula on {overTextbook}. The average speed was {speedBounds}, {speedBlind} and {speedTextbook} m/s.
- The 95% bounds hold {held} of {checks} forecasts on new roads driven by the guard, and {reckless} on reckless drives with unpredictable steering, for which they were not made.
- Two seconds ahead the load transfer is off by {networkMiss} percentage points on average, and by {formulaMiss} with the textbook formula.
- With the load's center {higherBy} cm higher than in training, the guard exceeds the limit on {highFixed} of the roads with fixed bounds and on {highLearning} with bounds that adjust.
- One decision takes {decision} ms.

## Limits

- The truck is simulated, with typical numbers that belong to no single maker. No measured truck was used.
- The bounds hold for new drives of the kind they were calibrated on. They say nothing certain about other trucks, loads or drivers.
- Bounds that adjust need misses to learn from, so they reduce violations with an unknown load and do not prevent them.
- The guard knows the road ahead, the road is flat and dry, and the load does not move.

## Running It

It needs Julia and no packages. It was tested with Julia 1.13.

```
julia -t auto --project=. -e 'using Pkg; Pkg.test()'
julia -t auto --project=. scripts/run_study.jl           # training and every study, about 90 minutes
julia -t auto --project=. scripts/run_study.jl guards    # one study, with the saved network
```

Then `python3 tools/export_web_data.py <site page folder> <site projects.json>` writes the page's data and this README from `results/`.

## Layout

- `src/truck.jl`: the simulated truck, with 14 states
- `src/road.jl`: random roads and the steering
- `src/network.jl`, `src/training.jl`: the network, its slopes and its training
- `src/driving.jl`: drives and what the sensors record
- `src/bounds.jl`: looking ahead, and calibrating the bounds
- `src/guard.jl`: the guard and the textbook formula
- `scripts/run_study.jl`: training and the studies
- `test`: {testCount} automated tests
- `tools`: the page's data export

## References

- Lei, G'Sell, Rinaldo, Tibshirani and Wasserman (2018), Distribution-free predictive inference for regression, Journal of the American Statistical Association
- Gibbs and Candès (2021), Adaptive conformal inference under distribution shift, NeurIPS
- Lakshminarayanan, Pritzel and Blundell (2017), Simple and scalable predictive uncertainty estimation using deep ensembles, NeurIPS
- Kingma and Ba (2015), Adam: A method for stochastic optimization, ICLR
