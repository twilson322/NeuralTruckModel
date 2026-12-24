# Neural Truck Model

A neural network in Julia that learns how a loaded tractor and semitrailer leans in bends, bounds that say how wrong it can be, and a guard that finds out how high its load is and picks a safe speed. The network, its training and the calibration are written from scratch, with only Julia's standard library.

The project is built in three parts:

1. **The network**: an ensemble of five small networks, trained through up to 30 steps in a row on {hours} hours of simulated driving with loads of all heights and sensor noise.
2. **The bounds**: split conformal prediction, scaled by the ensemble's disagreement, which holds a whole 5 s forecast with 95% probability.
3. **The guard**: predictive control of the pedals, ten times a second. It takes the fastest pedal position for which the forecast plus bounds stays under a load transfer of 0.8 and braking stays possible. Bayesian updates of the load's height, from how the truck leans, start with the highest load it could have.

Project page, with the network running live: {siteUrl}

## Results

- On {roads} random roads with random loads, the guard exceeded the limit on {overBounds}. When it took every load to be of average height it did on {overAverage}, without the bounds on {overBlind}, and with the textbook formula on {overTextbook}, where {tippedTextbook} of the trucks tipped over.
- The guard is {speedCost} than one that is told the height of the load.
- After 20 s it plans for {beliefRoom} cm more than the load has on average, and for enough on {beliefAbove} of the roads.
- With heavy loads up to {beyond} m high, which is higher than any in training, it stayed under the limit on every road. A guard that assumes the average height fails from {averageFails} m on.
- The 95% bounds hold {held} of {whole} forecasts on new roads driven by the guard, and {reckless} on reckless drives with unpredictable steering, for which they were not made.
- Two seconds ahead the load transfer is off by {networkMiss} percentage points on average, and by {formulaMiss} with the textbook formula.
- One decision takes {decision} ms.

## Limits

- The truck is simulated, with typical numbers that belong to no single maker. No measured truck was used.
- The bounds hold for new drives of the kind they were calibrated on. They say nothing certain about other trucks, loads or drivers.
- The guard knows the road ahead and the weight of its load, the road is flat and dry, and the load does not move.

## Running It

It needs Julia and no packages. Only the tests use one, SciML's Tsit5 solver, to check the truck's own. It was tested with Julia 1.13.

```
julia -t auto --project=. -e 'using Pkg; Pkg.test()'
julia -t auto --project=. scripts/run_study.jl           # training and every study, about 2 hours
julia -t auto --project=. scripts/run_study.jl guards    # one study, with the saved network
```

Then `python3 tools/export_web_data.py <site page folder> <site projects.json>` writes the page's data and this README from `results/`.

## Layout

- `src/truck.jl`: the simulated truck, with 14 states
- `src/road.jl`: random roads and the steering
- `src/load.jl`: loads, and what the guard believes about one
- `src/network.jl`, `src/training.jl`: the network, its slopes and its training
- `src/driving.jl`: drives and what the sensors record
- `src/bounds.jl`: looking ahead, and calibrating the bounds
- `src/guard.jl`: the guard and the textbook formula
- `scripts/run_study.jl`: training and the studies
- `test`: {testCount} automated tests
- `tools`: the page's data export

## References

- Lei, G'Sell, Rinaldo, Tibshirani and Wasserman (2018), Distribution-free predictive inference for regression, Journal of the American Statistical Association
- Lakshminarayanan, Pritzel and Blundell (2017), Simple and scalable predictive uncertainty estimation using deep ensembles, NeurIPS
- Kingma and Ba (2015), Adam: A method for stochastic optimization, ICLR
