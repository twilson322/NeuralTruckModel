# Neural Truck Model

A neural network in Julia that learns how a loaded tractor and semitrailer leans in bends, bounds that say how wrong it can be, and a guard that picks a safe speed with both. The network, its training and the calibration are written from scratch, with only Julia's standard library.

The project is built in three parts:

1. **The network**: an ensemble of five small networks, trained through up to 30 steps in a row on 17 hours of simulated driving with sensor noise.
2. **The bounds**: split conformal prediction, scaled by the ensemble's disagreement, which holds a whole 5 s forecast with 95% probability. Adaptive conformal inference adjusts the bounds while driving.
3. **The guard**: predictive control of the pedals, ten times a second. It takes the fastest pedal position for which the forecast plus bounds stays under a load transfer of 0.8 and braking stays possible.

Project page, with the network running live: https://whoistristanwilson.com/neural-truck-model/

## Results

- On 200 random roads the guard with bounds exceeded the limit on 0%. Without the bounds it did on 98%, and with the textbook formula on 99%. The average speed was 20.6, 20.7 and 21.6 m/s.
- The 95% bounds hold 99% of 600 forecasts on new roads driven by the guard, and 6% on reckless drives with unpredictable steering, for which they were not made.
- Two seconds ahead the load transfer is off by 1.1 percentage points on average, and by 8.1 with the textbook formula.
- With the load's center 30 cm higher than in training, the guard exceeds the limit on 100% of the roads with fixed bounds and on 28% with bounds that adjust.
- One decision takes 1.8 ms.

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
- `test`: 23 automated tests
- `tools`: the page's data export

## References

- Lei, G'Sell, Rinaldo, Tibshirani and Wasserman (2018), Distribution-free predictive inference for regression, Journal of the American Statistical Association
- Gibbs and Candès (2021), Adaptive conformal inference under distribution shift, NeurIPS
- Lakshminarayanan, Pritzel and Blundell (2017), Simple and scalable predictive uncertainty estimation using deep ensembles, NeurIPS
- Kingma and Ba (2015), Adam: A method for stochastic optimization, ICLR
