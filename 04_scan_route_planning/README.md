# Scan route planning

I used a history of grid observations to decide which cells were worth scanning again. I compared coarse-grid search, heading-constrained search and local-then-global sampling to see how much of the eligible region each route would cover.

## Run

Use Python 3.10 or later.

```shell
python -m pip install -r requirements.txt
python demo.py --method grid --seed 42 --output outputs
python demo.py --method heading --seed 42 --output outputs/heading
python demo.py --method coarse --seed 42 --output outputs/coarse
```

Each run writes a CSV of scan stops, a JSON summary and a route figure. In the synthetic example below, 47 stops cover 76.2% of the eligible cells within their scan footprints.

![Eligible cells, scan order and modeled coverage on the synthetic grid](examples/synthetic_route.png)

Route length includes the first leg from row 24, column 24 and ends at the final stop. Coverage counts eligible cells within the stop footprints. Lines in the figure show the order of visits. They can cross excluded cells. The coarse method can also select an excluded cell at the center of an otherwise eligible block. The summary counts these stops.

## Observation data

`record_scan(scanned, detected)` accepts two Boolean masks covering the same grid. It increments each scanned cell’s count and remembers which cells have ever yielded a detection. After more than `empty_scan_limit` unsuccessful scans, a cell drops out of the candidate set. Starting a new pass with `reset_pass()` clears recent visits and keeps the observation history. Coordinates passed to `MyMap` use zero-based `(x, y)`. Returned stops use `(row, column)`.

The [September 2024 observation experiment](experiments/observation_state_20240914.py) records counts, event times and travel times at each coordinate. The [later selector](experiments/candidate_selection_20240930.py) marks nearby cells as visited and searches for the next candidate.

## Route experiments

- The [early trials](early_route_trials/) choose the next stop along the frontier of the visited region or order stops using a graph.
- The heading-based planner expands its search when it cannot find a candidate near the current direction. The local/global planner samples both the nearby region and the rest of the map, then orders and thins the candidate list.
- For the 12-stop example on slide 6, nearest-first ordering travels about 39.1 grid units. An outward spiral over the same stops travels about 52.3. Both measurements include the initial leg from the origin.
- The [experiment guide](EXPERIMENTS.md) compares the sampling, ordering and smoothing rules. The [full map implementation](full_source/README.md) includes the observation arrays and the methods that use them.
