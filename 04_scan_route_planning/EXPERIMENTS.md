# Route planning experiments

I began by selecting each new stop from the observation history. Planning several stops together made it possible to account for how much their scan footprints overlapped and how much the route turned back on itself.

| File date | Experiment | Question |
| --- | --- | --- |
| December 2023 | [Frontier search](early_route_trials/) | How does a route change when each candidate is weighted by the number of unseen cells within reach? |
| July 2024 | [Graph ordering](early_route_trials/graph_order_20240705.py) | Can a minimum spanning tree provide a circuit through the candidate stops? Ordinary trees have odd-degree endpoints, so the circuit step fails. |
| September 2024 | [Observation state](experiments/observation_state_20240914.py) | Which counts and event times should a cell retain, and when should a recent visit expire? |
| September 2024 | [Early selector](experiments/candidate_selection_20240916.py) and [revised selector](experiments/candidate_selection_20240930.py) | How do distance and detection frequency change the next stop? What happens if one visit marks an entire neighborhood? |
| September 2025 | [Planner refactor](experiments/path_planner_refactor.py) | How should geometry and path search be separated? The A* search function remains a placeholder returning an empty list. |
| November 2025 | [Eligibility masks](experiments/roadmap_mask_trials_20251107.py) | Which cells pass a count threshold, and which should drop out after repeated empty scans? |
| November 2025 | [Ring steps](experiments/ring_step_path_trial_20251107.py) and [two-stage routes](experiments/two_stage_route_v3_20251107.py) | How do the search radius and local window affect backtracking before the planner expands across the map? |
| November 2025 | [Candidate sampling](experiments/sampling_trials_20251107.py) and [grid fallback](experiments/grid_sampler_versions_202511.py) | Can quadrant or radial sampling maintain spacing? How can isolated eligible cells survive a neighborhood threshold? |
| November 2025 | [Greedy ordering](experiments/greedy_order_versions_20251110.py) and [direction correction](experiments/obstacle_direction_trial_20251107.py) | What changes when nearby stops are suppressed, or when endpoint selection weighs distance and turning angle together? |

The [November edit comparison](experiments/selected_changes.patch) shows the sparse-grid fallback and the change in greedy ordering.

## Small numerical cases

Run `python -m experiments.check_trials` from this directory to exercise the selectors and planners on synthetic grids.

- The September 14 travel-time update averages each observation with the previous estimate. Durations of 10, 20 and 50 give 32.5.
- The September 16 selector rejects negative centered coordinates. The September 30 version can search from those coordinates.
- The earlier sampler returns an empty array when only one cell in a block is eligible. With a zero threshold, the later sampler returns that cell.
- The KD-tree orderer expects a list of neighbors. A singleton query returns a scalar and fails. The direct-distance version handles the one-point case.
- The two-stage planner computes visited coverage before thinning its final list. The direction correction checks candidate endpoints and can still connect them across an excluded area.

The observation and sampling trials use centered coordinates. The two-stage and direction-correction examples use zero-based coordinates and the same synthetic reachability mask for both categories.
