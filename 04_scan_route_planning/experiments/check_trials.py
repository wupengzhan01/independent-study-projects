"""Exercise the selection and ordering rules on synthetic grids."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import random

import numpy as np


def main():
    random.seed(42)
    np.random.seed(42)
    for path in Path(__file__).parent.glob('*.py'):
        if path.stem not in {'__init__', 'check_trials'}:
            importlib.import_module('experiments.' + path.stem)

    from .observation_state_20240914 import ObservationState
    from .candidate_selection_20240916 import CandidateSelection
    from .candidate_selection_20240930 import CandidateSelectionSept30
    from .roadmap_mask_trials_20251107 import RoadmapMaskTrials
    from .ring_step_path_trial_20251107 import RingStepTrial
    from .two_stage_route_v3_20251107 import TwoStageRouteTrial
    from .sampling_trials_20251107 import SamplingTrials
    from .grid_sampler_versions_202511 import SafeNeighborhoodSampler, SparseFallbackSampler
    from .greedy_order_versions_20251110 import KDTreeGreedyTrial, DenseSuppressionGreedyTrial
    from .obstacle_direction_trial_20251107 import ObstacleDirectionTrial
    from .path_planner_refactor import PathPlanner

    state = ObservationState(11, 11)
    state.mark_resource(0, 0)
    assert state.primary_map[5, 5] == 1
    state.record_time(0, 0, 1.0)
    for value in (10, 20, 50):
        state.record_walktime(0, 0, value)
    assert state.walktime_matrix[5, 5] == 32.5  # Recursive half-average, not sample mean.
    state.record_access_matrix_time(0, 0, 100)
    state.update_access_matrix_matrix(121)
    assert state.primary_access[5, 5] == 0

    first = CandidateSelection(11, 11)
    try:
        first.select_coordinate(-1, 0)
    except ValueError:
        negative_coordinate_rejected = True
    else:
        raise AssertionError('Expected the early selector to reject a negative coordinate')

    later = CandidateSelectionSept30(11, 11)
    with contextlib.redirect_stdout(io.StringIO()):
        selected = later.select_coordinate(-1, 0)
    assert len(selected) == 2
    later.record_access_matrix_time(0, 0, 100)
    assert np.count_nonzero(later.primary_access == 100) == 9

    mask = RoadmapMaskTrials(11, 11)
    mask.primary_map[:, :, 4] = 4
    mask.primary_map[0, 0, 0] = 1
    mask.generate_roadmap(apply_center_mask=False)
    assert mask.primary_roadmap[0, 0] and not mask.primary_roadmap[0, 1]

    field = np.ones((48, 48), dtype=bool)
    ring = RingStepTrial(field).greedy_step_path_v3(field, (2, 2), (40, 40))
    assert len(ring) > 1
    with contextlib.redirect_stdout(io.StringIO()):
        route = TwoStageRouteTrial(field).plan_global_route_v3(24, 24)
    assert len(route) > 1

    sampling = SamplingTrials()
    assert sampling.select_points_by_grid([(50, 50), (51, 51)], min_cells=2, max_cells=2) == []
    assert len(sampling.filter_far_enough([(0, 0), (1, 1), (10, 10)])) == 2

    sparse = np.zeros((6, 6), dtype=bool)
    sparse[2, 2] = True
    old_samples = SafeNeighborhoodSampler().grid_sample_points(sparse, threshold=0)
    new_samples = SparseFallbackSampler().grid_sample_points(sparse, threshold=0)
    assert old_samples.shape == (0,) and new_samples.shape == (1, 2)

    try:
        KDTreeGreedyTrial().greedy_route([(8, 8)], 0, 0)
    except TypeError:
        singleton_failure_reproduced = True
    else:
        raise AssertionError('Expected the KD-tree query to fail on a single point')
    revised = DenseSuppressionGreedyTrial().greedy_route([(8, 8)], 0, 0)
    assert len(revised) == 2

    blocked = field.copy()
    blocked[40, 40] = False
    corrected = ObstacleDirectionTrial(blocked).avoid_wall_direction(2, 2, 40, 40)
    assert blocked[corrected[1], corrected[0]]
    assert PathPlanner.generate_roadmap(field, (0, 0), (2, 2)) == []

    print(json.dumps({
        'status': 'passed',
        'early_negative_coordinate_bug_reproduced': negative_coordinate_rejected,
        'recursive_travel_time_average': float(state.walktime_matrix[5, 5]),
        'grid_fallback_old_shape': list(old_samples.shape),
        'grid_fallback_new_shape': list(new_samples.shape),
        'kd_tree_singleton_bug_reproduced': singleton_failure_reproduced,
        'ring_trial_points': len(ring),
        'two_stage_trial_points': len(route),
        'refactor_path_placeholder_returns_empty': True,
    }, indent=2))


if __name__ == '__main__':
    main()
