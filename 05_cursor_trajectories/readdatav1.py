"""Read recorded trajectories and compute motion features."""
import numpy as np

def validate_trajectory(trajectory):
    """Validate numeric x/y samples and strictly increasing times in seconds."""
    positions = np.asarray(trajectory['positions'], dtype=float)
    times = np.asarray(trajectory['times'], dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 2:
        raise ValueError('A trajectory needs at least two rows of x,y coordinates.')
    if times.shape != (len(positions),):
        raise ValueError('Provide one time value per coordinate pair.')
    if not np.isfinite(positions).all() or not np.isfinite(times).all():
        raise ValueError('Coordinates and times must be finite numbers.')
    if np.any(np.diff(times) <= 0):
        raise ValueError('Times must increase strictly within each trajectory.')


def read_trajectories(filename):
    """Read x,y,time CSV rows; a blank line separates trajectories.

    There is no header. Coordinates use pixels and time uses seconds. Lines
    starting with # are ignored. Timestamp origins may differ between groups.
    The loader never resamples, smooths or silently drops invalid measurements.
    """
    trajectories, rows = [], []

    def finish_group():
        if not rows:
            return
        data = np.asarray(rows, dtype=float)
        trajectory = {'positions': data[:, :2], 'times': data[:, 2]}
        try:
            validate_trajectory(trajectory)
        except ValueError as exc:
            raise ValueError(f'Trajectory {len(trajectories)}: {exc}') from exc
        trajectories.append(trajectory)
        rows.clear()

    with open(filename, 'r', encoding='utf-8-sig') as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.strip()
            if line.startswith('#'):
                continue
            if not line:
                finish_group()
                continue
            values = line.split(',')
            if len(values) != 3:
                raise ValueError(f'Line {line_number}: expected x,y,time.')
            try:
                rows.append([float(value) for value in values])
            except ValueError as exc:
                raise ValueError(f'Line {line_number}: expected numeric values.') from exc
    finish_group()
    if not trajectories:
        raise ValueError('The input contains no trajectories.')
    return trajectories


def compute_speeds(positions, times):
    # Compute differences in positions and times
    position_diffs = np.diff(positions, axis=0)
    time_diffs = np.diff(times)
    
    # Compute speeds, with potential division by zero handling
    speeds = np.divide(np.linalg.norm(position_diffs, axis=1), time_diffs,
                       out=np.zeros_like(time_diffs, dtype=float), where=time_diffs != 0)
    
    # Handle division by zero by using the previous speed where time_diffs is zero
    speeds_with_handling = np.copy(speeds)
    zero_time_diff_indices = np.where(time_diffs == 0)[0]
    
    for index in zero_time_diff_indices:
        if index > 0:
            speeds_with_handling[index] = speeds_with_handling[index - 1]
        else:
            speeds_with_handling[index] = 0  # Or some other default value if there's no previous speed

    return speeds_with_handling

def compute_accelerations(speeds, times):
    accelerations = np.diff(speeds) / np.diff(times[:-1])
    return accelerations

def compute_distances(points, reference_point):
    return np.linalg.norm(points - reference_point, axis=1)

def compute_directions(points, reference_point):
    directions = points - reference_point
    norms = np.linalg.norm(directions, axis=1).reshape(-1, 1)
    res = np.divide(directions, norms, out=np.zeros_like(directions, dtype=float), where=norms > 0)
    return res

def compute_differencesea(positions):
    differences = []
    distance=[]
    for i in range(len(positions) - 1):
        diff = np.array(positions[i + 1]) - np.array(positions[i])
        differences.append(diff.tolist())
        distance .append(np.sqrt(np.dot(diff, diff))) 
    # Add a zero vector for the last position as it has no next point
    differences.append([0, 0])
    distance .append(0) 
    return differences,distance

def compute_differences(positions,endpoint):
    differences = []
    angle=[]
    for i in range(len(positions) - 1):
        diff = np.array(positions[i + 1]) - np.array(positions[i])
        endpointdir=endpoint-np.array(positions[i])
        diff1=diff-endpointdir
        # endpointdirang=np.arctan2(endpointdir[1], endpointdir[0])
        # diffang=np.arctan2(diff[1], diff[0])
        # angle.append(diffang-endpointdirang) 
        angle.append(np.arctan2(diff1[1], diff1[0])) 
        differences.append(diff.tolist())
    # Add a zero vector for the last position as it has no next point
    differences.append([0, 0])
    angle.append(0) 
    return differences,angle
