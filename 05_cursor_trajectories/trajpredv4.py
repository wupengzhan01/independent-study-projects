"""Run feature extraction, training and trajectory comparison."""
import argparse
import json
import os
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('Use a positive integer.')
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest='command', required=True)
    for name, summary in [
        ('compare', 'Generate a drag and compare five motion features.'),
        ('features', 'Export per-step measurements without loading TensorFlow.'),
        ('train', 'Train the three dense models on coordinate and time data.'),
    ]:
        command = commands.add_parser(name, help=summary)
        command.add_argument('--data', type=Path, default=ROOT / 'examples' / 'recorded_drags.csv')
        command.add_argument('--output', type=Path, default=Path('outputs') / name)
        if name != 'train':
            command.add_argument('--index', type=int, default=0, help='Zero-based trajectory index within --data.')
        if name in ('compare', 'train'):
            command.add_argument('--seed', type=int, default=42)
        if name == 'compare':
            command.add_argument('--models', type=Path, default=ROOT / 'models')
            command.add_argument('--runs', type=positive_int, default=1)
        if name == 'train':
            command.add_argument('--epochs', type=positive_int, default=300)
            command.add_argument('--batch-size', type=positive_int, default=32)
    return result


def feature_rows(trajectory):
    """Export motion metrics and their time derivatives."""
    import numpy as np
    from readdatav1 import compute_speeds, compute_accelerations, validate_trajectory
    validate_trajectory(trajectory)
    positions, times = trajectory['positions'], trajectory['times']
    dt = np.diff(times)
    delta = np.diff(positions, axis=0)
    length = np.linalg.norm(delta, axis=1)
    speed = compute_speeds(positions, times)
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    # Original scalar acceleration uses the preceding interval's dt. The first
    # interval has no preceding speed; use NaN to mark this unavailable value.
    scalar_acceleration = np.r_[np.nan, compute_accelerations(speed, times)]
    # Added export only: wrapped heading change divided by the preceding dt.
    turning = np.arctan2(np.sin(np.diff(heading)), np.cos(np.diff(heading)))
    heading_rate = np.r_[np.nan, turning / dt[:-1]]
    return np.column_stack((times[1:] - times[0], delta, dt, length, speed,
                            heading, scalar_acceleration, heading_rate))


FEATURE_COLUMNS = ('elapsed_s,dx_px,dy_px,dt_s,step_length_px,speed_px_per_s,'
                   'heading_rad,scalar_acceleration_px_per_s2,heading_rate_rad_per_s')


def summary(trajectory, target=None):
    import numpy as np
    rows = feature_rows(trajectory)
    result = {
        'points': len(trajectory['positions']),
        'duration_s': float(trajectory['times'][-1] - trajectory['times'][0]),
        'path_length_px': float(rows[:, 4].sum()),
        'median_dt_s': float(np.median(rows[:, 3])),
        'peak_speed_px_per_s': float(rows[:, 5].max()),
    }
    if target is not None:
        result['endpoint_error_px'] = float(np.linalg.norm(trajectory['positions'][-1] - target))
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    # Imports stay after argument parsing, so --help needs no scientific stack.
    import numpy as np
    from readdatav1 import read_trajectories
    trajectories = read_trajectories(args.data)
    if args.command != 'train' and not 0 <= args.index < len(trajectories):
        raise ValueError(f'--index must be between 0 and {len(trajectories) - 1}.')
    if args.command == 'train' and args.output.resolve() == (ROOT / 'models').resolve():
        raise ValueError('Choose a different output folder to avoid overwriting the saved models.')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'features':
        trajectory = trajectories[args.index]
        np.savetxt(args.output / 'features.csv', feature_rows(trajectory), delimiter=',',
                   header=FEATURE_COLUMNS, comments='')
        report = summary(trajectory)
    else:
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import tensorflow as tf
        from trajpredfun import (extract_features, getfeature, mytrain,
                                 generate_trajectory, myplotcompare)
        random.seed(args.seed)
        np.random.seed(args.seed)
        tf.random.set_seed(args.seed)
        if args.command == 'train':
            all_features = []
            for trajectory in trajectories:
                features, _ = extract_features(trajectory)
                all_features.extend(features)
            # Flatten singleton lists into the two-column matrix expected by the networks.
            X = np.column_stack((getfeature('relative_dis', all_features),
                                 getfeature('disfromend', all_features)))
            if len(X) < 10:
                raise ValueError('Supply at least 10 measured points for the split.')
            for target, filename in [('relative_ang', 'modely1v1.keras'),
                                     ('dis1', 'modely2v1.keras'),
                                     ('timeinv', 'modeltimev1.keras')]:
                model = mytrain(X, getfeature(target, all_features),
                                epochs=args.epochs, batch_size=args.batch_size)
                model.save(args.output / filename)
            report = {'trajectories': len(trajectories), 'feature_rows': len(X),
                      'epochs': args.epochs, 'seed': args.seed,
                      'note': 'Pointwise train/test split. Neighboring points can appear in different sets.'}
        else:
            models = [tf.keras.models.load_model(args.models / name, compile=False, safe_mode=True)
                      for name in ('modely1v1.keras', 'modely2v1.keras', 'modeltimev1.keras')]
            # Loading Keras objects can consume Python's RNG; reset immediately
            # before the experiment so the seed refers to generation itself.
            random.seed(args.seed)
            np.random.seed(args.seed)
            tf.random.set_seed(args.seed)
            reference = trajectories[args.index]
            positions = reference['positions']
            times = reference['times'] - reference['times'][0]
            predicted_positions, predicted_times, runs = [], [], []
            for index in range(args.runs):
                points, _, elapsed = generate_trajectory(models[0], models[1:], positions[0],
                                                        positions[-1], len(positions))
                generated = {'positions': points, 'times': np.asarray(elapsed)}
                rows = feature_rows(generated)
                np.savetxt(args.output / f'generated_{index + 1}.csv',
                           np.column_stack((points, elapsed)), delimiter=',', fmt='%.17g')
                np.savetxt(args.output / f'generated_features_{index + 1}.csv', rows,
                           delimiter=',', header=FEATURE_COLUMNS, comments='')
                predicted_positions.append(points)
                predicted_times.append(elapsed)
                runs.append(summary(generated, target=positions[-1]))
            fig = myplotcompare(positions, times, predicted_positions, predicted_times)
            fig.savefig(args.output / 'comparison.png', dpi=160)
            plt.close(fig)
            report = {'seed': args.seed, 'data_index': args.index,
                      'recorded': summary(reference), 'generated': runs}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
