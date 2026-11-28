"""Replay pointer events, check segmentation or open the recording canvas."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Replay pointer events or record a drag in a local canvas.')
    commands = parser.add_subparsers(dest='command', required=True)
    replay = commands.add_parser('replay', help='Run synthetic or supplied local events, without any input capture.')
    replay.add_argument('--events', type=Path, default=Path(__file__).with_name('synthetic_events.csv'))
    replay.add_argument('--variant', choices=('v1', 'v2', 'v3', 'continuous', 'all'), default='all')
    replay.add_argument('--output', type=Path, default=Path('outputs/acquisition_replay'))
    commands.add_parser('check', help='Run deterministic synthetic behaviour checks; no window or saved output.')
    window = commands.add_parser('window', help='Open an idle canvas; capture only after pressing Start inside that window.')
    window.add_argument('--variant', choices=('v1', 'v2', 'v3', 'continuous'), default='v3')
    window.add_argument('--output', type=Path, default=Path('outputs/canvas_samples'))
    args = parser.parse_args()
    if args.command == 'check':
        from .checks import run_checks
        print(json.dumps(run_checks(), indent=2))
    elif args.command == 'window':
        from .own_window import launch
        launch(args.variant, args.output)
    else:
        from .replay import Recorder, read_events, VARIANTS
        events = read_events(args.events)
        reports = []
        for variant in VARIANTS if args.variant == 'all' else [args.variant]:
            recorder = Recorder(variant)
            for event in events:
                recorder.feed(*event)
            output = args.output / variant if args.variant == 'all' else args.output
            reports.append(recorder.export(output))
        print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
