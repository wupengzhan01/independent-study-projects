"""Replay pointer events with a shared elapsed clock and in-memory output streams."""
from contextlib import nullcontext
import csv
import importlib.util
import io
import json
import math
from pathlib import Path

VARIANTS = {
    'v1': 'record_v1_features.py',
    'v2': 'record_v2_coordinates.py',
    'v3': 'record_v3_segmentation.py',
    'continuous': 'continuous_velocity.py',
}


class ReplayClock:
    elapsed = 0.0

    def time(self):
        # Original callbacks test whether a previous timestamp is truthy.
        # A fixed one-second offset preserves that behaviour without wall time.
        return 1.0 + self.elapsed


class MemorySinks:
    def __init__(self):
        self.streams = {}

    def stream(self, name):
        allowed = {'mouseclick.txt', 'mousedoubleclick.txt', 'mousetraj.txt',
                   'mousedrag.txt', 'mouse_trajectory.txt', 'mouse_trajectory_vel.txt'}
        if name not in allowed:
            raise ValueError('Unknown logical output stream.')
        return self.streams.setdefault(name, io.StringIO())

    def open(self, name, mode='a'):
        if mode != 'a':
            raise ValueError('Callback streams support append mode only.')
        return nullcontext(self.stream(name))


class Recorder:
    """An isolated callback state for one explicit replay or visible canvas."""
    def __init__(self, variant='v3'):
        if variant not in VARIANTS:
            raise ValueError(f'Choose one of {tuple(VARIANTS)}.')
        self.variant = variant
        self.clock = ReplayClock()
        self.sinks = MemorySinks()
        self.event_count = 0
        self.cancel_count = 0
        self.last_elapsed = None
        self._new_callback_state()

    def _new_callback_state(self):
        path = Path(__file__).with_name('historical') / VARIANTS[self.variant]
        spec = importlib.util.spec_from_file_location('_isolated_pointer_callbacks', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.time = self.clock
        module.open = self.sinks.open
        if self.variant == 'continuous':
            module.mouse_trajectory_file = self.sinks.stream('mouse_trajectory.txt')
            module.mouse_trajectory_vel_file = self.sinks.stream('mouse_trajectory_vel.txt')
        self.module = module
        self.pressed = False

    def feed(self, elapsed_s, event, x, y):
        elapsed_s, x, y = float(elapsed_s), float(x), float(y)
        if not all(math.isfinite(v) for v in (elapsed_s, x, y)) or elapsed_s < 0:
            raise ValueError('Use finite coordinates and nonnegative elapsed seconds.')
        if self.last_elapsed is not None and elapsed_s < self.last_elapsed:
            raise ValueError('Events must be in chronological order.')
        if event not in ('move', 'press', 'release'):
            raise ValueError('Only move, press and release events are accepted.')
        if event == 'press' and self.pressed:
            raise ValueError('Release the current press before starting another.')
        if event == 'release' and not self.pressed:
            raise ValueError('A release needs a preceding press in this session.')
        self.clock.elapsed = elapsed_s
        self.last_elapsed = elapsed_s
        if event == 'move':
            self.module.on_move(x, y)
        else:
            if self.variant != 'continuous':
                self.module.on_click(x, y, 'left', event == 'press')
            self.pressed = event == 'press'
        self.event_count += 1

    def cancel_unfinished(self):
        """Discard partial state at canvas/window boundaries, keep completed output."""
        self._new_callback_state()
        self.cancel_count += 1

    def outputs(self):
        return {name: stream.getvalue() for name, stream in self.sinks.streams.items()}

    def export(self, output):
        """Explicitly save formats and training-compatible relative samples."""
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        formats = self.outputs()
        (output / 'historical_formats.json').write_text(
            json.dumps(formats, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        report = {'variant': self.variant, 'events': self.event_count,
                  'cancelled_partial_states': self.cancel_count,
                  'source': VARIANTS[self.variant],
                  'clock': 'elapsed seconds + fixed 1-second replay offset; no wall-clock time',
                  'groups': {}, 'skipped_groups': []}
        if self.variant in ('v2', 'v3'):
            for source_name, target_name in [('mousedrag.txt', 'drag_samples.csv'),
                                              ('mousetraj.txt', 'movement_samples.csv')]:
                groups = []
                raw = formats.get(source_name, '').strip()
                for index, block in enumerate(raw.split('\n\n') if raw else []):
                    rows = [[float(v) for v in line.split(',')]
                            for line in block.splitlines() if line.strip()]
                    if len(rows) < 2 or any(rows[i][2] <= rows[i-1][2] for i in range(1, len(rows))):
                        report['skipped_groups'].append({'stream': source_name, 'index': index,
                                                        'reason': 'fewer than two points or non-increasing times'})
                        continue
                    x0, y0, t0 = rows[0]
                    groups.append('\n'.join(f'{x-x0:.17g},{y-y0:.17g},{t-t0:.17g}' for x,y,t in rows))
                report['groups'][target_name] = len(groups)
                if groups:
                    (output / target_name).write_text('\n\n'.join(groups) + '\n', encoding='utf-8')
        (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        return report


def read_events(path):
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['elapsed_s', 'event', 'x', 'y']:
            raise ValueError('CSV header must be elapsed_s,event,x,y.')
        return [(float(row['elapsed_s']), row['event'], float(row['x']), float(row['y']))
                for row in reader]


class CanvasGate:
    """Track whether the visible canvas accepts pointer events."""
    def __init__(self, recorder):
        self.recorder = recorder
        self.active = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False
        self.recorder.cancel_unfinished()

    def leave(self):
        self.recorder.cancel_unfinished()

    def accept(self, elapsed, event, x, y, width, height, visible=True, focused=True):
        if not self.active:
            return False
        if not visible or not focused or not (0 <= x < width and 0 <= y < height):
            self.leave()
            return False
        if event == 'release' and not self.recorder.pressed:
            return False
        if event == 'press' and self.recorder.pressed:
            self.leave()
        self.recorder.feed(elapsed, event, x, y)
        return True
