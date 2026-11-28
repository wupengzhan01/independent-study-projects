"""Check sampling, segmentation and canvas event boundaries."""
import json
import math
from pathlib import Path
from .replay import Recorder, CanvasGate, read_events


def run_checks():
    events = read_events(Path(__file__).with_name('synthetic_events.csv'))
    recorders = {}
    for variant in ('v1', 'v2', 'v3', 'continuous'):
        recorder = Recorder(variant)
        for event in events:
            recorder.feed(*event)
        recorders[variant] = recorder
    outputs = {name: rec.outputs() for name, rec in recorders.items()}
    # Short 2.8 px movement is a click in v2, but a drag in v3.
    v2_drags = outputs['v2']['mousedrag.txt'].strip().split('\n\n')
    v3_drags = outputs['v3']['mousedrag.txt'].strip().split('\n\n')
    assert len(v2_drags) == 1 and len(v3_drags) == 2
    # The final release position is absent: original callbacks append press/move only.
    assert v3_drags[-1].splitlines()[-1].startswith('140.0, 110.0, ')
    # Returning to the press position is classified as a click, despite movement.
    assert '200.0, 200.0' in outputs['v3']['mouseclick.txt']
    # Original idle boundaries: v2 keeps the point at .25 s; v3 flushes before it.
    v2_movement = outputs['v2']['mousetraj.txt'].strip().splitlines()
    v3_movement = outputs['v3']['mousetraj.txt'].strip().splitlines()
    assert len(v2_movement) == 5 and len(v3_movement) == 4
    assert 'Speed:' in outputs['v1']['mousedrag.txt']
    assert 'Acceleration:' in outputs['v1']['mousedrag.txt']
    continuous = recorders['continuous'].module
    assert continuous.calculate_velocity(5, 0) == 0
    assert math.isclose(continuous.calculate_velocity(5, .01), 500)
    assert outputs['continuous']['mouse_trajectory_vel.txt'].splitlines()[0] == 'velocity: 0'
    # Isolated sessions do not share callback buffers.
    assert Recorder('v3').outputs() == {}
    canvas_recorder = Recorder('v3')
    gate = CanvasGate(canvas_recorder)
    assert not gate.accept(0, 'press', 10, 10, 100, 100)
    gate.start()
    assert gate.accept(0, 'press', 10, 10, 100, 100)
    assert gate.accept(.01, 'move', 20, 20, 100, 100)
    assert not gate.accept(.02, 'move', 101, 20, 100, 100)
    assert not canvas_recorder.pressed and not canvas_recorder.outputs()
    assert not gate.accept(.03, 'release', 20, 20, 100, 100)
    assert not gate.accept(.04, 'move', 20, 20, 100, 100, visible=False)
    assert not gate.accept(.05, 'move', 20, 20, 100, 100, focused=False)
    count = canvas_recorder.event_count
    gate.stop()
    assert not gate.accept(.06, 'move', 30, 30, 100, 100)
    assert canvas_recorder.event_count == count
    return {'status': 'passed', 'synthetic_events_per_variant': len(events),
            'v2_drag_groups': len(v2_drags), 'v3_drag_groups': len(v3_drags),
            'v2_idle_group_points': len(v2_movement), 'v3_idle_group_points': len(v3_movement),
            'checked': ['drag threshold change', 'idle split change', 'release-point omission',
                        'return-to-start classification', 'text versus coordinate formats',
                        'continuous speed units', 'isolated state',
                        'inactive/outside/hidden/unfocused canvas rejection']}
