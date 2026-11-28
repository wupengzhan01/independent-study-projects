"""Record pointer events on the active canvas between Start and Stop."""
from pathlib import Path
import time
import uuid
from .replay import Recorder, CanvasGate


def launch(variant='v3', output=Path('outputs/canvas_samples')):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title('Local trajectory samples')
    root.geometry('920x640')
    root.minsize(700, 480)
    panel = ttk.Frame(root, padding=12)
    panel.pack(fill='both', expand=True)
    ttk.Label(panel, text='Press Start, then move or drag inside the white canvas.').pack(anchor='w')
    ttk.Label(panel, text='Leaving the canvas or switching windows discards unfinished movement. '
                         'Nothing is saved until Save.').pack(anchor='w', pady=(2, 8))
    controls = ttk.Frame(panel)
    controls.pack(fill='x', pady=(0, 8))
    status = tk.StringVar(value=f'Idle — {variant} callbacks selected. No capture has started.')
    canvas = tk.Canvas(panel, background='white', highlightthickness=1,
                       highlightbackground='#9ca3af')
    canvas.pack(fill='both', expand=True)
    ttk.Label(panel, textvariable=status, wraplength=850).pack(anchor='w', pady=(8, 0))

    recorder = Recorder(variant)
    gate = CanvasGate(recorder)
    origin = time.perf_counter()
    previous_point = None
    save_counter = 0

    def start():
        nonlocal origin
        if recorder.event_count == 0:
            origin = time.perf_counter()
        gate.start()
        canvas.focus_set()
        status.set('Recording inside this canvas only. Stop pauses; Save exports completed samples.')

    def stop():
        nonlocal previous_point
        gate.stop()
        previous_point = None
        status.set(f'Stopped. {recorder.event_count} accepted canvas events; completed output remains in memory.')

    def leave(_event=None):
        nonlocal previous_point
        if gate.active:
            gate.leave()
            previous_point = None

    def focus_lost(_event=None):
        # Focus loss may occur before Tk can query the active application.
        # Cancelling here also prevents joining samples across different windows.
        leave()

    def receive(event, kind):
        nonlocal previous_point
        accepted = gate.accept(time.perf_counter() - origin, kind, event.x, event.y,
                               canvas.winfo_width(), canvas.winfo_height(),
                               visible=bool(canvas.winfo_viewable()),
                               focused=canvas.focus_displayof() is not None)
        if accepted:
            point = (event.x, event.y)
            if kind == 'press':
                previous_point = point
            elif kind == 'move':
                if previous_point is not None:
                    canvas.create_line(*previous_point, *point, fill='#2563eb', width=2)
                previous_point = point
            else:
                previous_point = None
            status.set(f'Recording — {recorder.event_count} accepted events in this canvas.')

    def save():
        nonlocal save_counter
        stop()
        save_counter += 1
        # Random suffix prevents collisions without embedding wall-clock data.
        name = f'session_{save_counter}_{uuid.uuid4().hex[:8]}'
        target = Path(output) / name
        report = recorder.export(target)
        status.set(f'Saved completed samples to {target}. Groups: {report["groups"]}. '
                   'Use Clear before starting an independent session.')

    def clear():
        nonlocal recorder, gate, origin, previous_point
        gate.stop()
        recorder = Recorder(variant)
        gate = CanvasGate(recorder)
        origin = time.perf_counter()
        previous_point = None
        canvas.delete('all')
        status.set('Cleared. Press Start to begin a new canvas session.')

    for label, action in [('Start', start), ('Stop', stop), ('Save', save), ('Clear', clear)]:
        ttk.Button(controls, text=label, command=action).pack(side='left', padx=(0, 8))
    canvas.bind('<Motion>', lambda event: receive(event, 'move'))
    canvas.bind('<ButtonPress-1>', lambda event: receive(event, 'press'))
    canvas.bind('<ButtonRelease-1>', lambda event: receive(event, 'release'))
    canvas.bind('<Leave>', leave)
    canvas.bind('<Unmap>', leave)
    root.bind('<FocusOut>', focus_lost)
    root.protocol('WM_DELETE_WINDOW', root.destroy)
    root.mainloop()
