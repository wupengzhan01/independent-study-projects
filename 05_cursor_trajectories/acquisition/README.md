# From pointer events to trajectory samples

I tried different ways of deciding when a drag starts and ends. The distance threshold affects whether a small movement counts as a drag. The idle threshold affects whether a pause splits one sequence into two.

| Trial | What it records |
| --- | --- |
| [v1, July 2024](historical/record_v1_features.py) | Records distance and speed for each step. A displacement over 5 px at release counts as a drag. An idle gap over 0.3 s can split a movement. The quantity named `Acceleration` is speed divided by the interval. |
| [v2, August 2024](historical/record_v2_coordinates.py) | Writes coordinates and seconds to six decimal places, with blank lines between drags. This makes it possible to recompute features from individual timestamps. |
| [v3, August 2024](historical/record_v3_segmentation.py) | Counts any nonzero release displacement as a drag and lowers the idle threshold to 0.1 s. |
| [Continuous velocity](historical/continuous_velocity.py) | Calculates elapsed time, distance and velocity between movements without first grouping them into drags. |
| [Alternative drag formulas](historical/commented_drag_formulas.py.txt) | Commented trials use a 10 px threshold and measure distance and elapsed time from the start of a drag. |

A press adds the first point to the buffer. The release position determines the gesture classification, but only changed positions received during movement are appended. A drag that returns to its start can therefore be classified as a click. A pause is recognized when the next movement arrives and more than three points are buffered. Timestamp precision in the output does not measure the device's sampling accuracy.

## Replay the same events

Run from the cursor project directory.

```powershell
python -m acquisition replay --variant all --output outputs/acquisition_replay
python trajpredv4.py features --data outputs/acquisition_replay/v3/drag_samples.csv --index 0 --output outputs/acquisition_features
python -m acquisition check
```

The synthetic example contains 19 movement, press and release events. It includes a short drag, a longer drag, pauses and a return to the starting position. V2 reports one drag and v3 reports two. The sample movement separated by an idle gap contains five points under v2 and four under v3.

To use another event file, pass `--events path/to/events.csv`. Its header is `elapsed_s,event,x,y`. Coordinates are in pixels. Enter events in chronological order and pair each release with a press. The replay writes per-stream output in `historical_formats.json` and group counts in `summary.json`. V2 and v3 also write valid groups to `drag_samples.csv` and `movement_samples.csv`, relative to their first position and time.

## Collect a trace

```powershell
python -m acquisition window --variant v3 --output outputs/canvas_samples
```

Click **Start** and move or drag inside the white canvas. **Stop** pauses the session. **Save** writes completed samples and **Clear** resets the session. Moving outside the canvas or switching away from the window discards the unfinished gesture.
