# Cursor trajectory modelling and comparison

I wanted to generate a two-dimensional cursor drag and see how closely its timing and shape matched recorded movement. Two traces with similar endpoints can have quite different pauses, speeds and changes in direction. I compared those features over the course of each drag.

## Recording and modelling

1. I collected pointer positions and timestamps, and tried different distance and pause thresholds for grouping movements. The [sampling experiments](acquisition/README.md) show how the same events can produce different training examples.
2. I tried a wind-and-gravity model with near-target damping and compared several learned representations, including direct movement vectors and endpoint-relative angles. A sequence-model attempt ran into input and target alignment problems. The [experiment notes](EXPERIMENTS.md) describe these trials.
3. The final generator takes two progress and distance features as input to three dense networks. The networks estimate an angle, a step length and a scaled time interval. The generation loop overrides the predicted angle with heading rules and uses a jittered 2 ms interval after the first step. The step-length prediction, integer rounding and stopping tolerance together determine the final path.
4. The comparison plots position, speed, step length, time between observations and absolute step heading. Speed depends on the sampling interval. Acceleration and heading rate also depend on how that interval is measured, so I inspected the coordinates and timestamps alongside the derived features.

## Run

Use Python 3.10. Run from this directory.

```powershell
python -m pip install -r requirements.txt
python trajpredv4.py compare --index 0 --runs 1 --seed 42 --output outputs/compare
python trajpredv4.py features --index 0 --output outputs/features
python trajpredv4.py train --data examples/recorded_drags.csv --epochs 1 --output outputs/training_example
python wind_model/debtest.py --seed 42 --output outputs/wind_coordinates.csv
```

`compare` loads the three saved Keras models and writes the plot, generated coordinates, feature tables and a numeric summary. Use `--index 1 --runs 4` to compare four generated drags against the second recording. `features` needs only NumPy. `train` fits all three models, with 300 epochs by default. The one-epoch example demonstrates the training procedure on two traces. The model files come from a separate training run.

Input rows are `x,y,time`, without a header, with a blank line between trajectories. Positions are in pixels and time is in seconds. Each trace needs at least two finite points with strictly increasing timestamps. Training also requires different start and end positions. Undefined derivatives are written as `nan`.

## Recorded and generated motion

This comparison uses sample 0 and seed 42. The two example recordings are traces 232 and 246 from a source recording of 259 traces. Each starts at position (0, 0) and time zero. This translation preserves step lengths and time intervals.

![Measured and generated drag, with speed, step length, time intervals and heading](examples/feature_comparison.png)

| Measurement | Recorded drag | Generated drag |
| --- | ---: | ---: |
| Points | 73 | 91 |
| Duration | 184.002 ms | 201.685 ms |
| Total path length | 641.682 px | 643.124 px |
| Distance from intended endpoint | — | 1 px |

In this run the paths had similar lengths, but the generated path took about 18 ms longer. Its step lengths varied more evenly than the recorded drag's. The fifth panel measures absolute heading as `atan2(dy, dx)`. Scalar acceleration and the rate of change in heading appear in the feature CSV.

The training split operates on individual points, so neighboring points from the same drag can occur in both sets. The example illustrates a single comparison. A test of generalization would need entire held-out drags. The generator stops after at most 1,001 steps and reports its distance from the intended endpoint.

## Files

| File | Role |
| --- | --- |
| `readdatav1.py` | Read traces and compute distances, directions, timing and training features. |
| `trajpredfun.py` | Fit the dense models, generate trajectories and draw the comparison. |
| `trajpredv4.py` | Run feature extraction, model training or comparison from the command line. |
| `models/modely1v1.keras`, `models/modely2v1.keras`, `models/modeltimev1.keras` | Angle, step-length and time-interval models. The time target is scaled by 500. |
| `wind_model/debtest.py` | Generate a numerical trajectory under wind, attraction and near-target damping. |

The numerical WindMouse implementation is adapted from Ben Land's 2021 algorithm and uses `M_0=10`. The WindMouse code is licensed under GPLv3. [WindMouse by Ben Land](https://ben.land/post/2021/04/25/windmouse-human-mouse-movement/) · [License](wind_model/COPYING)
