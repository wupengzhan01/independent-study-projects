# Experiments in cursor motion

## Measuring the movement

The [event segmentation trials](acquisition/README.md) compare different definitions of a drag. I first examined [coordinates, speed and acceleration across traces](experiments/test_motion_features.py). A [Gaussian mixture with three components](experiments/test2.py) then grouped scalar speed measurements into low, medium and high bands. This described where a drag sped up or slowed down, without predicting its next position.

The [coordinate reader](experiments/trajread.py) takes blank-separated sequences of positions and timestamps. In the [resampling experiments](experiments/readdatav1.py), I compared choosing the nearest observation to each 500 Hz tick with interpolating onto jittered timestamps. The first method can return an empty sequence, and jitter can put timestamps out of order. The final reader uses the measured time intervals.

## Generating the next point

| Trial | Approach and outcome |
| --- | --- |
| [Wind and attraction](wind_model/experiments/test23_0811_numeric.py) | Varied gravity from 8 to 9 and wind from 3 to 4, then clipped coordinates to a 1920 × 1080 region. The wind model supplies positions without fitting the timing of a drag. |
| [Sequence modelling, July 2024](experiments/trajctpre_lstm_20240730.py.txt) | Scaled position, speed and acceleration and padded sequences for a 50-unit LSTM. Input alignment and feature dimensions were inconsistent in the generation step. This trial is unfinished. |
| [Direct vector regression, August 2024](experiments/trajctpre.py) | Predicted horizontal and vertical displacement and step length from four geometry features, then rescaled the vector. A predicted zero-length vector makes that rescaling undefined. |
| [Endpoint-relative regression](experiments/trajcpredictv2.py) | Used relative distance to predict normalized step length, angle relative to the endpoint and speed. Added angle jitter and quantized the next position to integer coordinates. |
| [Separate angle and length models](experiments/trajpredv3_single_input_20240826.py) | Used one progress variable and a sampled loss. Tried blending directions, smoothing the angle and rounding steps. |
| [Three-model generator](experiments/trajpredv3.py) | Introduced a time target and two geometry inputs. The three networks predict pairs of parameters for stochastic sampling. |
| [Endpoint-driven variant](experiments/trajeprefunwork.py) | Called the generator with two endpoints and stopped within four pixels of the target. It relies on models and normalization values in its execution context. |
| [Generation and comparison functions](experiments/trajpredfun.py) | Combined learned estimates with rules for heading, timing and stopping. This version also contains the multiple-output comparison plot. |

## Comparing trajectories

The [single-output comparison](experiments/compare_single_20240907.py) plotted position, speed, step length and timing for one generated drag. The later comparison added absolute heading, plotted intervals by sample index and overlaid several realizations.

The [September 2024 batch driver](experiments/trajpredv4_batch_20240911.py.txt) started at trace 232 and generated one curve per recording. A [July 2025 version](experiments/trajpredv4_four_runs.py.txt) fixed the input at trace 246 and generated four curves. Both drivers use variables populated by their original training scripts. The [project commands](README.md#run) run those comparisons using the example recordings and saved models.

File dates and source names are listed in [provenance.json](experiments/provenance.json).
