# Independent Study Projects

Five projects from my independent study between April 2023 and March 2026.

| Slide | Project | What I explored |
| --- | --- | --- |
| 3 | [Offline podcast subtitles](01_offline_subtitles/) | How to split bilingual speech into readable, timed subtitles while keeping decimals and English phrases together. |
| 4 | [Reference-guided subtitle correction](02_subtitle_correction/) | How to use a reference article to correct technical terms without changing subtitle timings. |
| 5 | [Question answering over research papers](03_paper_rag/) | How to find passages across a collection of PDFs and use them to answer a specialist question. |
| 6 | [Scan route planning](04_scan_route_planning/) | How to use repeated observations to choose useful stops and cover more of a grid with less backtracking. |
| 7 | [Cursor trajectories](05_cursor_trajectories/) | How closely a generated movement matches a recorded drag in position, timing, speed and direction. |

The [experiment notes](EXPERIMENTS_OVERVIEW.md) follow the changes in approach across the five projects.

## Run the figure examples

Use Python 3.10. In each project folder, install the dependencies with `python -m pip install -r requirements.txt`.

| Project folder | Command | Figure |
| --- | --- | --- |
| `04_scan_route_planning/` | `python demo.py --method grid --seed 42 --output outputs` | [Grid route and coverage](04_scan_route_planning/examples/synthetic_route.png) |
| `05_cursor_trajectories/` | `python trajpredv4.py compare --index 0 --runs 1 --seed 42 --output outputs/compare` | [Recorded and generated mouse movements](05_cursor_trajectories/examples/feature_comparison.png) |

The route example uses a synthetic grid. The cursor example uses a recorded drag and three trained models. The subtitle and paper retrieval folders provide commands for their respective text outputs.

## Licenses

The [WindMouse implementation](05_cursor_trajectories/wind_model/) is licensed under GPLv3. Third-party dependencies have their own licenses.
