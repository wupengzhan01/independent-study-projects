"""Run the scan planners on a small synthetic map."""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from mymap import MyMap


def example_map(seed):
    rng = np.random.default_rng(seed)
    reachable = rng.random((48, 48)) > 0.12
    reachable[22:27, 22:27] = True
    return MyMap(reachable)


def length(points):
    points = np.asarray(points, dtype=float)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def compare_orders():
    samples = np.array([
        [1, 1], [2, 4], [0, 5], [-2, 3], [-1, 0], [0, -2],
        [-3, -2], [-4, 1], [2, -4], [4, -1], [4, 3], [-4, 5],
    ])
    planner = MyMap(np.ones((1, 1), dtype=bool))
    nearest = planner.refine_shortest_route(samples, 0, 0)
    spiral = planner.refine_spiral_routev1(samples, 0, 0, layer_step=2, min_dist=0)
    return {
        "nearest_first_grid_units": length([(0, 0)] + nearest),
        "outward_spiral_grid_units": length([(0, 0)] + spiral),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["grid", "heading", "coarse"], default="grid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    planner = example_map(args.seed)
    navigation = planner.get_navigation_matrix()
    route = planner.plan(24, 24, method=args.method, seed=args.seed)
    points = np.asarray(route, dtype=int).reshape(-1, 2)
    # Some planners include the start, while others return stops only.
    travel_points = np.vstack((np.array([[24, 24]]), points))
    footprint = ~planner.mark_navmatrix_from_samples(
        np.ones_like(navigation), points, mark_radius=3
    )
    eligible = int(np.count_nonzero(navigation))
    covered = int(np.count_nonzero(footprint & navigation))
    summary = {
        "input": "synthetic 48 by 48 grid",
        "method": args.method,
        "seed": args.seed,
        "waypoints": len(route),
        "stops_on_excluded_cells": int(np.count_nonzero(~navigation[points[:, 0], points[:, 1]])),
        "modeled_stop_footprint_fraction": covered / eligible if eligible else 0,
        "route_length_grid_units": length(travel_points),
        "length_convention": "includes initial leg from row 24, column 24; no return leg",
        "twelve_stop_order_comparison": compare_orders(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output / "route.csv", points, delimiter=",", fmt="%d",
               header="row,column", comments="")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(navigation, origin="upper", cmap="Greens")
    axes[0].set_title("Eligible cells")
    axes[1].imshow(navigation, origin="upper", cmap="Greys", alpha=0.3)
    if len(points):
        axes[1].plot(travel_points[:, 1], travel_points[:, 0], "o-", markersize=2, linewidth=0.8)
    axes[1].plot(24, 24, "rx", markersize=6, label="Start")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].set_title(f"Planned order ({len(route)} stops)")
    axes[2].imshow(footprint & navigation, origin="upper", cmap="Greens")
    axes[2].set_title(f"Modeled stop footprint ({covered / eligible:.1%})")
    for ax in axes:
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
    fig.tight_layout()
    fig.savefig(args.output / "route.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
