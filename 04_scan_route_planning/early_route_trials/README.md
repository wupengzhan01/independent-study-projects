# Early route experiments

On 20 December 2023 I tried [choosing the next point from the edge of the visited region](frontier_walk_20231220.py.txt). The draft marks the grid cells around the current position and compares neighboring candidates. Its next-step call mixes list and array indexing.

In the [26 December version](weighted_frontier_20231226.py.txt), I counted the unseen cells in the rectangular footprint around each candidate and used that count to weight the next move. The driver starts from the center several times and plots the resulting routes.

The [July 2024 graph trial](graph_order_20240705.py) connects points within a distance threshold and computes a minimum spanning tree. It then asks for an Eulerian circuit on the tree. A tree with two or more vertices has leaves of odd degree, so that step fails.

The December scripts allocate large grids at module level. To try a smaller grid, run `python demo.py` from the [parent project directory](../README.md).
