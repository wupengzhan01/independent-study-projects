# Map state and route algorithms

[MyMap](mymap.py) tracks two categories of observations on a grid. It stores counts, event times, visit masks and recent access times, then uses them to choose candidate regions and order scan stops. The file includes the alternative sampling and smoothing rules, parameter experiments and map diagnostics.

The selection methods explore nearest and frequency-weighted choices. Later route methods sample grid blocks or radial bands, combine local and global searches, and adjust the direction and spacing between successive stops. The plotting methods show observation channels, eligibility masks and route coverage.

The full class reads and writes map data only when `MAP_ARCHIVE_ENABLE_PERSISTENCE=1`. With the default settings, `load_existing_data` returns `False` and `save_matrices` raises an error.

For a runnable synthetic example and the twelve-stop ordering comparison, see the [route demo](../README.md). The [experiment guide](../EXPERIMENTS.md) describes the sampling rules and their edge cases.
