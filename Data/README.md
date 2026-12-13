# Temporal link-prediction data

This release includes the event data used by the temporal SINSC closure
experiments. For each dataset, the included files are:

- `nverts.txt`: event sizes.
- `times.txt`: event timestamps.
- `simplices.txt`: concatenated event vertex lists.
- `labels.csv`: node-group metadata used by the low-order baseline and tuner.

The event files are read by `Code/data.py`. Derived
`size-*-training.csv` and `skeleton-*.csv` files are not read by the included
temporal SINSC experiment paths and were omitted.

The data originate from the link-prediction data accompanying *Higher-order
homophily on simplicial complexes* (Arnab Sarker, Natalie Northrup, and Ali
Jadbabaie, 2024). The event representation is similar to the ScHoLP data
format. Please cite the source paper and the original dataset publications
when using these data.

The source project did not specify a data license. Verify redistribution
permissions with the data owners before making this package public.
