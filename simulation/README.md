# Simulation: Advection Graph Time Series

This directory contains the CPU-based simulator used to generate synthetic advection data on directed graphs for the INDEQS experiments.

The main entry point is `scripts/create_sim_data.py`, which builds a random directed graph, simulates advection dynamics along its edges, and exports node time series, adjacency matrices, and (optionally) animations.

---

## Basic Usage

For a small example run that also demonstrates how we configure the simulator for the paper, you can use the provided helper script:

```bash
cd simulation
bash run_simulation.sh
```

By default, outputs (time series, adjacency matrices and optional animations) are stored under `simulation/output` (or another base directory if specified via `--output-base-dir`).

---

## `create_sim_data.py` CLI

The core script can be invoked directly with Python:

```bash
cd simulation
uv run python -m scripts.create_sim_data [OPTIONS]
```

Below is the full command-line usage (equivalent to `python -m scripts.create_sim_data --help`):

```text
create_sim_data.py [-h] [--num-nodes NUM_NODES] [--graph-seed GRAPH_SEED]
                          [--ts-seed TS_SEED]
                          [--layout {river,bfs,spring,spring_weights,planar,kamada}]
                          [--spring-k SPRING_K] [--avoid-crossings]
                          [--spatial-res-factor SPATIAL_RES_FACTOR] [--graph-type {gnr,gnp}]
                          [--gnp-p GNP_P] [--gnr-p GNR_P] [--keep-unconnected]
                          [--edge-length EDGE_LENGTH] [--no-virtual-edges]
                          [--virtual-frac VIRTUAL_FRAC] [--virtual-match]
                          [--no-virtual-before] [--virtual-before-frac VIRTUAL_BEFORE_FRAC]
                          [--virtual-before-match] [--virtual-before-abs VIRTUAL_BEFORE_ABS]
                          [--virtual-before-count VIRTUAL_BEFORE_COUNT]
                          [--time-steps TIME_STEPS] [--time-delta TIME_DELTA]
                          [--spatial-steps SPATIAL_STEPS]
                          [--spatial-interval-length SPATIAL_INTERVAL_LENGTH]
                          [--init-method {fourier,gaussian_mixture,gp,heat,spline}]
                          [--sampling-steps SAMPLING_STEPS] [--init-before-subdivide]
                          [--measurement-sampling MEASUREMENT_SAMPLING]
                          [--num-series NUM_SERIES] [--num-workers NUM_WORKERS]
                          [--threads-per-worker THREADS_PER_WORKER]
                          [--output-base-dir OUTPUT_BASE_DIR] [--output-path OUTPUT_PATH]
                          [--save-animation] [--animation-path ANIMATION_PATH] [--fps FPS]
                          [--stem-steps STEM_STEPS] [--virtual-edge-color VIRTUAL_EDGE_COLOR]
                          [--hide-virtual-edges] [--hide-virtual-before-nodes]
                          [--hide-virtual-after-nodes] [--save-node-ts-animation]
                          [--node-ts-animation-path NODE_TS_ANIMATION_PATH]
                          [--node-ts-include-virtual] [--save-sim] [--sim-path SIM_PATH]
                          [--load-sim-from-file LOAD_SIM_FROM_FILE] [--save-edges-npz]
                          [--x-min X_MIN] [--x-max X_MAX] [--y-min Y_MIN] [--y-max Y_MAX]
                          [--azim AZIM] [--elev ELEV]

Generate node time series (original and virtual) and optionally save an animation.

options:
  -h, --help            show this help message and exit
  --num-nodes NUM_NODES, -n NUM_NODES
  --graph-seed GRAPH_SEED
  --ts-seed TS_SEED
  --layout {river,bfs,spring,spring_weights,planar,kamada}
                        Node layout; 'spring_weights' uses inverse edge lengths as spring
                        weights
  --spring-k SPRING_K
  --avoid-crossings
  --spatial-res-factor SPATIAL_RES_FACTOR
  --graph-type {gnr,gnp}
  --gnp-p GNP_P
  --gnr-p GNR_P
  --keep-unconnected
  --edge-length EDGE_LENGTH
                        Set a uniform base edge length for all edges before subdivision
  --no-virtual-edges
  --virtual-frac VIRTUAL_FRAC
  --virtual-match
  --no-virtual-before
  --virtual-before-frac VIRTUAL_BEFORE_FRAC
  --virtual-before-match
  --virtual-before-abs VIRTUAL_BEFORE_ABS
                        Set an absolute length for incoming virtual edges at sources
                        (overrides fraction/match)
  --virtual-before-count VIRTUAL_BEFORE_COUNT
                        Number of chained virtual edges before each source (>=1 forms a line)
  --time-steps TIME_STEPS
  --time-delta TIME_DELTA
  --spatial-steps SPATIAL_STEPS
                        Number of intervals per edge. Overridden by --spatial-interval-length
                        if provided.
  --spatial-interval-length SPATIAL_INTERVAL_LENGTH
                        If set, each edge is split into intervals of this physical length;
                        assumes divisibility without remainder. Overrides --spatial-steps.
  --init-method {fourier,gaussian_mixture,gp,heat,spline}
                        Initialization method for edge arrays on original edges. Options:
                        'fourier', 'gaussian_mixture', 'gp', 'heat', 'spline'. Defaults to
                        'fourier'.
  --sampling-steps SAMPLING_STEPS
  --init-before-subdivide
                        Initialize arrays on original edges, then subdivide and distribute
                        arrays to subedges
  --measurement-sampling MEASUREMENT_SAMPLING
  --num-series NUM_SERIES
                        Number of time series to generate in parallel
  --num-workers NUM_WORKERS
                        Dask workers (processes)
  --threads-per-worker THREADS_PER_WORKER
                        Threads per Dask worker
  --output-base-dir OUTPUT_BASE_DIR
                        Base directory for all outputs (timestamped subfolder is created
                        inside).
  --output-path OUTPUT_PATH
                        Path to save node time series .npz
  --save-animation
  --animation-path ANIMATION_PATH
  --fps FPS             Frames per second for saved animations
  --stem-steps STEM_STEPS
                        Number of stem samples per edge in animation (before subdivision
                        adjustment)
  --virtual-edge-color VIRTUAL_EDGE_COLOR
                        Color to use for virtual edges in 3D edge animations.
  --hide-virtual-edges  Hide virtual edges only in the animation (still present in simulation
                        and data)
  --hide-virtual-before-nodes
                        Hide virtual nodes on the incoming chains before sources in the
                        animation
  --hide-virtual-after-nodes
                        Hide virtual nodes on the outgoing chains after sinks in the
                        animation
  --save-node-ts-animation
                        Save a node time-series animation (bars at node positions)
  --node-ts-animation-path NODE_TS_ANIMATION_PATH
  --node-ts-include-virtual
                        Include virtual nodes in the node time-series animation
  --save-sim
  --sim-path SIM_PATH
  --load-sim-from-file LOAD_SIM_FROM_FILE
  --save-edges-npz      Also save compressed edge data (T x E x S) per series as
                        series_{i}_edges.npz
  --x-min X_MIN
  --x-max X_MAX
  --y-min Y_MIN
  --y-max Y_MAX
  --azim AZIM
  --elev ELEV
```
