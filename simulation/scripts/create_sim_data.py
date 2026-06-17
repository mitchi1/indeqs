import argparse
import os
import pickle
import datetime
import time
import json
import logging
from pprint import pformat
from itertools import repeat
import contextlib

import numpy as np
import networkx as nx

import graph_diff_eq.interpolation as interp
import graph_diff_eq.traffic_advection_simulation as sim
import graph_diff_eq.visualization as viz
import graph_diff_eq.initialization as initialization
import graph_diff_eq.graph_operators as gops

from scripts.create_graph_animation import build_graph

# Parallel support
from dask.distributed import Client, as_completed
from numpy.random import Generator, PCG64


def measure_nodes_over_time(
    data_list,
    graph: nx.DiGraph,
    A_mod: np.ndarray,
    edge_length_attr: str,
    time_delta: float,
    velocity_const: float,
    sampling_steps: int,
):
    # Edge lengths aligned with simulation edge order
    _, edge_lengths = sim.get_edge_features_from_graph(
        graph, "edge_flow_functions", edge_length_attr
    )

    # Node order consistent with A_mod (sorted integer labels)
    node_ids_all = sorted(graph.nodes())
    node_is_virtual = np.array(
        [bool(graph.nodes[n].get("is_virtual_node", False)) for n in node_ids_all]
    )

    # Incidence-based aggregation matrix (nodes x edges)
    I = nx.incidence_matrix(
        nx.from_numpy_matrix(A_mod, create_using=nx.DiGraph),
        oriented=True,
        weight="weight",
    ).toarray()
    C = gops.only_keep_negative_entries(gops.make_incidence_matrix_conservative(I))

    frames = []
    for frame in range(len(data_list)):
        # Build per-edge bins
        bins = list(
            map(
                interp.get_bins,
                repeat(data_list[frame].shape[1]),
                edge_lengths,
            )
        )
        # Measure flow after each node on each edge
        meas_edges_after_nodes = np.array(
            list(
                map(
                    interp.measure_traffic_flow_array,
                    data_list[frame],
                    bins,
                    repeat(time_delta),
                    repeat(velocity_const),
                    repeat(sampling_steps),
                )
            )
        )
        # Aggregate to nodes
        meas_nodes = C @ meas_edges_after_nodes
        frames.append(meas_nodes)

    if len(frames) == 0:
        # No frames to measure; return an empty time axis
        data_all = np.zeros((0, C.shape[0]), dtype=float)
    else:
        data_all = np.stack(frames, axis=0)
        # Drop the very first node measurements, which correspond to the
        # initial edge arrays, so they are not saved.
        if data_all.shape[0] > 1:
            data_all = data_all[1:]
        else:
            data_all = data_all[0:0]
    data_original = data_all[:, ~node_is_virtual]
    data_virtual = data_all[:, node_is_virtual]

    return {
        "data_all": data_all,
        "data_original": data_original,
        "data_virtual": data_virtual,
        "node_ids_all": np.array(node_ids_all),
        "original_node_ids": np.array(
            [
                n
                for n in node_ids_all
                if not graph.nodes[n].get("is_virtual_node", False)
            ]
        ),
        "virtual_node_ids": np.array(
            [n for n in node_ids_all if graph.nodes[n].get("is_virtual_node", False)]
        ),
    }


def main():
    p = argparse.ArgumentParser(
        description="Generate node time series (original and virtual) and optionally save an animation."
    )
    # Graph generation options (mirrors create_graph_animation)
    p.add_argument("--num-nodes", "-n", type=int, default=50)
    p.add_argument("--graph-seed", type=int, default=1337)
    p.add_argument("--ts-seed", type=int, default=7)
    p.add_argument(
        "--layout",
        choices=["river", "bfs", "spring", "spring_weights", "planar", "kamada"],
        default="river",
        help="Node layout; 'spring_weights' uses inverse edge lengths as spring weights",
    )
    p.add_argument("--spring-k", type=float, default=None)
    p.add_argument("--avoid-crossings", action="store_true")
    p.add_argument("--spatial-res-factor", type=int, default=1)
    p.add_argument("--graph-type", choices=["gnr", "gnp"], default="gnr")
    p.add_argument("--gnp-p", type=float, default=0.3)
    p.add_argument("--gnr-p", type=float, default=0.0)
    p.add_argument("--keep-unconnected", action="store_true")
    p.add_argument(
        "--edge-length",
        type=float,
        default=90.0,
        help="Set a uniform base edge length for all edges before subdivision",
    )

    # Virtual edges controls
    p.add_argument("--no-virtual-edges", action="store_true")
    p.add_argument("--virtual-frac", type=float, default=0.3)
    p.add_argument("--virtual-match", action="store_true")
    p.add_argument("--no-virtual-before", action="store_true")
    p.add_argument("--virtual-before-frac", type=float, default=0.3)
    p.add_argument("--virtual-before-match", action="store_true")
    p.add_argument(
        "--virtual-before-abs",
        type=float,
        default=None,
        help="Set an absolute length for incoming virtual edges at sources (overrides fraction/match)",
    )
    p.add_argument(
        "--virtual-before-count",
        type=int,
        default=1,
        help="Number of chained virtual edges before each source (>=1 forms a line)",
    )

    # Simulation controls
    p.add_argument("--time-steps", type=int, default=50)
    p.add_argument("--time-delta", type=float, default=1.0)
    p.add_argument(
        "--spatial-steps",
        type=int,
        default=50,
        help="Number of intervals per edge. Overridden by --spatial-interval-length if provided.",
    )
    p.add_argument(
        "--spatial-interval-length",
        type=float,
        default=None,
        help="If set, each edge is split into intervals of this physical length; assumes divisibility without remainder. Overrides --spatial-steps.",
    )
    p.add_argument(
        "--init-method",
        type=str,
        default="fourier",
        choices=["fourier", "gaussian_mixture", "gp", "heat", "spline"],
        help=(
            "Initialization method for edge arrays on original edges. "
            "Options: 'fourier', 'gaussian_mixture', 'gp', 'heat', 'spline'. "
            "Defaults to 'fourier'."
        ),
    )
    p.add_argument("--sampling-steps", type=int, default=1000)
    p.add_argument(
        "--init-before-subdivide",
        action="store_true",
        help="Initialize arrays on original edges, then subdivide and distribute arrays to subedges",
    )
    p.add_argument("--measurement-sampling", type=int, default=1000)
    p.add_argument(
        "--num-series",
        type=int,
        default=1,
        help="Number of time series to generate in parallel",
    )
    p.add_argument(
        "--num-workers", type=int, default=1, help="Dask workers (processes)"
    )
    p.add_argument(
        "--threads-per-worker", type=int, default=1, help="Threads per Dask worker"
    )

    # Output controls
    p.add_argument(
        "--output-base-dir",
        type=str,
        default="./outputs",
        help="Base directory for all outputs (timestamped subfolder is created inside).",
    )
    p.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Path to save node time series .npz",
    )
    p.add_argument("--save-animation", action="store_true")
    p.add_argument("--animation-path", type=str, default=None)
    p.add_argument(
        "--fps", type=int, default=10, help="Frames per second for saved animations"
    )
    p.add_argument(
        "--stem-steps",
        type=int,
        default=16,
        help="Number of stem samples per edge in animation (before subdivision adjustment)",
    )
    p.add_argument(
        "--virtual-edge-color",
        type=str,
        default="gold",
        help="Color to use for virtual edges in 3D edge animations.",
    )
    p.add_argument(
        "--hide-virtual-edges",
        action="store_true",
        help="Hide virtual edges only in the animation (still present in simulation and data)",
    )
    p.add_argument(
        "--hide-virtual-before-nodes",
        action="store_true",
        help="Hide virtual nodes on the incoming chains before sources in the animation",
    )
    p.add_argument(
        "--hide-virtual-after-nodes",
        action="store_true",
        help="Hide virtual nodes on the outgoing chains after sinks in the animation",
    )
    p.add_argument(
        "--save-node-ts-animation",
        action="store_true",
        help="Save a node time-series animation (bars at node positions)",
    )
    p.add_argument("--node-ts-animation-path", type=str, default=None)
    p.add_argument(
        "--node-ts-include-virtual",
        action="store_true",
        help="Include virtual nodes in the node time-series animation",
    )
    p.add_argument("--save-sim", action="store_true")
    p.add_argument("--sim-path", type=str, default=None)
    p.add_argument("--load-sim-from-file", type=str, default=None)
    p.add_argument(
        "--save-edges-npz",
        action="store_true",
        help="Also save compressed edge data (T x E x S) per series as series_{i}_edges.npz",
    )

    # View options for optional animation
    p.add_argument("--x-min", type=float, default=None)
    p.add_argument("--x-max", type=float, default=None)
    p.add_argument("--y-min", type=float, default=None)
    p.add_argument("--y-max", type=float, default=None)
    p.add_argument("--azim", type=float, default=None)
    p.add_argument("--elev", type=float, default=None)

    args = p.parse_args()
    # timing + logger
    _t0 = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d-%Hh%Mm%Ss")
    # Prepare timestamped base directory encoding key params (early, for log file)
    base_dir = os.path.join(
        args.output_base_dir,
        f"ts_{stamp}_n{args.num_nodes}_k{args.spatial_res_factor}_T{args.time_steps}_g{args.graph_type}",
    )
    os.makedirs(base_dir, exist_ok=True)
    log_path = os.path.join(base_dir, "run.log")
    logger = logging.getLogger("create_sim_data")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_path)
        sh = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    logger.info("Arguments:\n" + pformat(vars(args)))

    # Determine spatial_steps based on interval length if requested
    if args.spatial_interval_length is not None:
        interval = float(args.spatial_interval_length)
        if interval <= 0:
            raise ValueError("--spatial-interval-length must be positive")
        # Assume all edges have the same length (force_uniform_edge_length in this script)
        L = float(args.edge_length)
        spatial_steps_effective = max(1, int(round(L / interval)))
    else:
        spatial_steps_effective = int(args.spatial_steps)

    # For animations
    x_lim = (
        (args.x_min, args.x_max)
        if args.x_min is not None and args.x_max is not None
        else None
    )
    y_lim = (
        (args.y_min, args.y_max)
        if args.y_min is not None and args.y_max is not None
        else None
    )

    def run_one_series(idx: int, rng):
        t0 = time.perf_counter()
        # Only the first series (idx==0) keeps stdout/stderr; others are silenced
        ctx = contextlib.nullcontext()
        devnull = None
        if idx != 0:
            devnull = open(os.devnull, "w")
            ctx = contextlib.ExitStack()
            ctx.enter_context(contextlib.redirect_stdout(devnull))
            ctx.enter_context(contextlib.redirect_stderr(devnull))
        with ctx:
            # Load or simulate
            if args.load_sim_from_file:
                with open(args.load_sim_from_file, "rb") as f:
                    loaded = pickle.load(f)
                data_list_local = (
                    loaded["data_list"]
                    if isinstance(loaded, dict) and "data_list" in loaded
                    else loaded
                )
            else:
                # Initialize on original edges (no subdivision), then subdivide arrays
                # Step 1: build a no-subdivide graph for init only
                graph_init, A_init, edge_fn_name_init, edge_len_name_init = build_graph(
                    args.num_nodes,
                    seed=args.graph_seed,
                    layout=args.layout,
                    spring_k=args.spring_k,
                    avoid_crossings=args.avoid_crossings,
                    spatial_res_factor=1,
                    graph_type=args.graph_type,
                    gnr_p=args.gnr_p,
                    gnp_p=args.gnp_p,
                    add_virtual_edges=not args.no_virtual_edges,
                    virtual_frac=args.virtual_frac,
                    virtual_match=args.virtual_match,
                    add_virtual_before=not args.no_virtual_before,
                    virtual_before_frac=args.virtual_before_frac,
                    virtual_before_match=args.virtual_before_match,
                    virtual_before_abs=args.virtual_before_abs,
                    virtual_before_count=int(args.virtual_before_count),
                    remove_unconnected=not args.keep_unconnected,
                    edge_length_default=args.edge_length,
                    force_uniform_edge_length=True,
                )
                if idx == 0:
                    try:
                        logger.info(
                            "Number of original edges (no subedges): %d",
                            graph_init.number_of_edges(),
                        )
                    except Exception:
                        pass
                _, edge_lengths_init = sim.get_edge_features_from_graph(
                    graph_init, edge_fn_name_init, edge_len_name_init
                )

                # Step 2: create initial arrays on original edges
                init_arrays = initialization.smooth_random_init(
                    n_edges=len(edge_lengths_init),
                    spatial_steps=spatial_steps_effective,
                    edge_lengths=edge_lengths_init,
                    method=str(getattr(args, "init_method", "fourier")),
                    rng=rng,
                    nonneg=True,
                    scale=1.0,
                    method_kwargs={"max_k": 20, "alpha": 5, "a0": 0.2},
                )
            if (
                args.init_before_subdivide
                and args.spatial_res_factor
                and args.spatial_res_factor > 1
            ):
                # Step 3: rebuild the target graph with requested subdivision and distribute arrays across subedges.
                # Use the same graph_seed so that graph_target has the same
                # base edge structure as graph_init, only with subdivided edges.
                graph_target, A_target, edge_fn_name_t, edge_len_name_t = build_graph(
                    args.num_nodes,
                    seed=args.graph_seed,
                    layout=args.layout,
                    spring_k=args.spring_k,
                    avoid_crossings=args.avoid_crossings,
                    spatial_res_factor=args.spatial_res_factor,
                    graph_type=args.graph_type,
                    gnr_p=args.gnr_p,
                    gnp_p=args.gnp_p,
                    add_virtual_edges=not args.no_virtual_edges,
                    virtual_frac=args.virtual_frac,
                    virtual_match=args.virtual_match,
                    add_virtual_before=not args.no_virtual_before,
                    virtual_before_frac=args.virtual_before_frac,
                    virtual_before_match=args.virtual_before_match,
                    virtual_before_abs=args.virtual_before_abs,
                    virtual_before_count=int(args.virtual_before_count),
                    remove_unconnected=not args.keep_unconnected,
                    edge_length_default=args.edge_length,
                    force_uniform_edge_length=True,
                )
                _, edge_lengths_target = sim.get_edge_features_from_graph(
                    graph_target, edge_fn_name_t, edge_len_name_t
                )

                # Build a stable mapping from each original edge to its subdivided subedges

                # and distribute the initial arrays in the correct target edge order.

                factor = int(args.spatial_res_factor)

                S_total = int(spatial_steps_effective)

                S_sub = int(S_total // factor)

                if S_total % factor != 0:
                    try:
                        logger.warning(
                            "spatial_steps=%d not divisible by spatial_res_factor=%d; using floor=%d bins per subedge",
                            S_total,
                            factor,
                            S_sub,
                        )

                    except Exception:
                        pass

                # Edge order in the init graph (matches init_arrays rows)

                edge_keys_init = tuple(
                    nx.get_edge_attributes(graph_init, edge_len_name_init).keys()
                )

                edge_index_init = {e: i for i, e in enumerate(edge_keys_init)}

                # Edge order in the subdivided target graph (must match simulator order)

                edge_keys_target = tuple(
                    nx.get_edge_attributes(graph_target, edge_len_name_t).keys()
                )

                edge_index_target = {e: i for i, e in enumerate(edge_keys_target)}

                # Helper to trace the unique subdivided chain from u to v

                def _chain_edges_u_to_v(G, u, v):

                    chain = []

                    current = u

                    # Build a subgraph consisting of inserted sub nodes plus terminal v (and start u)

                    allowed_nodes = {
                        n for n, d in G.nodes(data=True) if d.get("is_sub", False)
                    }

                    allowed_nodes.update({u, v})

                    G_allowed = G.subgraph(allowed_nodes).copy()

                    guard = 0

                    while current != v and guard < max(8 * factor, 1):
                        guard += 1

                        succs = list(G.successors(current))

                        nxt = None

                        for s in succs:
                            if s == v:
                                nxt = s

                                break

                            if s in G_allowed and nx.has_path(G_allowed, s, v):
                                nxt = s

                                break

                        if nxt is None:
                            # Fallback to shortest path in the full graph

                            try:
                                sp = nx.shortest_path(G, current, v)

                                if len(sp) >= 2:
                                    nxt = sp[1]

                            except Exception:
                                nxt = None

                        if nxt is None:
                            raise RuntimeError(
                                f"Failed to trace subdivided chain for edge {(u, v)} starting at {current}."
                            )

                        chain.append((current, nxt))

                        current = nxt

                    if current != v:
                        raise RuntimeError(
                            f"Chain terminated before reaching {v} for edge {(u, v)}."
                        )

                    return chain

                # Allocate per-subedge arrays exactly in the target-edge order

                per_subedge_arrays = np.zeros(
                    (len(edge_keys_target), S_sub), dtype=init_arrays.dtype
                )

                # For each original edge, split its array into contiguous segments aligned with the chain order

                for u, v in edge_keys_init:
                    init_idx = edge_index_init[(u, v)]

                    arr = init_arrays[init_idx]

                    chain = _chain_edges_u_to_v(graph_target, u, v)

                    for seg_idx, edge in enumerate(chain):
                        tgt_idx = edge_index_target[edge]

                        start = seg_idx * S_sub

                        stop = start + S_sub

                        seg_arr = arr[start:stop]

                        if seg_arr.shape[0] < S_sub:
                            pad = S_sub - seg_arr.shape[0]

                            if seg_arr.shape[0] == 0:
                                # Segment is completely beyond the available samples;
                                # fall back to a valid index within arr.
                                if arr.size > 0:
                                    # Use the first value if this is before
                                    # or at the start, otherwise use the last
                                    # available value; avoids any out-of-bounds.
                                    fill_val = arr[0] if start <= 0 else arr[-1]
                                else:
                                    fill_val = 0.0

                                seg_arr = np.full((S_sub,), fill_val, dtype=arr.dtype)

                            else:
                                seg_arr = np.pad(seg_arr, (0, pad), mode="edge")

                        per_subedge_arrays[tgt_idx] = seg_arr

                # Sanity checks
                assert per_subedge_arrays.shape[0] == len(edge_lengths_target)
                assert per_subedge_arrays.shape[1] == S_sub

                # Run recurrence using array initialization for subedges
                simulation = sim.graph_adv_sim(
                    graph=graph_target,
                    A_mod=A_target,
                    edge_function_feature_name=edge_fn_name_t,
                    edge_length_feature_name=edge_len_name_t,
                    time_steps=args.time_steps,
                    time_delta=args.time_delta,
                    spatial_steps=spatial_steps_effective / args.spatial_res_factor,
                    velocity_const=1,
                    sampling_steps=args.sampling_steps,
                )
                simulation.initialize_edge_functions(
                    init_mode="arrays",
                    init_kwargs={"arrays": per_subedge_arrays},
                )
                data_list_local = simulation.run()

            else:
                graph_target = graph_init
                A_target = A_init
                edge_fn_name_t = edge_fn_name_init
                edge_len_name_t = edge_len_name_init
                edge_lengths_target = edge_lengths_init
                simulation = sim.graph_adv_sim(
                    graph=graph_target,
                    A_mod=A_target,
                    edge_function_feature_name=edge_fn_name_t,
                    edge_length_feature_name=edge_len_name_t,
                    time_steps=args.time_steps,
                    time_delta=args.time_delta,
                    spatial_steps=spatial_steps_effective,
                    velocity_const=1,
                    sampling_steps=args.sampling_steps,
                )
                simulation.initialize_edge_functions(
                    init_mode="arrays",
                    init_kwargs={"arrays": init_arrays},
                )
                data_list_local = simulation.run()

            if idx != 0 and devnull is not None:
                devnull.flush()
            if args.save_sim:
                sim_path = (
                    args.sim_path
                    if args.sim_path
                    else os.path.join(base_dir, f"series_{idx}_simulation.pkl")
                )
                with open(sim_path, "wb") as f:
                    pickle.dump(
                        {
                            "data_list": data_list_local,
                            "num_nodes": args.num_nodes,
                            "time_steps": len(data_list_local),
                            "spatial_steps": int(data_list_local[0].shape[1]),
                        },
                        f,
                    )
            # Optional: save compressed edges NPZ
            if args.save_edges_npz:
                try:
                    edges_arr = np.stack(data_list_local, axis=0)
                    edges_path = os.path.join(base_dir, f"series_{idx}_edges.npz")
                    np.savez_compressed(
                        edges_path,
                        data=edges_arr,
                        num_edges=int(edges_arr.shape[1]),
                        spatial_steps=int(edges_arr.shape[2]),
                    )
                except Exception:
                    pass

            # Measure nodes
            result_local = measure_nodes_over_time(
                data_list_local,
                graph_target,
                A_target,
                edge_length_attr=edge_len_name_t,
                time_delta=args.time_delta,
                velocity_const=1,
                sampling_steps=args.measurement_sampling,
            )

            # Save nodes npz
            npz_path = os.path.join(base_dir, f"series_{idx}_nodes.npz")
            np.savez(
                npz_path,
                data_all=result_local["data_all"],
                node_ids_all=result_local["node_ids_all"],
                original_node_ids=result_local["original_node_ids"],
                virtual_node_ids=result_local["virtual_node_ids"],
                time_delta=args.time_delta,
            )

            # Optional edge animation
            if args.save_animation:
                # Edge lengths for animation/measurement
                _, edge_lengths = sim.get_edge_features_from_graph(
                    graph_target, edge_fn_name_t, edge_len_name_t
                )
                try:
                    z_min = float(np.min([np.min(frame) for frame in data_list_local]))
                    z_max = float(np.max([np.max(frame) for frame in data_list_local]))
                    z_lims = (min(0.0, z_min), z_max * 1.05 if z_max > 0 else 1.0)
                except Exception:
                    z_lims = (0.0, 12.0)
                anim_path = (
                    args.animation_path
                    if args.animation_path
                    else os.path.join(base_dir, f"series_{idx}_edge_animation.mp4")
                )
                # Adjust stem steps by subdivision factor to keep stems per original edge constant
                _stem_steps_base = int(max(1, int(getattr(args, "stem_steps", 15))))
                _factor = int(max(1, int(getattr(args, "spatial_res_factor", 1))))
                _stem_steps_eff = max(1, _stem_steps_base // _factor)
                viz.create_edge_array_video_animation(
                    data_list=data_list_local,
                    graph=graph_target,
                    edge_lengths=edge_lengths_target,
                    storage_path=anim_path,
                    num_frames=None,
                    z_lims=z_lims,
                    draw_nodes=True,
                    draw_arrows=False,
                    arrow_ms=70.0,
                    show_stems=True,
                    x_lim=x_lim,
                    y_lim=y_lim,
                    view_azim=args.azim,
                    view_elev=args.elev,
                    fps=int(args.fps),
                    stem_steps=_stem_steps_eff,
                    hide_virtual_edges=bool(args.hide_virtual_edges),
                    hide_virtual_before_nodes=bool(args.hide_virtual_before_nodes),
                    hide_virtual_after_nodes=bool(args.hide_virtual_after_nodes),
                    virtual_edge_color=str(getattr(args, "virtual_edge_color", "gold")),
                )

            # Optional node time-series animation
            if args.save_node_ts_animation:
                if args.node_ts_include_virtual:
                    data_nodes = result_local["data_all"]
                    node_ids = result_local["node_ids_all"]
                else:
                    data_nodes = result_local["data_original"]
                    node_ids = result_local["original_node_ids"]
                try:
                    z_min = float(np.min(data_nodes))
                    z_max = float(np.max(data_nodes))
                    node_z_lims = (min(0.0, z_min), z_max * 1.05 if z_max > 0 else 1.0)
                except Exception:
                    node_z_lims = (0.0, 12.0)
                node_anim_path = (
                    args.node_ts_animation_path
                    if args.node_ts_animation_path
                    else os.path.join(base_dir, f"series_{idx}_node_animation.mp4")
                )
                viz.create_node_ts_animation(
                    data_nodes=data_nodes,
                    graph=graph_target,
                    storage_path=node_anim_path,
                    node_ids=node_ids,
                    num_frames=None,
                    z_lims=node_z_lims,
                    bar_dx=0.04,
                    bar_dy=0.04,
                    edge_color="lightgray",
                    bar_color="darkgreen",
                    view_azim=args.azim,
                    view_elev=args.elev,
                    orthographic=True,
                    fps=int(args.fps),
                )
        if idx == 0:
            # Save adjacencies once per run (shared by all series)
            # 1) All nodes (existing behavior)
            adj_path = os.path.join(base_dir, "adjacency.npz")
            if not os.path.exists(adj_path):
                np.savez(adj_path, A=A_target)

            # Prepare node sets
            nodes_all = np.array(sorted(graph_target.nodes()))
            is_virtual_node = np.array(
                [
                    bool(graph_target.nodes[n].get("is_virtual_node", False))
                    for n in nodes_all
                ]
            )

            # mapping node id -> index in nodes_all for fast mask building
            index_of = {n: i for i, n in enumerate(nodes_all)}

            # 2) Original nodes only (exclude virtual nodes)
            keep_orig = ~is_virtual_node
            if keep_orig.any():
                nodes_orig = nodes_all[keep_orig]
                sub_orig = graph_target.subgraph(nodes_orig).copy()
                A_orig = nx.adjacency_matrix(sub_orig).toarray().astype(np.float32)
                np.savez(
                    os.path.join(base_dir, "adjacency_original.npz"),
                    A=A_orig,
                    node_ids=nodes_orig,
                )

            # 3) Nodes excluding any node that lies on a virtual edge
            nodes_on_virtual_edges = set()
            for u, v, data in graph_target.edges(data=True):
                if bool(data.get("is_virtual_edge", False)):
                    nodes_on_virtual_edges.add(u)
                    nodes_on_virtual_edges.add(v)
            mask_no_ve_nodes = np.array(
                [n not in nodes_on_virtual_edges for n in nodes_all]
            )
            if mask_no_ve_nodes.any():
                nodes_no_ve = nodes_all[mask_no_ve_nodes]
                sub_no_ve = graph_target.subgraph(nodes_no_ve).copy()
                A_no_ve = nx.adjacency_matrix(sub_no_ve).toarray().astype(np.float32)
                np.savez(
                    os.path.join(base_dir, "adjacency_no_virtual_edge_nodes.npz"),
                    A=A_no_ve,
                    node_ids=nodes_no_ve,
                )
        runtime = time.perf_counter() - t0
        return {"idx": idx, "runtime": runtime, "npz_path": npz_path}

    # Execute series: directly or with Dask
    runtime_map = {}
    completed = 0
    total = args.num_series
    sg = np.random.SeedSequence(args.ts_seed)
    rngs = [Generator(PCG64(s)) for s in sg.spawn(args.num_series)]
    if args.num_series == 1:
        res = run_one_series(0, rngs[0])
        runtime_map[str(res["idx"])] = res["runtime"]
        completed = 1
        logger.info(
            f"Progress {completed:03d}/{total:03d} elapsed {time.perf_counter() - _t0:.2f}s"
        )
    else:
        client = Client(
            n_workers=args.num_workers, threads_per_worker=args.threads_per_worker
        )
        futures = [
            client.submit(run_one_series, i, rngs[i], pure=False) for i in range(total)
        ]
        # Log progress only from this main process (acts as 'first worker' logger)
        for fut in as_completed(futures):
            try:
                res = fut.result()
                runtime_map[str(res["idx"])] = res["runtime"]
            except Exception as e:
                logger.error(f"Series future failed: {e}")
            completed += 1
            logger.info(
                f"Progress {completed:03d}/{total:03d} elapsed {time.perf_counter() - _t0:.2f}s"
            )
    # Store runtimes
    try:
        with open(os.path.join(base_dir, "series_runtimes.json"), "w") as f:
            json.dump(runtime_map, f, indent=2)
    except Exception:
        pass
    logger.info(f"Completed in {time.perf_counter() - _t0:.3f}s")


if __name__ == "__main__":
    main()
