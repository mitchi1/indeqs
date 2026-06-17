import argparse
import os
import pickle
import time
from pprint import pformat

import numpy as np
import networkx as nx

import graph_diff_eq.traffic_advection_simulation as sim
import graph_diff_eq.visualization as viz
import graph_diff_eq.initialization as initialization

from scripts.create_graph_animation import build_graph


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate a single traffic advection time series on a random graph "
            "and save every frame as PNG and PDF in an output directory."
        )
    )
    # Graph generation options (mirrors create_sim_data)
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

    # Simulation controls (mirrors create_sim_data)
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
        help="Number of time series to generate in parallel (ignored; this script always uses one series).",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Dask workers (unused here; single-series, in-process).",
    )
    p.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        help="Threads per Dask worker (unused here).",
    )

    # Output and view controls
    p.add_argument(
        "--base-dir",
        type=str,
        default="./outputs",
        help="Base directory for simulations if saving them (timestamped subfolder). Not required for frames.",
    )
    p.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Unused placeholder for compatibility with create_sim_data.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="./outputs/frames",
        help="Directory where all PNG/PDF frames for the single time series are stored.",
    )
    p.add_argument("--save-animation", action="store_true")
    p.add_argument("--animation-path", type=str, default=None)
    p.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second (kept for compatibility; not used here).",
    )
    p.add_argument(
        "--stem-steps",
        type=int,
        default=16,
        help="Number of stem samples per edge in animation (used in 3D frame plots).",
    )
    p.add_argument(
        "--hide-virtual-edges",
        action="store_true",
        help="Hide virtual edges only in the visualization (still present in simulation).",
    )
    p.add_argument(
        "--hide-virtual-before-nodes",
        action="store_true",
        help="Hide virtual nodes on the incoming chains before sources in the visualization.",
    )
    p.add_argument(
        "--hide-virtual-after-nodes",
        action="store_true",
        help="Hide virtual nodes on the outgoing chains after sinks in the visualization.",
    )
    p.add_argument(
        "--save-node-ts-animation",
        action="store_true",
        help="Compatibility flag; not used here.",
    )
    p.add_argument("--node-ts-animation-path", type=str, default=None)
    p.add_argument(
        "--node-ts-include-virtual",
        action="store_true",
        help="Compatibility flag; not used here.",
    )
    p.add_argument("--save-sim", action="store_true")
    p.add_argument("--sim-path", type=str, default=None)
    p.add_argument("--load-sim-from-file", type=str, default=None)
    p.add_argument(
        "--save-edges-npz",
        action="store_true",
        help="Also save compressed edge data (T x E x S) as series_edges.npz in the output directory.",
    )

    # View options for static frames
    p.add_argument("--x-min", type=float, default=None)
    p.add_argument("--x-max", type=float, default=None)
    p.add_argument("--y-min", type=float, default=None)
    p.add_argument("--y-max", type=float, default=None)
    p.add_argument("--azim", type=float, default=None)
    p.add_argument("--elev", type=float, default=None)
    p.add_argument(
        "--virtual-edge-color",
        type=str,
        default="gold",
        help="Color to use for virtual edges in the 3D edge frames.",
    )

    return p.parse_args()


def _compute_spatial_steps_effective(args: argparse.Namespace) -> int:
    if args.spatial_interval_length is not None:
        interval = float(args.spatial_interval_length)
        if interval <= 0:
            raise ValueError("--spatial-interval-length must be positive")
        L = float(args.edge_length)
        return max(1, int(round(L / interval)))
    return int(args.spatial_steps)


def _build_graph_and_simulate_single_series(args: argparse.Namespace):
    # Build graph (no subdivision for init)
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
    _, edge_lengths_init = sim.get_edge_features_from_graph(
        graph_init, edge_fn_name_init, edge_len_name_init
    )

    spatial_steps_effective = _compute_spatial_steps_effective(args)

    # Initialize arrays on original edges
    rng = np.random.default_rng(args.ts_seed)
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

    # Optionally subdivide edges and map arrays to subedges (same logic as create_sim_data)
    if (
        args.init_before_subdivide
        and args.spatial_res_factor
        and args.spatial_res_factor > 1
    ):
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

        # Map each original edge to its subdivided chain; reuse helper logic from create_sim_data
        def trace_subdivided_chain(G: nx.DiGraph, u: int, v: int, factor: int):
            if factor <= 1:
                return [(u, v)]
            chain = []
            current = u
            allowed_nodes = {n for n, d in G.nodes(data=True) if d.get("is_sub", False)}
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

        factor = int(args.spatial_res_factor)
        S_sub = int(spatial_steps_effective / factor)
        per_subedge_arrays = np.zeros((len(edge_lengths_target), S_sub), dtype=float)

        edge_index_init = {e: i for i, e in enumerate(graph_init.edges())}
        edge_index_target = {e: i for i, e in enumerate(graph_target.edges())}

        for (u, v), idx_init in edge_index_init.items():
            chain = trace_subdivided_chain(graph_target, u, v, factor)
            arr = init_arrays[idx_init]
            splits = np.array_split(arr, factor)
            for tgt_idx, (_, w) in enumerate(chain):
                key = (
                    (u, w)
                    if (u, w) in edge_index_target
                    else (chain[tgt_idx][0], chain[tgt_idx][1])
                )
                j = edge_index_target.get(key)
                if j is None:
                    continue
                seg_arr = splits[min(tgt_idx, len(splits) - 1)]
                per_subedge_arrays[j] = seg_arr

        spatial_steps_sim = int(spatial_steps_effective / factor)
        simulation = sim.graph_adv_sim(
            graph=graph_target,
            A_mod=A_target,
            edge_function_feature_name=edge_fn_name_t,
            edge_length_feature_name=edge_len_name_t,
            time_steps=args.time_steps,
            time_delta=args.time_delta,
            spatial_steps=spatial_steps_sim,
            velocity_const=1,
            sampling_steps=args.sampling_steps,
        )
        simulation.initialize_edge_functions(
            init_mode="arrays",
            init_kwargs={"arrays": per_subedge_arrays},
        )
        data_list = simulation.run()
        graph_used = graph_target
        edge_lengths_used = edge_lengths_target

    else:
        graph_used = graph_init
        A_used = A_init
        edge_fn_name_t = edge_fn_name_init
        edge_len_name_t = edge_len_name_init
        simulation = sim.graph_adv_sim(
            graph=graph_used,
            A_mod=A_used,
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
        data_list = simulation.run()
        _, edge_lengths_used = sim.get_edge_features_from_graph(
            graph_used, edge_fn_name_t, edge_len_name_t
        )

    return graph_used, edge_lengths_used, data_list


def main() -> None:
    args = _parse_args()
    _t0 = time.perf_counter()
    print("[create_frames] Arguments:\n" + pformat(vars(args)))

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Either load an existing simulation or run a new one (single series)
    if args.load_sim_from_file:
        with open(args.load_sim_from_file, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict) and "data_list" in loaded:
            data_list = loaded["data_list"]
        else:
            data_list = loaded
        # We still need the graph to plot; rebuild it with the same parameters
        graph, A_mod, edge_fn_name, edge_len_name = build_graph(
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
        _, edge_lengths = sim.get_edge_features_from_graph(
            graph, edge_fn_name, edge_len_name
        )
    else:
        graph, edge_lengths, data_list = _build_graph_and_simulate_single_series(args)

    # Optionally save compressed edges NPZ for this single series
    if args.save_edges_npz:
        try:
            edges_arr = np.stack(data_list, axis=0)
            edges_path = os.path.join(args.output_dir, "series_edges.npz")
            np.savez_compressed(
                edges_path,
                data=edges_arr,
                num_edges=int(edges_arr.shape[1]),
                spatial_steps=int(edges_arr.shape[2]),
            )
        except Exception as e:
            print(f"[create_frames] Failed to save edges npz: {e}")

    # Compute z-lims from data
    try:
        z_min = float(np.min([np.min(frame) for frame in data_list]))
        z_max = float(np.max([np.max(frame) for frame in data_list]))
        z_lims = (min(0.0, z_min), z_max * 1.05 if z_max > 0 else 1.0)
    except Exception:
        z_lims = (0.0, 12.0)

    # Build x/y limits tuples if both bounds are provided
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

    # Create a figure/axis once and reuse for all frames
    import matplotlib.pyplot as plt  # Local import to avoid unused warning if script is imported

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_zlim(*z_lims)

    num_frames = len(data_list)
    for t in range(num_frames):
        ax.clear()
        viz.plot_3d_edge_arrays(
            edge_arrays=data_list[t],
            graph=graph,
            edge_lengths=edge_lengths,
            file_path=None,
            create_new_figure_bool=False,
            previous_ax=ax,
            z_lims=z_lims,
            draw_arrows=False,
            draw_nodes=True,
            show_stems=True,
            x_lim=x_lim,
            y_lim=y_lim,
            view_azim=args.azim,
            view_elev=args.elev,
            hide_virtual_edges=args.hide_virtual_edges,
            hide_virtual_before_nodes=args.hide_virtual_before_nodes,
            hide_virtual_after_nodes=args.hide_virtual_after_nodes,
            stem_steps=args.stem_steps,
            virtual_edge_color=str(getattr(args, "virtual_edge_color", "gold")),
        )
        png_path = os.path.join(args.output_dir, f"frame_{t:04d}.png")
        pdf_path = os.path.join(args.output_dir, f"frame_{t:04d}.pdf")
        fig.savefig(png_path, dpi=200, bbox_inches="tight")
        fig.savefig(pdf_path, dpi=200, bbox_inches="tight")

    print(
        f"[create_frames] Saved {num_frames} frames to {args.output_dir} in "
        f"{time.perf_counter() - _t0:.3f}s"
    )


if __name__ == "__main__":
    main()
