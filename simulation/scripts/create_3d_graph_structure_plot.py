import argparse
import os

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from scripts.create_graph_animation import build_graph


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a static 3D visualization of the graph structure used for "
            "traffic advection simulations. Only the graph topology is plotted, "
            "with nodes labeled by their integer indices."
        )
    )

    # Graph generation options (mirrors create_sim_data / create_graph_animation)
    parser.add_argument("--num-nodes", "-n", type=int, default=50)
    parser.add_argument("--graph-seed", type=int, default=1337)
    parser.add_argument(
        "--layout",
        choices=["river", "bfs", "spring", "spring_weights", "planar", "kamada"],
        default="river",
        help="Node layout; same semantics as scripts.create_graph_animation.",
    )
    parser.add_argument("--spring-k", type=float, default=None)
    parser.add_argument("--avoid-crossings", action="store_true")
    parser.add_argument("--spatial-res-factor", type=int, default=1)
    parser.add_argument("--graph-type", choices=["gnr", "gnp"], default="gnr")
    parser.add_argument("--gnp-p", type=float, default=0.3)
    parser.add_argument("--gnr-p", type=float, default=0.0)
    parser.add_argument("--keep-unconnected", action="store_true")
    parser.add_argument(
        "--edge-length",
        type=float,
        default=90.0,
        help="Base edge length before any subdivision.",
    )

    # Virtual edges controls
    parser.add_argument("--no-virtual-edges", action="store_true")
    parser.add_argument("--virtual-frac", type=float, default=0.3)
    parser.add_argument("--virtual-match", action="store_true")
    parser.add_argument("--no-virtual-before", action="store_true")
    parser.add_argument("--virtual-before-frac", type=float, default=0.3)
    parser.add_argument("--virtual-before-match", action="store_true")
    parser.add_argument(
        "--virtual-before-abs",
        type=float,
        default=None,
        help="Absolute length for incoming virtual edges at sources (if set).",
    )
    parser.add_argument(
        "--virtual-before-count",
        type=int,
        default=1,
        help="Number of chained virtual edges before each source.",
    )

    # Compatibility arguments (parsed but unused here, so run_graph_structure.sh
    # can mirror run_adv_sim.sh without modification).
    parser.add_argument("--init-before-subdivide", action="store_true")
    parser.add_argument("--ts-seed", type=int, default=0)
    parser.add_argument("--num-series", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--time-steps", type=int, default=50)
    parser.add_argument("--time-delta", type=float, default=1.0)
    parser.add_argument("--sampling-steps", type=int, default=1000)
    parser.add_argument("--measurement-sampling", type=int, default=1000)
    parser.add_argument(
        "--spatial-interval-length",
        type=float,
        default=None,
        help="Accepted for compatibility with run_adv_sim.sh; ignored here.",
    )
    parser.add_argument(
        "--spatial-steps",
        type=int,
        default=50,
        help="Accepted for compatibility with other scripts; ignored here.",
    )

    # View / plotting options
    parser.add_argument("--x-min", type=float, default=None)
    parser.add_argument("--x-max", type=float, default=None)
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument(
        "--hide-virtual-edges",
        action="store_true",
        help="Hide edges marked as virtual (is_virtual_edge=True).",
    )
    parser.add_argument(
        "--hide-virtual-before-nodes",
        action="store_true",
        help="Hide nodes belonging to incoming virtual chains before sources.",
    )
    parser.add_argument(
        "--hide-virtual-after-nodes",
        action="store_true",
        help="Hide nodes belonging to outgoing virtual chains after sinks.",
    )
    parser.add_argument(
        "--node-size",
        type=float,
        default=30.0,
        help="Base marker size for original nodes.",
    )
    parser.add_argument(
        "--label-offset-z",
        type=float,
        default=0.01,
        help="Vertical offset for node index labels above the XY plane.",
    )

    # Output control
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help=(
            "Path to save the PNG. Defaults to "
            "outputs/graph_structure_3d_n{num_nodes}.png"
        ),
    )

    return parser.parse_args()


def _plot_graph_structure_3d(
    ax,
    graph: nx.DiGraph,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    azim: float | None = None,
    elev: float | None = None,
    hide_virtual_edges: bool = False,
    hide_virtual_before_nodes: bool = False,
    hide_virtual_after_nodes: bool = False,
    node_size: float = 30.0,
    label_offset_z: float = 0.02,
) -> None:
    # Collect visible nodes and coordinates
    xs_orig, ys_orig, zs_orig = [], [], []
    xs_sub, ys_sub, zs_sub = [], [], []
    coords: dict[int, tuple[float, float]] = {}
    node_records: list[tuple[int, float, float, bool]] = []

    for nid, data in graph.nodes(data=True):
        if "long" not in data or "lat" not in data:
            continue

        is_sub = bool(data.get("is_sub", False))
        is_virtual_node = bool(data.get("is_virtual_node", False))

        # Match the before/after semantics used in graph_diff_eq.visualization
        is_before = bool(data.get("is_virtual_before", False)) or (
            is_virtual_node
            and any(
                graph.nodes.get(nbr, {}).get("is_virtual_before", False)
                for nbr in graph.successors(nid)
            )
        )
        is_after = bool(data.get("is_virtual_after", False)) or (
            is_virtual_node
            and any(
                graph.nodes.get(nbr, {}).get("is_virtual_after", False)
                for nbr in graph.predecessors(nid)
            )
        )

        if hide_virtual_before_nodes and is_before:
            continue
        if hide_virtual_after_nodes and is_after:
            continue

        x = float(data["long"])
        y = float(data["lat"])
        z = 0.0

        coords[nid] = (x, y)
        node_records.append((nid, x, y, is_sub))
        if is_sub:
            xs_sub.append(x)
            ys_sub.append(y)
            zs_sub.append(z)
        else:
            xs_orig.append(x)
            ys_orig.append(y)
            zs_orig.append(z)

    if not node_records:
        return

    # Draw edges on the XY plane
    for u, v, edata in graph.edges(data=True):
        if hide_virtual_edges and bool(edata.get("is_virtual_edge", False)):
            continue
        if u not in coords or v not in coords:
            continue
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        ax.plot(
            [x0, x1],
            [y0, y1],
            [0.0, 0.0],
            color="lightgray",
            linewidth=1.0,
        )

    # Draw nodes (original vs subdivided/virtual)
    if xs_orig:
        ax.scatter(
            xs_orig,
            ys_orig,
            zs_orig,
            s=node_size,
            c="royalblue",
            depthshade=False,
        )
    if xs_sub:
        ax.scatter(
            xs_sub,
            ys_sub,
            zs_sub,
            s=max(1.0, 0.7 * float(node_size)),
            c="darkgray",
            depthshade=False,
        )

    # Determine XY limits (equal scaling by default)
    xs_all = np.array([rec[1] for rec in node_records], dtype=float)
    ys_all = np.array([rec[2] for rec in node_records], dtype=float)
    x_min_auto = float(xs_all.min())
    x_max_auto = float(xs_all.max())
    y_min_auto = float(ys_all.min())
    y_max_auto = float(ys_all.max())

    if x_min is None or x_max is None or y_min is None or y_max is None:
        x_c = 0.5 * (x_min_auto + x_max_auto)
        y_c = 0.5 * (y_min_auto + y_max_auto)
        span = max(x_max_auto - x_min_auto, y_max_auto - y_min_auto)
        span = float(max(span, 1e-9))
        # Add a small margin
        span *= 1.05
        x_min_final = x_c - span / 2.0
        x_max_final = x_c + span / 2.0
        y_min_final = y_c - span / 2.0
        y_max_final = y_c + span / 2.0
        if x_min is not None and x_max is not None:
            x_min_final, x_max_final = x_min, x_max
        if y_min is not None and y_max is not None:
            y_min_final, y_max_final = y_min, y_max
    else:
        x_min_final, x_max_final = x_min, x_max
        y_min_final, y_max_final = y_min, y_max

    ax.set_xlim(x_min_final, x_max_final)
    ax.set_ylim(y_min_final, y_max_final)

    # Camera and aspect
    az = azim if azim is not None else -47.0
    el = elev if elev is not None else 60.0
    try:
        ax.view_init(azim=az, elev=el)
    except Exception:
        pass

    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass

    # Reasonable z-limits (small extent around the labels)
    if label_offset_z <= 0:
        label_offset_z = 0.01
    z_max = max(0.05, 1.5 * float(label_offset_z))
    ax.set_zlim(0.0, z_max)

    # Label nodes with their indices
    for nid, x, y, is_sub in node_records:
        ax.text(
            x,
            y,
            float(label_offset_z),
            str(nid),
            fontsize=8,
            ha="center",
            va="bottom",
        )


def _get_non_source_non_intermediate_nodes(graph: nx.DiGraph) -> list[int]:
    """
    Return node indices (sorted) that
    - have no incoming virtual edges, and
    - are not intermediate subdivision nodes (added purely by spatial resolution).
    """
    # Track which nodes have at least one incoming virtual edge
    has_incoming_virtual: dict[int, bool] = {int(n): False for n in graph.nodes()}
    for u, v, data in graph.edges(data=True):
        if bool(data.get("is_virtual_edge", False)):
            has_incoming_virtual[int(v)] = True

    selected: list[int] = []
    for nid, data in graph.nodes(data=True):
        nid_int = int(nid)
        is_sub = bool(data.get("is_sub", False))
        is_virtual_node = bool(data.get("is_virtual_node", False))
        # Intermediate nodes are subdivision nodes that are not virtual measurement nodes
        is_intermediate = is_sub and not is_virtual_node
        # Nodes of interest: no incoming virtual edges, at least one incoming edge,
        # and not intermediate
        has_incoming_virt = has_incoming_virtual.get(nid_int, False)
        in_deg = int(graph.in_degree(nid))
        if (not has_incoming_virt) and (not is_intermediate) and in_deg > 0:
            selected.append(nid_int)

    return sorted(selected)


def main() -> None:
    args = _parse_args()

    # Build graph matching the conventions of create_sim_data / create_graph_animation
    graph, A_mod, edge_function_feature_name, edge_length_feature_name = build_graph(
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

    # Compute and print node indices of interest
    nodes_of_interest = _get_non_source_non_intermediate_nodes(graph)
    if nodes_of_interest:
        print(",".join(str(n) for n in nodes_of_interest))
    else:
        print("")

    # Create 3D plot of graph structure only
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    _plot_graph_structure_3d(
        ax=ax,
        graph=graph,
        x_min=args.x_min,
        x_max=args.x_max,
        y_min=args.y_min,
        y_max=args.y_max,
        azim=args.azim,
        elev=args.elev,
        hide_virtual_edges=args.hide_virtual_edges,
        hide_virtual_before_nodes=args.hide_virtual_before_nodes,
        hide_virtual_after_nodes=args.hide_virtual_after_nodes,
        node_size=args.node_size,
        label_offset_z=args.label_offset_z,
    )

    # Determine output path
    if args.output_path is None:
        os.makedirs("outputs", exist_ok=True)
        output_path = os.path.join(
            "outputs",
            f"graph_structure_3d_n{args.num_nodes}_k{args.spatial_res_factor}.png",
        )
    else:
        output_path = args.output_path
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    plt.savefig(output_path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
