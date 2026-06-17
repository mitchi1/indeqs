import argparse
import os
import pickle
import time
from pprint import pformat

import networkx as nx
import numpy as np
from typing import Optional, Dict, Tuple

import graph_diff_eq.visualization as viz
import graph_diff_eq.traffic_advection_simulation as sim


def _river_layout(
    G: nx.DiGraph, hspread: float = 1.0, vspace: float = 1.0, jitter: float = 0.05
) -> Dict:
    """Create a layered 'river-like' layout for a DAG.
    Nodes are placed by distance to sink(s) along the edge direction.
    """
    # Identify sinks (out-degree == 0)
    sinks = [n for n in G.nodes if G.out_degree(n) == 0]
    if not sinks:
        # Fallback to spring if no sinks are found
        return nx.spring_layout(G.to_undirected())

    # Compute shortest path distance to the nearest sink (in directed sense)
    GR = G.reverse(copy=False)
    dist = {}
    for s in sinks:
        lengths = nx.single_source_shortest_path_length(GR, s)
        for n, d in lengths.items():
            dist[n] = min(dist.get(n, d), d)

    # Group nodes by layer
    layers = {}
    for n, d in dist.items():
        layers.setdefault(d, []).append(n)
    max_width = max(len(v) for v in layers.values()) if layers else 1

    pos = {}
    rng = np.random.default_rng(42)
    for layer, nodes in layers.items():
        m = len(nodes)
        # Spread horizontally with width proportional to the busiest layer
        width = hspread * max_width
        xs = np.linspace(-width / 2.0, width / 2.0, m) if m > 1 else np.array([0.0])
        for x, n in zip(xs, nodes):
            pos[n] = (
                float(x + rng.normal(scale=jitter)),
                float(-layer * vspace + rng.normal(scale=jitter)),
            )
    return pos


def _planarize_digraph(G: nx.DiGraph) -> Tuple[nx.DiGraph, Dict]:
    """Greedily build a planar subgraph (ignoring direction), then project back to a DiGraph.
    Returns the directed planar subgraph and a planar (crossing-free) layout.
    """
    UG = G.to_undirected()
    P = nx.Graph()
    P.add_nodes_from(UG.nodes())
    # Greedily add edges if planarity is preserved
    for u, v in UG.edges():
        P.add_edge(u, v)
        if not nx.check_planarity(P, counterexample=False)[0]:
            P.remove_edge(u, v)
    # Create directed subgraph by keeping edges whose undirected counterpart survived
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v in G.edges():
        if P.has_edge(u, v) or P.has_edge(v, u):
            H.add_edge(u, v)
    # Planar layout for P; reuse for H
    pos = nx.planar_layout(P)
    return H, pos


def _remove_unconnected_nodes(G: nx.DiGraph) -> nx.DiGraph:
    """Remove nodes with zero in-degree and out-degree."""
    H = G.copy()
    try:
        isolates = list(nx.isolates(H))
    except Exception:
        isolates = [n for n in H.nodes if H.in_degree(n) + H.out_degree(n) == 0]
    if isolates:
        H.remove_nodes_from(isolates)
    return H


def _bfs_layout(
    G: nx.DiGraph, hspread: float = 1.0, vspace: float = 1.0, jitter: float = 0.05
) -> Dict:
    """Place nodes in layers by BFS distance from sources (in-degree == 0).

    - Horizontal position spreads nodes in the same layer across X with mild jitter.
    - Vertical position increases with BFS layer index (layer 0 at y=0).
    - If no sources exist, falls back to a spring layout.
    """
    # Identify sources (in-degree == 0)
    sources = [n for n in G.nodes if G.in_degree(n) == 0]
    if not sources:
        # Fallback for graphs without clear sources
        return nx.spring_layout(G.to_undirected())

    # Compute shortest path distance from any source along edge direction
    dist: Dict = {}
    for s in sources:
        lengths = nx.single_source_shortest_path_length(G, s)
        for n, d in lengths.items():
            dist[n] = min(dist.get(n, d), d)

    # Any nodes not reached by any source get assigned to a new deepest layer based on
    # undirected distances to keep them visible
    unreached = [n for n in G.nodes if n not in dist]
    if unreached:
        Gud = G.to_undirected()
        # Start from all reached nodes if any, else pick an arbitrary node
        seeds = (
            list(dist.keys())
            if dist
            else ([next(iter(G.nodes))] if G.number_of_nodes() else [])
        )
        for u in unreached:
            # Attempt to connect via undirected graph
            try:
                lengths = nx.single_source_shortest_path_length(Gud, u)
                # Place unreached nodes just after the max reached layer, maintaining component order
                base = (max(dist.values()) + 1) if dist else 0
                dist[u] = base
            except Exception:
                dist[u] = 0

    # Group by layer
    layers: Dict[int, list] = {}
    for n, d in dist.items():
        layers.setdefault(int(d), []).append(n)
    max_width = max(len(v) for v in layers.values()) if layers else 1

    pos: Dict = {}
    rng = np.random.default_rng(43)
    for layer, nodes in sorted(layers.items()):
        m = len(nodes)
        width = hspread * max_width
        xs = np.linspace(-width / 2.0, width / 2.0, m) if m > 1 else np.array([0.0])
        for x, n in zip(xs, nodes):
            pos[n] = (
                float(x + rng.normal(scale=jitter)),
                float(layer * vspace + rng.normal(scale=jitter)),
            )
    return pos


def _add_virtual_edges_for_measurement(
    G: nx.DiGraph,
    edge_length_attr: str = "edge_length",
    extension_frac: float = 0.3,
    match_previous: bool = False,
    add_before_sources: bool = True,
    before_extension_frac: float = 0.3,
    before_match: bool = False,
    before_abs_len: Optional[float] = None,
    before_count: int = 1,
) -> nx.DiGraph:
    """Add a short outgoing virtual edge from sink nodes (out_degree==0) to enable
    downstream measurements. New edges are tagged with 'is_virtual_edge'=True and
    new nodes inherit coordinates by extending the last incoming direction.
    """
    if G.number_of_nodes() == 0:
        return G
    H = G.copy()
    # Determine baseline lengths in attribute space and XY space
    attr_lengths = list(nx.get_edge_attributes(H, edge_length_attr).values())
    base_len_attr = float(np.median(attr_lengths)) if attr_lengths else 90.0
    xy_lengths = []
    for a, b in H.edges():
        ax = float(H.nodes[a].get("long", 0.0))
        ay = float(H.nodes[a].get("lat", 0.0))
        bx = float(H.nodes[b].get("long", 0.0))
        by = float(H.nodes[b].get("lat", 0.0))
        xy_lengths.append(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
    base_len_xy = float(np.median(xy_lengths)) if xy_lengths else 1.0
    next_id = (
        max(H.nodes) + 1 if len(H) > 0 and isinstance(next(iter(H.nodes)), int) else 0
    )
    # Add outgoing virtual edges for sinks
    for u in list(H.nodes()):
        if H.out_degree(u) == 0:
            # Choose a direction based on any predecessor; fallback to +x
            ux = float(H.nodes[u].get("long", 0.0))
            uy = float(H.nodes[u].get("lat", 0.0))
            preds = list(H.predecessors(u))
            if preds:
                p = preds[0]
                px = float(H.nodes[p].get("long", 0.0))
                py = float(H.nodes[p].get("lat", 0.0))
                dx, dy = ux - px, uy - py
                norm = (dx**2 + dy**2) ** 0.5
                if norm < 1e-12:
                    dx, dy = 1.0, 0.0
                else:
                    dx, dy = dx / norm, dy / norm
                local_len_xy = norm
                # attribute length of incoming edge if available
                if H.has_edge(p, u) and edge_length_attr in H.edges[p, u]:
                    local_len_attr = float(H.edges[p, u][edge_length_attr])
                else:
                    local_len_attr = base_len_attr
            else:
                dx, dy = 1.0, 0.0
                local_len_xy = base_len_xy
                local_len_attr = base_len_attr
            # Extension length: match previous segment exactly or take a fraction of it
            if match_previous:
                ext_len_xy = local_len_xy
                ext_len_attr = local_len_attr
            else:
                ext_len_xy = extension_frac * local_len_xy
                ext_len_attr = extension_frac * local_len_attr

            vx = ux + dx * ext_len_xy
            vy = uy + dy * ext_len_xy
            new_node = next_id
            next_id += 1
            H.add_node(
                new_node,
                **{
                    "lat": vy,
                    "long": vx,
                    "is_sub": True,
                    "is_virtual_node": True,
                    "is_virtual_after": True,
                },
            )
            H.add_edge(
                u, new_node, **{edge_length_attr: ext_len_attr, "is_virtual_edge": True}
            )
    # Add incoming virtual edges for sources (optional)
    if add_before_sources:
        for u in list(H.nodes()):
            if H.in_degree(u) == 0 and H.out_degree(u) > 0:
                ux = float(H.nodes[u].get("long", 0.0))
                uy = float(H.nodes[u].get("lat", 0.0))
                succs = list(H.successors(u))
                s = succs[0]
                sx = float(H.nodes[s].get("long", 0.0))
                sy = float(H.nodes[s].get("lat", 0.0))
                dx, dy = sx - ux, sy - uy
                norm = (dx**2 + dy**2) ** 0.5
                if norm < 1e-12:
                    dx, dy = 1.0, 0.0
                    local_len_xy = base_len_xy
                else:
                    dx, dy = dx / norm, dy / norm
                    local_len_xy = norm
                if H.has_edge(u, s) and edge_length_attr in H.edges[u, s]:
                    local_len_attr = float(H.edges[u, s][edge_length_attr])
                else:
                    local_len_attr = base_len_attr
                # Determine desired extension length for before-source virtual edge (per segment)
                if before_abs_len is not None:
                    ext_len_attr = float(before_abs_len)
                    if local_len_attr > 0:
                        ext_len_xy = ext_len_attr * (local_len_xy / local_len_attr)
                    elif base_len_attr > 0:
                        ext_len_xy = ext_len_attr * (base_len_xy / base_len_attr)
                    else:
                        ext_len_xy = ext_len_attr
                elif before_match:
                    ext_len_xy = local_len_xy
                    ext_len_attr = local_len_attr
                else:
                    ext_len_xy = before_extension_frac * local_len_xy
                    ext_len_attr = before_extension_frac * local_len_attr

                # Create a chain of 'before_count' incoming virtual edges forming a line
                prev_target = u
                cur_x, cur_y = ux, uy
                for _ in range(max(1, int(before_count))):
                    vx = cur_x - dx * ext_len_xy
                    vy = cur_y - dy * ext_len_xy
                    new_node = next_id
                    next_id += 1
                    H.add_node(
                        new_node,
                        **{
                            "lat": vy,
                            "long": vx,
                            "is_sub": True,
                            "is_virtual_node": True,
                            "is_virtual_before": True,
                        },
                    )
                    H.add_edge(
                        new_node,
                        prev_target,
                        **{edge_length_attr: ext_len_attr, "is_virtual_edge": True},
                    )
                    # Advance the chain
                    prev_target = new_node
                    cur_x, cur_y = vx, vy
    return H


def build_graph(
    n_nodes: int,
    seed: int = 0,
    layout: str = "river",
    spring_k: Optional[float] = None,
    avoid_crossings: bool = False,
    spatial_res_factor: int = 1,
    graph_type: str = "gnr",
    gnr_p: float = 0.0,
    gnp_p: float = 0.3,
    add_virtual_edges: bool = True,
    virtual_frac: float = 0.3,
    virtual_match: bool = False,
    add_virtual_before: bool = True,
    virtual_before_frac: float = 0.3,
    virtual_before_match: bool = False,
    virtual_before_abs: Optional[float] = None,
    virtual_before_count: int = 1,
    remove_unconnected: bool = True,
    edge_length_default: float = 90.0,
    force_uniform_edge_length: bool = False,
):
    """Construct a toy graph with coordinates and optional edge subdivision.

    graph_type: 'gnr' for growing-network-with-redirection, 'gnp' for Erdős–Rényi.
    """
    # Create directed graph according to selected generator
    if graph_type == "gnp":
        graph = nx.gnp_random_graph(n=n_nodes, p=gnp_p, directed=True, seed=seed)
    else:
        graph = nx.gnr_graph(n_nodes, gnr_p, seed=seed)

    # Optionally drop isolates early
    if remove_unconnected:
        graph = _remove_unconnected_nodes(graph)

    # Optionally planarize to avoid crossings entirely
    if avoid_crossings:
        graph, pos = _planarize_digraph(graph)
        # Remove nodes that became isolated after planarization
        if remove_unconnected:
            graph = _remove_unconnected_nodes(graph)
            # Filter positions to remaining nodes
            pos = {n: p for n, p in pos.items() if n in graph}
    else:
        # Add 2D coordinates with configurable layout
        G_ud = graph.to_undirected()
        if layout == "river":
            pos = _river_layout(graph, hspread=1.5, vspace=1.0, jitter=0.02)
        elif layout == "bfs":
            # Breadth-first layering from sources
            pos = _bfs_layout(graph, hspread=1.5, vspace=1.0, jitter=0.02)
        elif layout == "spring_weights":
            # Use inverse edge lengths as weights for spring layout
            # Build an undirected copy for weighted layout
            H = G_ud.copy()
            # Determine edge lengths if present; otherwise fall back to edge_length_default
            edge_len_attr = "edge_length"
            eps = 1e-12
            for u, v in H.edges():
                L = None
                try:
                    if graph.has_edge(u, v) and edge_len_attr in graph.edges[u, v]:
                        L = float(graph.edges[u, v][edge_len_attr])
                    elif graph.has_edge(v, u) and edge_len_attr in graph.edges[v, u]:
                        L = float(graph.edges[v, u][edge_len_attr])
                except Exception:
                    L = None
                if L is None:
                    L = float(edge_length_default)
                H.edges[u, v]["weight"] = 1.0 / max(L, eps)
            n = max(1, n_nodes)
            k = spring_k if spring_k is not None else 1.0 / np.sqrt(n)
            pos = nx.spring_layout(H, seed=seed, k=k, iterations=50, weight="weight")
        elif layout == "planar" and nx.is_planar(G_ud):
            pos = nx.planar_layout(G_ud)
        elif layout == "kamada":
            pos = nx.kamada_kawai_layout(G_ud)
        else:
            # spring layout with configurable spacing
            n = max(1, n_nodes)
            k = spring_k if spring_k is not None else 2.0 / np.sqrt(n)
            pos = nx.spring_layout(G_ud, seed=seed, k=k, iterations=200)

    # Store coordinates in ('lat', 'long') order for downstream utilities and mark originals
    node_attrs = {
        node: {"lat": float(y), "long": float(x), "is_sub": False}
        for node, (x, y) in pos.items()
    }
    nx.set_node_attributes(graph, node_attrs)

    # Edge attributes
    edge_function_feature_name = "edge_flow_functions"
    edge_length_feature_name = "edge_length"
    # Set a uniform base length for all edges prior to any subdivision
    nx.set_edge_attributes(
        graph,
        {
            e: {edge_length_feature_name: float(edge_length_default)}
            for e in graph.edges
        },
    )

    # Optionally add virtual edges from sinks/sources for measurement/visualization BEFORE subdivision
    if add_virtual_edges:
        graph = _add_virtual_edges_for_measurement(
            graph,
            edge_length_attr=edge_length_feature_name,
            extension_frac=virtual_frac,
            match_previous=virtual_match,
            add_before_sources=add_virtual_before,
            before_extension_frac=virtual_before_frac,
            before_match=virtual_before_match,
            before_abs_len=virtual_before_abs,
            before_count=int(virtual_before_count),
        )
    # If requested, enforce a uniform length on all edges after any virtual edges were added
    if force_uniform_edge_length:
        nx.set_edge_attributes(
            graph,
            {
                e: {edge_length_feature_name: float(edge_length_default)}
                for e in graph.edges
            },
        )

    # Optionally split each edge into multiple sub-edges by inserting intermediate nodes
    def subdivide_edges(G: nx.DiGraph, factor: int) -> nx.DiGraph:
        if factor <= 1:
            return G
        H = nx.DiGraph()
        # Copy existing nodes and their attributes
        H.add_nodes_from(G.nodes(data=True))
        next_id = (
            max(G.nodes) + 1
            if len(G) > 0 and isinstance(next(iter(G.nodes)), int)
            else 0
        )

        for u, v, data in G.edges(data=True):
            L = float(data.get(edge_length_feature_name, float(edge_length_default)))
            is_virtual = bool(data.get("is_virtual_edge", False))
            # propagate virtual-before/after tags to inserted nodes along virtual edges
            is_before_chain = (
                bool(
                    G.nodes[u].get("is_virtual_before", False)
                    or G.nodes[v].get("is_virtual_before", False)
                )
                if is_virtual
                else False
            )
            is_after_chain = (
                bool(
                    G.nodes[u].get("is_virtual_after", False)
                    or G.nodes[v].get("is_virtual_after", False)
                )
                if is_virtual
                else False
            )
            # Coordinates
            lat0 = float(G.nodes[u]["lat"]) if "lat" in G.nodes[u] else 0.0
            lon0 = float(G.nodes[u]["long"]) if "long" in G.nodes[u] else 0.0
            lat1 = float(G.nodes[v]["lat"]) if "lat" in G.nodes[v] else 0.0
            lon1 = float(G.nodes[v]["long"]) if "long" in G.nodes[v] else 0.0

            prev = u
            # Create intermediate nodes and edges
            for i in range(1, factor):
                # Final segment ends at v without new node when i == factor
                if i < factor:
                    t = i / factor
                    new_node = next_id
                    next_id += 1
                    # Linear interpolation of coordinates; keep key order ('lat', then 'long')
                    attrs = {
                        "lat": (1 - t) * lat0 + t * lat1,
                        "long": (1 - t) * lon0 + t * lon1,
                        "is_sub": True,
                    }
                    if is_virtual:
                        attrs["is_virtual_node"] = True
                        if is_before_chain:
                            attrs["is_virtual_before"] = True
                        if is_after_chain:
                            attrs["is_virtual_after"] = True
                    H.add_node(new_node, **attrs)
                    # Add segment from prev to new_node
                    H.add_edge(
                        prev,
                        new_node,
                        **{
                            edge_length_feature_name: L / factor,
                            "is_virtual_edge": is_virtual,
                        },
                    )
                    prev = new_node
            # Add final segment to v
            H.add_edge(
                prev,
                v,
                **{edge_length_feature_name: L / factor, "is_virtual_edge": is_virtual},
            )

        return H

    if spatial_res_factor and spatial_res_factor > 1:
        graph = subdivide_edges(graph, spatial_res_factor)

    # Adjacency (modified adjacency for transitions)
    A = nx.adjacency_matrix(graph).toarray().astype(np.float32)
    A_mod = A
    return graph, A_mod, edge_function_feature_name, edge_length_feature_name


def main():
    parser = argparse.ArgumentParser(description="Create a graph simulation animation.")
    parser.add_argument(
        "--num-nodes", "-n", type=int, default=50, help="Number of nodes in the graph"
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--layout",
        choices=["river", "bfs", "spring", "spring_weights", "planar", "kamada"],
        default="river",
        help="Node layout for coordinates. 'spring_weights' uses inverse edge lengths as weights.",
    )
    parser.add_argument(
        "--spring-k",
        type=float,
        default=None,
        help="Spring layout k (larger spreads nodes more). Used when layout=spring",
    )
    parser.add_argument(
        "--spatial-interval-length",
        type=float,
        default=None,
        help="If set, derive spatial_steps from edge length / interval length (assumes divisibility)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second for the saved MP4 and preview interval",
    )
    parser.add_argument(
        "--avoid-crossings",
        action="store_true",
        help="Greedily planarize the graph and use a planar layout to avoid edge intersections",
    )
    parser.add_argument(
        "--spatial-res-factor",
        type=int,
        default=1,
        help="Split each edge into this many sub-edges by inserting intermediate nodes",
    )
    parser.add_argument(
        "--no-virtual-edges",
        action="store_true",
        help="Do not add outgoing virtual edges at sinks for measurement/visualization",
    )
    parser.add_argument(
        "--virtual-frac",
        type=float,
        default=0.3,
        help="Virtual edge length as a fraction of the preceding edge length (in both XY and attribute space)",
    )
    parser.add_argument(
        "--virtual-match",
        action="store_true",
        help="Make each virtual edge the same length as its adjacent incoming edge",
    )
    parser.add_argument(
        "--no-virtual-before",
        action="store_true",
        help="Do not add incoming virtual edges at sources",
    )
    parser.add_argument(
        "--virtual-before-frac",
        type=float,
        default=0.3,
        help="Length fraction for incoming virtual edges at sources",
    )
    parser.add_argument(
        "--virtual-before-match",
        action="store_true",
        help="Make each incoming virtual edge match the adjacent outgoing edge length",
    )
    parser.add_argument(
        "--virtual-before-abs",
        type=float,
        default=None,
        help="Set an absolute length for incoming virtual edges at sources (overrides fraction/match)",
    )
    parser.add_argument(
        "--virtual-before-count",
        type=int,
        default=1,
        help="Number of chained virtual edges before each source (>=1 forms a line)",
    )
    parser.add_argument(
        "--keep-unconnected",
        action="store_true",
        help="Keep isolated (unconnected) nodes in the generated graph",
    )
    parser.add_argument(
        "--graph-type",
        choices=["gnr", "gnp"],
        default="gnr",
        help="Graph generator: 'gnr' (growing with redirection) or 'gnp' (Erdős–Rényi)",
    )
    parser.add_argument(
        "--gnp-p",
        type=float,
        default=0.3,
        help="Edge probability for gnp_random_graph when --graph-type gnp",
    )
    parser.add_argument(
        "--gnr-p",
        type=float,
        default=0.0,
        help="Redirection probability for gnr_graph when --graph-type gnr",
    )
    parser.add_argument(
        "--x-min", type=float, default=None, help="Minimum X limit for the plot"
    )
    parser.add_argument(
        "--x-max", type=float, default=None, help="Maximum X limit for the plot"
    )
    parser.add_argument(
        "--y-min", type=float, default=None, help="Minimum Y limit for the plot"
    )
    parser.add_argument(
        "--y-max", type=float, default=None, help="Maximum Y limit for the plot"
    )
    parser.add_argument(
        "--azim", type=float, default=None, help="Azimuth view angle in degrees"
    )
    parser.add_argument(
        "--elev", type=float, default=None, help="Elevation view angle in degrees"
    )
    parser.add_argument(
        "--virtual-edge-color",
        type=str,
        default="gold",
        help="Color to use for virtual edges in the 3D edge animation.",
    )
    parser.add_argument(
        "--save-sim",
        action="store_true",
        help="Save the generated simulation to a PKL file",
    )
    parser.add_argument(
        "--sim-path",
        type=str,
        default=None,
        help="Path to save or load the simulation PKL",
    )
    parser.add_argument(
        "--load-sim-from-file",
        type=str,
        default=None,
        help="If set to a PKL path, skip simulation and load data_list from this file",
    )
    args = parser.parse_args()
    # Print arguments and start timing
    print("[create_graph_animation] Arguments:\n" + pformat(vars(args)))
    _t0 = time.perf_counter()

    # Build graph
    graph, A_mod, edge_function_feature_name, edge_length_feature_name = build_graph(
        args.num_nodes,
        seed=args.seed,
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
        remove_unconnected=not args.keep_unconnected,
    )

    # Get edge lengths for plotting
    _, edge_lengths = sim.get_edge_features_from_graph(
        graph, edge_function_feature_name, edge_length_feature_name
    )

    # Derive spatial steps from interval length if requested
    spatial_steps_effective = 50
    if getattr(args, "spatial_interval_length", None) is not None:
        interval = float(args.spatial_interval_length)
        if interval <= 0:
            raise ValueError("--spatial-interval-length must be positive")
        if len(edge_lengths) > 0:
            L = float(edge_lengths[0])
            spatial_steps_effective = max(1, int(round(L / interval)))
    # Keep original-edge resolution constant across subdivisions: per-subedge bins = floor(original_bins / spatial_res_factor)
    factor = max(1, int(getattr(args, "spatial_res_factor", 1)))
    spatial_steps_per_subedge = max(1, int(spatial_steps_effective // factor))

    # Either load an existing simulation from file or run a new one
    data_list = None
    if args.load_sim_from_file:
        sim_path = args.load_sim_from_file
        with open(sim_path, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict) and "data_list" in loaded:
            data_list = loaded["data_list"]
        else:
            data_list = loaded
        # Basic sanity check
        if len(data_list[0]) != len(edge_lengths):
            print(
                f"Warning: loaded simulation edge count ({len(data_list[0])}) does not match graph ({len(edge_lengths)})."
            )
    else:
        data_list = sim.run_traffic_advection_simulation_1step_recurrence(
            graph,
            A_mod,
            edge_function_feature_name,
            edge_length_feature_name,
            time_steps=50,
            time_delta=1,
            spatial_steps=spatial_steps_per_subedge,
            velocity_const=1,
            sampling_steps=1000,
            init_mode="smooth_fourier",
            init_kwargs={
                "nonneg": True,
                "scale": 1.0,
                "method_kwargs": {"max_k": 20, "alpha": 5, "a0": 0.2},
            },
            rng=np.random.default_rng(args.seed),
        )

        # Optionally save the simulation to a PKL
        if args.save_sim:
            os.makedirs("outputs", exist_ok=True)
            sim_out = (
                args.sim_path
                if args.sim_path
                else os.path.join("outputs", f"simulation_n{args.num_nodes}.pkl")
            )
            payload = {
                "data_list": data_list,
                "num_nodes": args.num_nodes,
                "edge_count": int(len(edge_lengths)),
                "time_steps": int(len(data_list)),
                "spatial_steps": int(data_list[0].shape[1]),
                "seed": args.seed,
            }
            with open(sim_out, "wb") as f:
                pickle.dump(payload, f)

    # Compute a global z-limit so the axis stays constant across frames
    try:
        z_min = float(np.min([np.min(frame) for frame in data_list]))
        z_max = float(np.max([np.max(frame) for frame in data_list]))
        # Add small headroom
        z_lims = (min(0.0, z_min), z_max * 1.05 if z_max > 0 else 1.0)
    except Exception:
        # Fallback if data inspection fails
        z_lims = (0.0, 12.0)

    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", f"simulation_n{args.num_nodes}_animation.mp4")

    # Create and save animation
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

    viz.create_edge_array_video_animation(
        data_list=data_list,
        graph=graph,
        edge_lengths=edge_lengths,
        storage_path=out_path,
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
        virtual_edge_color=str(getattr(args, "virtual_edge_color", "gold")),
    )
    print(f"[create_graph_animation] Completed in {time.perf_counter() - _t0:.3f}s")


if __name__ == "__main__":
    main()
