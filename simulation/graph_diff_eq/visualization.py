import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import art3d
import networkx as nx

from itertools import repeat

import graph_diff_eq.traffic_advection_simulation
import graph_diff_eq
import graph_diff_eq.interpolation
import graph_diff_eq.graph_utils


def create_video_animation(
    data_list,
    graph,
    storage_path,
    num_frames=None,
    spatial_steps=None,
    edge_function_feature_name="edge_flow_functions",
    edge_length_feature_name="edge_length",
    spatial_plotting_steps=100,
    fps: int = 10,
    interval_ms: int | None = None,
):
    if num_frames is None:
        num_frames = len(data_list)

    if spatial_steps is None:
        spatial_steps = data_list[0].shape[1]

    edge_functions, edge_lengths = (
        graph_diff_eq.traffic_advection_simulation.get_edge_features_from_graph(
            graph, edge_function_feature_name, edge_length_feature_name
        )
    )

    # print("#########")
    # print(edge_functions.shape)
    # calulate coordinates and z values (both have to correspond and therefore steps should be the same):
    coordinates = np.array(
        graph_diff_eq.graph_utils.calculate_line_point_coordinates_of_edges(
            graph=graph, N=spatial_plotting_steps, include_destination_points=True
        )
    ).transpose()

    def update(frame):
        ax.clear()  # Clear the previous frame
        # Restore view and limits after clear
        ax.view_init(azim=-47.0, elev=60.0)
        # if z_lims is not None:
        #    ax.set_zlim(z_lims)
        ax.set_zlim(0, 2)

        for edge in range(len(edge_functions)):
            xs = (
                np.arange(0, 1 + 1 / spatial_plotting_steps, 1 / spatial_plotting_steps)
                * edge_lengths[edge]
                * 1.0
            )
            # get_bins expects (spatial_steps, edge_length)
            bins = graph_diff_eq.interpolation.get_bins(
                spatial_steps, edge_lengths[edge]
            )

            interp_func = graph_diff_eq.interpolation.get_function_from_piecewise_array(
                data_list[frame][edge], bins
            )
            z_values_along_edges = interp_func(xs)
            x, y = coordinates[:, :, edge]
            # ax.set_zlim(-2, 2)
            ax.plot(x, y, z_values_along_edges)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    _fps = int(max(1, fps))
    _interval = (
        int(interval_ms) if interval_ms is not None else int(round(1000.0 / _fps))
    )
    animation = FuncAnimation(fig, update, frames=num_frames, interval=_interval)
    # Use a broadly available codec to avoid OpenH264 issues
    writer = FFMpegWriter(
        fps=_fps,
        codec="mpeg4",
        bitrate=8000,
        extra_args=["-pix_fmt", "yuv420p"],
    )
    animation.save(storage_path, writer=writer, dpi=200)


def draw_graph_to_file(
    graph, filepath, longitude_name="long", latitude_name="lat", positions_bool=False
):
    if positions_bool:
        long = nx.get_node_attributes(G=graph, name=longitude_name)
        lat = nx.get_node_attributes(G=graph, name=latitude_name)
        pos = []
        for node in graph.nodes():
            pos.append([node, (long[node], lat[node])])

        pos = dict(pos)
        nx.draw_networkx(graph, pos=pos, arrows=True)
    else:
        nx.draw_networkx(graph, arrows=True)

    plt.savefig(filepath, format="PNG")


def plot_3d_edge_arrays(
    edge_arrays,
    graph,
    edge_lengths,
    file_path=None,
    create_new_figure_bool=True,
    previous_ax=None,
    z_lims=None,
    draw_arrows=False,
    arrow_scale=None,
    arrow_ms: float = 60.0,
    draw_nodes: bool = False,
    node_size_orig: float = 10.0,
    node_size_sub: float = 6.0,
    node_color_orig: str = "red",
    node_color_sub: str = "black",
    show_stems: bool = False,
    x_lim=None,
    y_lim=None,
    view_azim: float | None = None,
    view_elev: float | None = None,
    equal_xy: bool = True,
    hide_virtual_edges: bool = False,
    hide_virtual_before_nodes: bool = False,
    hide_virtual_after_nodes: bool = False,
    stem_steps: int | None = None,
    virtual_edge_color: str = "gold",
):
    # Use the provided axis if given; only create a new figure/axis when none is provided
    ax = previous_ax

    approx_steps = edge_arrays.shape[1]

    bin_vec = list(
        map(
            graph_diff_eq.interpolation.get_bins,
            repeat(approx_steps),
            edge_lengths,
            repeat(False),
        )
    )

    approx_functions = list(
        map(
            graph_diff_eq.interpolation.get_function_from_piecewise_array,
            edge_arrays.tolist(),
            bin_vec,
        )
    )
    # visualize 3d:
    if ax is None and create_new_figure_bool:
        fig, ax = plt.subplots(subplot_kw=dict(projection="3d"))

    # Determine virtual edges in the same order as edge lengths (used to optionally hide them)
    try:
        edge_order = list(nx.get_edge_attributes(graph, "edge_length").keys())
        virt_map = nx.get_edge_attributes(graph, "is_virtual_edge")
        virt_flags = [bool(virt_map.get(e, False)) for e in edge_order]
    except Exception:
        virt_flags = [False] * len(edge_lengths)

    # Optional stem plot for reference
    if show_stems:
        _stem_steps = int(stem_steps) if stem_steps is not None else 15
        x_values = np.arange(0, 1 + 1 / _stem_steps, 1 / _stem_steps)
        coordinates = np.array(
            graph_diff_eq.graph_utils.calculate_line_point_coordinates_of_edges(
                graph=graph, N=_stem_steps, include_destination_points=True
            )
        ).transpose()
        y_values_along_edges = [
            approx_functions[i](x_values * edge_lengths[i])
            for i in range(len(approx_functions))
        ]
        xs_all = []
        ys_all = []
        for edge in range(len(edge_lengths)):
            if hide_virtual_edges and virt_flags[edge]:
                continue
            x, y = coordinates[:, :, edge]
            xs_all.append(x.flatten())
            ys_all.append(y.flatten())
            ax.stem(
                x.flatten(),
                y.flatten(),
                y_values_along_edges[edge].flatten(),
                markerfmt="None",
            )
        if xs_all and ys_all:
            ax.set_xlim(
                float(np.min([np.min(a) for a in xs_all])),
                float(np.max([np.max(a) for a in xs_all])),
            )
            ax.set_ylim(
                float(np.min([np.min(a) for a in ys_all])),
                float(np.max([np.max(a) for a in ys_all])),
            )

    # continuous line plot
    line_plot_steps = 100
    x_values = np.arange(0, 1 + 1 / line_plot_steps, 1 / line_plot_steps)
    # calulate coordinates and z values (both have to correspond and therefore steps should be the same)
    coordinates = np.array(
        graph_diff_eq.graph_utils.calculate_line_point_coordinates_of_edges(
            graph=graph, N=line_plot_steps, include_destination_points=True
        )
    ).transpose()
    y_values_along_edges = [
        approx_functions[i](x_values * edge_lengths[i])
        for i in range(len(approx_functions))
    ]  # eval_parallel(approx_functions, x = np.arange(0,1+1/approx_steps,1/approx_steps), edge_lengths_for_scaling = edge_lengths)

    # Set view once per frame
    try:
        az = view_azim if view_azim is not None else -47.0
        el = view_elev if view_elev is not None else 60.0
        ax.view_init(azim=az, elev=el)
    except Exception:
        pass

    ## plot edge wise:
    for edge in range(len(edge_lengths)):
        if hide_virtual_edges and virt_flags[edge]:
            continue
        x, y = coordinates[:, :, edge]
        if z_lims is not None:
            ax.set_zlim(z_lims)
        color = virtual_edge_color if virt_flags[edge] else "royalblue"
        ax.plot(
            x.flatten(), y.flatten(), y_values_along_edges[edge].flatten(), color=color
        )

    # Apply axis limits and aspect
    try:
        # Apply explicit limits if provided
        if x_lim is not None and len(x_lim) == 2:
            ax.set_xlim(float(x_lim[0]), float(x_lim[1]))
        if y_lim is not None and len(y_lim) == 2:
            ax.set_ylim(float(y_lim[0]), float(y_lim[1]))

        # Enforce equal scaling when user hasn't specified both limits
        if (x_lim is None or y_lim is None) and equal_xy:
            # Auto-center using only visible (drawn) edges when virtuals are hidden
            visible_idx = [
                i
                for i in range(len(edge_lengths))
                if not (hide_virtual_edges and virt_flags[i])
            ]
            if visible_idx:
                xs = np.concatenate(
                    [coordinates[0, :, i].flatten() for i in visible_idx]
                )
                ys = np.concatenate(
                    [coordinates[1, :, i].flatten() for i in visible_idx]
                )
            else:
                xs = coordinates[0, :, :].flatten()
                ys = coordinates[1, :, :].flatten()
            x_min, x_max = float(np.min(xs)), float(np.max(xs))
            y_min, y_max = float(np.min(ys)), float(np.max(ys))
            # Small margin
            dx = max(1e-9, 0.05 * (x_max - x_min))
            dy = max(1e-9, 0.05 * (y_max - y_min))
            x_min, x_max = x_min - dx, x_max + dx
            y_min, y_max = y_min - dy, y_max + dy
            if x_lim is not None:
                x_min, x_max = x_lim
            if y_lim is not None:
                y_min, y_max = y_lim
            x_c = 0.5 * (x_min + x_max)
            y_c = 0.5 * (y_min + y_max)
            span = max(x_max - x_min, y_max - y_min)
            span = max(span, 1e-9)
            ax.set_xlim(x_c - span / 2.0, x_c + span / 2.0)
            ax.set_ylim(y_c - span / 2.0, y_c + span / 2.0)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
    except Exception:
        pass

    # Draw direction arrows at edge midpoints on XY plane
    if draw_arrows:
        try:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            base_len = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
            arrow_len = float(0.12 * base_len if arrow_scale is None else arrow_scale)
            for edge in range(len(edge_lengths)):
                if hide_virtual_edges and virt_flags[edge]:
                    continue
                x_arr, y_arr = coordinates[:, :, edge]
                x0 = float(x_arr.flatten()[0])
                y0 = float(y_arr.flatten()[0])
                x1 = float(x_arr.flatten()[-1])
                y1 = float(y_arr.flatten()[-1])
                dx = x1 - x0
                dy = y1 - y0
                norm = np.hypot(dx, dy)
                if norm <= 1e-12:
                    continue
                ux, uy = dx / norm, dy / norm
                mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                x_start = mx - 0.5 * ux * arrow_len
                y_start = my - 0.5 * uy * arrow_len
                x_end = mx + 0.5 * ux * arrow_len
                y_end = my + 0.5 * uy * arrow_len
                patch = FancyArrowPatch(
                    (x_start, y_start),
                    (x_end, y_end),
                    arrowstyle="-|>",
                    mutation_scale=float(arrow_ms),
                    color="darkred",
                    linewidth=3.0,
                    shrinkA=0,
                    shrinkB=0,
                )
                ax.add_artist(patch)
                art3d.pathpatch_2d_to_3d(patch, z=0.0, zdir="z")
        except Exception:
            pass

    # Draw node markers at z=0
    if draw_nodes:
        try:
            xs_o, ys_o, zs_o = [], [], []
            xs_s, ys_s, zs_s = [], [], []
            for nid, data in graph.nodes(data=True):
                if "long" in data and "lat" in data:
                    is_sub = bool(data.get("is_sub", False))
                    is_before = bool(data.get("is_virtual_before", False)) or (
                        bool(data.get("is_virtual_node", False))
                        and any(
                            graph.nodes.get(nbr, {}).get("is_virtual_before", False)
                            for nbr in graph.successors(nid)
                        )
                    )
                    is_after = bool(data.get("is_virtual_after", False)) or (
                        bool(data.get("is_virtual_node", False))
                        and any(
                            graph.nodes.get(nbr, {}).get("is_virtual_after", False)
                            for nbr in graph.predecessors(nid)
                        )
                    )
                    if hide_virtual_before_nodes and is_before:
                        continue
                    if hide_virtual_after_nodes and is_after:
                        continue
                    if is_sub:
                        xs_s.append(float(data["long"]))
                        ys_s.append(float(data["lat"]))
                        zs_s.append(0.0)
                    else:
                        xs_o.append(float(data["long"]))
                        ys_o.append(float(data["lat"]))
                        zs_o.append(0.0)
            if xs_o:
                ax.scatter(
                    xs_o,
                    ys_o,
                    zs_o,
                    s=node_size_orig,
                    c=node_color_orig,
                    depthshade=False,
                )
            if xs_s:
                ax.scatter(
                    xs_s,
                    ys_s,
                    zs_s,
                    s=node_size_sub,
                    c=node_color_sub,
                    depthshade=False,
                )
        except Exception:
            pass

    if file_path is not None:
        plt.savefig(file_path, format="PNG")


def create_edge_array_video_animation(
    data_list,
    graph,
    edge_lengths,
    storage_path,
    num_frames=None,
    z_lims=None,
    draw_arrows=True,
    draw_nodes=True,
    arrow_scale=None,
    arrow_ms: float = 60.0,
    show_stems: bool = True,
    x_lim=None,
    y_lim=None,
    view_azim: float | None = None,
    view_elev: float | None = None,
    equal_xy: bool = True,
    fps: int = 10,
    interval_ms: int | None = None,
    hide_virtual_edges: bool = False,
    hide_virtual_before_nodes: bool = False,
    hide_virtual_after_nodes: bool = False,
    stem_steps: int | None = None,
    virtual_edge_color: str = "gold",
):
    if num_frames is None:
        num_frames = len(data_list)

    def update(frame):
        ax.clear()  # Clear the previous frame

        plot_3d_edge_arrays(
            data_list[frame],
            graph,
            edge_lengths,
            file_path=None,
            previous_ax=ax,
            z_lims=z_lims,
            draw_arrows=draw_arrows,
            arrow_scale=arrow_scale,
            arrow_ms=arrow_ms,
            draw_nodes=draw_nodes,
            show_stems=show_stems,
            x_lim=x_lim,
            y_lim=y_lim,
            view_azim=view_azim,
            view_elev=view_elev,
            equal_xy=equal_xy,
            hide_virtual_edges=hide_virtual_edges,
            hide_virtual_before_nodes=hide_virtual_before_nodes,
            hide_virtual_after_nodes=hide_virtual_after_nodes,
            stem_steps=stem_steps,
            virtual_edge_color=virtual_edge_color,
        )

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_zlim(0, 12)
    _fps = int(max(1, fps))
    _interval = (
        int(interval_ms) if interval_ms is not None else int(round(1000.0 / _fps))
    )
    animation = FuncAnimation(fig, update, frames=num_frames, interval=_interval)
    # Use a broadly available codec to avoid OpenH264 issues
    writer = FFMpegWriter(
        fps=_fps,
        codec="mpeg4",
        bitrate=8000,
        extra_args=["-pix_fmt", "yuv420p"],
    )
    animation.save(storage_path, writer=writer, dpi=200)


def create_node_ts_animation(
    data_nodes: np.ndarray,
    graph: nx.DiGraph,
    storage_path: str,
    node_ids: np.ndarray | None = None,
    num_frames: int | None = None,
    z_lims: tuple[float, float] | None = None,
    bar_dx: float = 0.04,
    bar_dy: float = 0.04,
    edge_color: str = "lightgray",
    bar_color: str = "darkgreen",
    view_azim: float | None = None,
    view_elev: float | None = None,
    orthographic: bool = True,
    fps: int = 10,
    interval_ms: int | None = None,
):
    """Create an animation of node time series using vertical bars at node positions.

    - data_nodes: array shape (T, N) where columns correspond to node_ids order
    - node_ids: optional array of node ids corresponding to columns in data_nodes;
      if None, assumes sorted order of all graph nodes and data_nodes must match.
    """
    if num_frames is None:
        num_frames = data_nodes.shape[0]
    if node_ids is None:
        node_ids = np.array(sorted(graph.nodes()))

    # Coordinates for nodes in specified order
    xs = np.array([float(graph.nodes[n]["long"]) for n in node_ids])
    ys = np.array([float(graph.nodes[n]["lat"]) for n in node_ids])

    # Precompute edge XY for drawing flat connections on z=0
    edge_xy = []
    for u, v in graph.edges():
        try:
            x0 = float(graph.nodes[u]["long"])
            y0 = float(graph.nodes[u]["lat"])
            x1 = float(graph.nodes[v]["long"])
            y1 = float(graph.nodes[v]["lat"])
            edge_xy.append(((x0, x1), (y0, y1)))
        except Exception:
            pass

    # Determine Z limits if not given
    if z_lims is None:
        z0 = 0.0
        z1 = float(np.max(data_nodes)) * 1.05 if np.max(data_nodes) > 0 else 1.0
        z_lims = (z0, z1)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    try:
        if orthographic:
            ax.set_proj_type("ortho")
    except Exception:
        pass

    # Ensure equal XY scaling
    try:
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        x_c = 0.5 * (x_min + x_max)
        y_c = 0.5 * (y_min + y_max)
        span = max(x_max - x_min, y_max - y_min)
        span = max(span, 1e-9)
        ax.set_xlim(x_c - span / 2.0, x_c + span / 2.0)
        ax.set_ylim(y_c - span / 2.0, y_c + span / 2.0)
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass

    def update(frame: int):
        ax.clear()
        # View and z limits
        try:
            az = view_azim if view_azim is not None else -47.0
            el = view_elev if view_elev is not None else 60.0
            ax.view_init(azim=az, elev=el)
        except Exception:
            pass
        ax.set_zlim(z_lims)

        # Draw edges on the XY plane
        for x_pair, y_pair in edge_xy:
            ax.plot(x_pair, y_pair, (0.0, 0.0), color=edge_color, linewidth=1.0)

        # Draw bars at node positions
        heights = data_nodes[frame]
        ax.bar3d(
            xs,
            ys,
            np.zeros_like(xs),
            bar_dx,
            bar_dy,
            heights,
            color=bar_color,
            shade=True,
        )

        # Re-apply equal XY limits every frame (axes reset on clear)
        try:
            x_min, x_max = float(xs.min()), float(xs.max())
            y_min, y_max = float(ys.min()), float(ys.max())
            x_c = 0.5 * (x_min + x_max)
            y_c = 0.5 * (y_min + y_max)
            span = max(x_max - x_min, y_max - y_min)
            span = max(span, 1e-9)
            ax.set_xlim(x_c - span / 2.0, x_c + span / 2.0)
            ax.set_ylim(y_c - span / 2.0, y_c + span / 2.0)
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

    _fps = int(max(1, fps))
    _interval = (
        int(interval_ms) if interval_ms is not None else int(round(1000.0 / _fps))
    )
    animation = FuncAnimation(fig, update, frames=num_frames, interval=_interval)
    writer = FFMpegWriter(
        fps=_fps,
        codec="mpeg4",
        bitrate=8000,
        extra_args=["-pix_fmt", "yuv420p"],
    )
    animation.save(storage_path, writer=writer, dpi=200)
