# from graph_diff_eq.graph_utils import BetterGraph
from itertools import repeat
import functools

import networkx as nx
import numpy as np

import graph_diff_eq.functionals as functionals
import graph_diff_eq.graph_advection as graph_advection
import graph_diff_eq.interpolation as interpolation
import graph_diff_eq.initialization as initialization

# import graph_diff_eq.graph_operators
import graph_diff_eq.graph_operators as graph_operators  # import only_keep_positive_entries


def calculate_transition_matrix_from_adjacency(A_mod):
    """
    Input is a modified adjacency matrix which incorporates the transition percentages at nodes.
    """
    # Convert Adjacency to Incidence matrix I
    I = nx.incidence_matrix(
        nx.from_numpy_matrix(A_mod, create_using=nx.DiGraph),
        oriented=True,
        weight="weight",
    ).toarray()

    # Calculate edge transition matrix T
    # T = (graph_operators.only_keep_positive_entries(I.transpose()) @ graph_operators.only_keep_negative_entries(I)).transpose()
    T = (
        graph_operators.only_keep_positive_entries(
            (graph_operators.make_incidence_matrix_conservative(I)).transpose()
        )
        @ graph_operators.only_keep_negative_entries((I))
    ).transpose()
    return T


def calculate_transition_matrix_from_adjacency_short(A_mod):
    """
    Input is a modified adjacency matrix which incorporates the transition percentages at nodes.
    """
    # Convert Adjacency to Incidence matrix I
    I = nx.incidence_matrix(
        nx.from_numpy_matrix(A_mod, create_using=nx.DiGraph),
        oriented=True,
        weight="weight",
    ).toarray()

    # Calculate edge transition matrix T
    # T = (graph_operators.only_keep_positive_entries(I.transpose()) @ graph_operators.only_keep_negative_entries(I)).transpose()
    # T = (graph_operators.only_keep_positive_entries((graph_operators.make_incidence_matrix_conservative(I)).transpose()) @ graph_operators.only_keep_negative_entries((I))).transpose()
    T = graph_operators.only_keep_negative_entries(
        I
    ).transpose() @ graph_operators.only_keep_positive_entries(
        graph_operators.make_incidence_matrix_conservative(I)
    )
    return T


def get_edge_features_from_graph(
    graph, edge_function_feature_name, edge_length_feature_name
):
    # get edge functions and edge lengths on edge at t0
    edge_functions = np.array(
        list(nx.get_edge_attributes(G=graph, name=edge_function_feature_name).values())
    )
    edge_lengths = np.array(
        list(nx.get_edge_attributes(G=graph, name=edge_length_feature_name).values())
    )

    return edge_functions, edge_lengths


class graph_adv_sim:
    """Refactored simulation driver that preserves prior behavior.

    Usage:
      sim = graph_adv_sim(graph, A_mod, edge_fn_name, edge_len_name,
                          time_steps, time_delta, spatial_steps,
                          velocity_const=1, sampling_steps=100)
      sim.initialize_edge_functions(init_mode="predefined", init_kwargs={...}, rng=rng)
      data_list = sim.run()
    """

    def __init__(
        self,
        graph,
        A_mod,
        edge_function_feature_name,
        edge_length_feature_name,
        time_steps=5,
        time_delta=20,
        spatial_steps=20,
        velocity_const=1,
        sampling_steps=100,
    ):
        self.graph = graph
        self.A_mod = A_mod
        self.edge_function_feature_name = edge_function_feature_name
        self.edge_length_feature_name = edge_length_feature_name
        self.time_steps = int(time_steps)
        self.time_delta = float(time_delta)
        self.spatial_steps = int(spatial_steps)
        self.velocity_const = float(velocity_const)
        self.sampling_steps = int(sampling_steps)

        # Features and transition matrix
        self.edge_functions, self.edge_lengths = get_edge_features_from_graph(
            graph, edge_function_feature_name, edge_length_feature_name
        )
        self.T = calculate_transition_matrix_from_adjacency(A_mod)

        # Initialization state
        self.initial_edge_functions = None  # vector of callable edge functions
        self._start_arrays = None  # piecewise arrays to record at t=0
        self._init_mode = None

    def initialize_edge_functions(
        self, init_mode="predefined", init_kwargs=None, rng=None
    ):
        if init_kwargs is None:
            init_kwargs = {}
        self._init_mode = init_mode

        if init_mode == "predefined":
            # Use edge functions already on the graph; compute initial arrays during run()
            self.initial_edge_functions = self.edge_functions
            self._start_arrays = None
            return

        if init_mode == "arrays":
            """Initialize using precomputed per-edge arrays.

            Expects `init_kwargs` to contain:
              - `arrays`: np.ndarray of shape (n_edges, spatial_steps)

            The arrays are recorded as the t=0 frame and are converted to
            piecewise-constant functions for the advection step.
            """
            if "arrays" not in init_kwargs:
                raise ValueError("init_mode='arrays' requires init_kwargs['arrays']")
            arrays = np.asarray(init_kwargs["arrays"], dtype=float)

            n_edges = len(self.edge_lengths)
            if arrays.shape != (n_edges, self.spatial_steps):
                raise ValueError(
                    f"arrays shape {arrays.shape} does not match (n_edges={n_edges}, spatial_steps={self.spatial_steps})"
                )

            # Store arrays for the first frame
            self._start_arrays = arrays

            # Convert arrays to functions for advection
            bins_array = np.array(
                [
                    interpolation.get_bins(self.spatial_steps, edge_length)
                    for edge_length in self.edge_lengths
                ]
            )
            self.initial_edge_functions = np.array(
                [
                    interpolation.get_function_from_piecewise_array(e_i, b_i)
                    for (e_i, b_i) in zip(arrays, bins_array)
                ]
            )
            return

        # Create smooth/random arrays as initial condition, then convert to functions
        n_edges = len(self.edge_lengths)
        if rng is None:
            rng = np.random.default_rng()

        if init_mode.startswith("smooth_"):
            method = init_mode.split("smooth_", 1)[1]
            approx_edge_arrays = initialization.smooth_random_init(
                n_edges,
                self.spatial_steps,
                self.edge_lengths,
                method=method,
                rng=rng,
                nonneg=bool(init_kwargs.get("nonneg", True)),
                scale=float(init_kwargs.get("scale", 1.0)),
                endpoint_values=init_kwargs.get("endpoint_values"),
                method_kwargs=init_kwargs.get("method_kwargs", {}),
            )
        elif init_mode == "random_pulse":
            n_edges_w_pulse = int(init_kwargs.get("n_edges_w_pulse", n_edges))
            max_n_pulses_per_edge = int(init_kwargs.get("max_n_pulses_per_edge", 5))
            noise_type = init_kwargs.get("noise_type", "discrete")
            max_flow = init_kwargs.get("max_flow", 10)
            approx_edge_arrays = initialization.random_pulse_init_spec(
                n_edges,
                self.spatial_steps,
                n_edges_w_pulse,
                max_n_pulses_per_edge,
                noise_type,
                max_flow=max_flow,
                rng=rng,
            )
        else:
            raise ValueError(
                f"Unknown init_mode '{init_mode}'. Use 'predefined', 'smooth_<method>', or 'random_pulse'."
            )

        # Store initial arrays for recording at t=0
        self._start_arrays = approx_edge_arrays
        # Convert arrays to functions for advection
        bins_array = np.array(
            [
                interpolation.get_bins(self.spatial_steps, edge_length)
                for edge_length in self.edge_lengths
            ]
        )
        self.initial_edge_functions = np.array(
            [
                interpolation.get_function_from_piecewise_array(e_i, b_i)
                for (e_i, b_i) in zip(approx_edge_arrays, bins_array)
            ]
        )

    def run(self):
        data_list = []
        new_edge_functions = None
        for i in range(self.time_steps):
            if i % 10 == 0:
                print(f"step {i} \n")
            if i == 0:
                if self._init_mode is None:
                    # Default to predefined if user didn't initialize explicitly
                    self.initialize_edge_functions("predefined")
                if self._init_mode == "predefined":
                    # Use edge functions already attached to the graph; also record initial arrays
                    new_edge_functions = self.initial_edge_functions
                    data_array, _ = np.hsplit(
                        np.array(
                            list(
                                map(
                                    interpolation.get_array_piecewise,
                                    self.edge_functions,
                                    repeat(self.spatial_steps),
                                    self.edge_lengths,
                                    repeat(self.sampling_steps),
                                )
                            )
                        ).reshape(len(self.edge_lengths), -1),
                        2,
                    )
                    data_list.append(data_array)
                else:
                    # Non-predefined: start from prepared arrays/functions
                    data_list.append(self._start_arrays)
                    new_edge_functions = self.initial_edge_functions

            # shift iterations
            edge_functions_after_shift, carryover_functions = np.hsplit(
                np.array(
                    list(
                        map(
                            graph_advection.shifted_function,
                            new_edge_functions,
                            repeat(self.velocity_const),
                            self.edge_lengths,
                        )
                    )
                )
                .transpose()
                .flatten(),
                2,
            )
            transitioned_carryover = (
                functionals.scalar_valued_matrix_times_function_product(
                    self.T, carryover_functions
                )
            )
            new_edge_functions = functionals.add_functions_vectors(
                edge_functions_after_shift, transitioned_carryover
            )

            # get array of segment heights as interpolation of edge_functions for this step
            new_edge_functions = np.array(
                [
                    functools.partial(edge, time_elapsed=self.time_delta)
                    for edge in new_edge_functions
                ]
            )
            approx_edge_arrays, edge_bin_arrays = np.hsplit(
                np.array(
                    list(
                        map(
                            interpolation.get_array_piecewise,
                            new_edge_functions,
                            repeat(self.spatial_steps),
                            self.edge_lengths,
                            repeat(self.sampling_steps),
                        )
                    )
                ).reshape(len(self.edge_lengths), -1),
                2,
            )
            data_list.append(approx_edge_arrays)
            # Convert arrays back to functions for next iteration
            new_edge_functions = np.array(
                list(
                    map(
                        interpolation.get_function_from_piecewise_array,
                        approx_edge_arrays,
                        edge_bin_arrays,
                    )
                )
            )

        print(
            "################# run completed with time_delta = {} and steps = {} ################".format(
                self.time_delta, self.time_steps
            )
        )
        return data_list
