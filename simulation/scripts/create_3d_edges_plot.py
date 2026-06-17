from scripts.create_toy_graph_4_nodes import *

# get random poisson edge data
import graph_diff_eq.traffic_advection_simulation
import graph_diff_eq.visualization

spatial_steps = 100
np.random.seed(1337)

_, edge_lengths = (
    graph_diff_eq.traffic_advection_simulation.get_edge_features_from_graph(
        graph, edge_function_feature_name, edge_length_feature_name
    )
)
# get random poisson edge data
edge_arrays = np.random.poisson(lam=5, size=[edge_lengths.shape[0], spatial_steps])

random_edge_data = graph_diff_eq.traffic_advection_simulation.run_traffic_advection_simulation_1step_recurrence_only_arrays(
    graph,
    A_mod,
    edge_arrays,
    edge_function_feature_name,
    edge_length_feature_name,
    time_steps=24 + 12 - 1,
    time_delta=5,
    spatial_steps=100,
    velocity_const=1,
    sampling_steps=1000,
)

file_path = "./outputs/3d_edge_array_plot.png"

graph_diff_eq.visualization.plot_3d_edge_arrays(
    edge_arrays, graph, edge_lengths, file_path
)
