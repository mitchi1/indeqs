import numpy as np
from scipy.interpolate import interp1d


def get_array_piecewise(function, spatial_steps, edge_length, sampling_steps):
    """Get piecewise array with corresponding bins from function. This interpolation is done binwise constant and is preserving the integral within bins"""

    # sample from function
    sampling_xs = np.linspace(0, 1, sampling_steps) * edge_length
    function_value_at_xs = function(sampling_xs)

    # bin borders
    bin_borders = get_bins(spatial_steps, edge_length, include_last=True)

    # calculate bin heights
    bin_heights = np.array(
        [
            np.mean(
                function_value_at_xs[
                    (sampling_xs >= bin_borders[i]) & (sampling_xs < bin_borders[i + 1])
                ]
            )
            for i in range(len(bin_borders) - 1)
        ]
    )

    # last entry of bin_borders (the edge_lenght) is not returned to have same shape for bin_heights
    # and bin_borders
    return bin_heights, bin_borders[:-1]


def get_function_from_piecewise_array(array, bins):
    """Get interpolation function from array representation on edge and bins"""
    interp_func = interp1d(bins, array, kind="zero", fill_value="extrapolate")
    return interp_func


def approximate_function(function, spatial_steps, edge_length, sampling_steps):
    return get_function_from_piecewise_array(
        *get_array_piecewise(function, spatial_steps, edge_length, sampling_steps)
    )


def approximate_edge_array_as_function(edge_array, spatial_steps, edge_length):
    bins = get_bins(spatial_steps, edge_length)
    return get_function_from_piecewise_array(edge_array, bins)


def get_bins(spatial_steps, edge_length, include_last=False):
    bin_borders = np.linspace(0, 1, spatial_steps + 1) * edge_length
    if include_last:
        return bin_borders
    else:
        return bin_borders[:-1]


def measure_traffic_flow_function(
    edge_function, time_delta, velocity_const, sampling_steps
):
    distance_travelled = time_delta * velocity_const

    # sample from function
    sampling_xs = np.linspace(0, distance_travelled, sampling_steps)
    function_value_at_xs = edge_function(sampling_xs)

    return np.mean(function_value_at_xs) * distance_travelled


def measure_traffic_flow_array(array, bins, time_delta, velocity_const, sampling_steps):
    function = get_function_from_piecewise_array(array, bins)

    distance_travelled = time_delta * velocity_const

    # sample from function
    sampling_xs = np.linspace(0, distance_travelled, sampling_steps)
    function_value_at_xs = function(sampling_xs)

    return np.mean(function_value_at_xs) * distance_travelled


def adjust_array_to_edge_length(carryover_values, edge_length, spatial_steps):
    """adjusts the given values from the carryover to  the full edge_length, i.e. zero
    values are added on the right to create an array with shape (1,spatial_step)"""
    n_zeros = spatial_steps - carryover_values.shape[0]
    return np.concatenate([carryover_values, np.zeros(n_zeros)], axis=0)
