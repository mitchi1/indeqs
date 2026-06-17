import numpy as np
from typing import Callable
import numpy.typing as npt
import graph_diff_eq.functionals as functionals
import advection_1d.advection as advection

# be careful:
# if functions get called with integer arrays, they return zero vectors
# this must be caught in the future with type hinting!
# maybe parallelize shifted_function_vectorized as shifted function and carryover downstream are computed after each other and could be done independently


def constrain_values(x, x_from, x_to, func):
    func = np.piecewise(
        x,
        condlist=[np.logical_and(x_from <= x, x < x_to)],
        funclist=[
            lambda x: func(x),
            0,  # else
        ],
    )
    return func


def constrain_function(x_from, x_to, func):
    function_constrained = lambda x: func(x) if (x_from <= x) and (x < x_to) else 0
    return np.vectorize(function_constrained, excluded={"x_from", "x_to"})


def constrain_function_vectorized(x_from, x_to, func):
    return lambda y: np.apply_along_axis(
        func1d=lambda x: func(x) if (x_from <= x) and (x < x_to) else 0, axis=0, arr=y
    )


def shifted_function_values(
    x, function, velocity, time_elapsed, edge_length, carryover_upstream=None
):
    if carryover_upstream is None:
        carryover_upstream = 0

    # constrain function on edge length:
    function_constrained_edge = constrain_function(0, edge_length, function)
    # function behaviour on edge:
    shifted_function_constrained = np.piecewise(
        x,
        condlist=[np.logical_and(velocity * time_elapsed <= x, x < edge_length)],
        funclist=[
            lambda x: function_constrained_edge(x - velocity * time_elapsed),
            0,
        ],  # else: this function_value
    )

    # function behaviour behind edge (carryover):
    carryover_downstream_function = np.piecewise(
        x,
        condlist=[
            np.logical_and(
                max(edge_length - edge_length, time_elapsed * velocity - edge_length)
                <= x,
                x < 2 * edge_length - edge_length,
            )
        ],
        funclist=[
            lambda x: function_constrained_edge(
                x - velocity * time_elapsed + edge_length
            ),
            0,
        ],  # else: this function_value
    )
    return (
        shifted_function_constrained + carryover_upstream,
        carryover_downstream_function,
    )


def shifted_function(
    function, velocity, edge_length, carryover_upstream=None
) -> Callable[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if carryover_upstream is None:
        carryover_upstream = lambda x, time_elapsed: 0

    # constrain function on edge length:
    function_constrained_edge = constrain_function(0, edge_length, function)

    # function behaviour on edge:
    shifted_function_constrained = lambda x, time_elapsed: np.piecewise(
        x,
        condlist=[np.logical_and(velocity * time_elapsed <= x, x < edge_length)],
        funclist=[
            lambda x: function_constrained_edge(x - velocity * time_elapsed),
            0,
        ],  # else: this function_value
    )

    # function behaviour behind edge (carryover):
    carryover_downstream_function = lambda x, time_elapsed: np.piecewise(
        x,
        condlist=[
            np.logical_and(
                max(edge_length - edge_length, time_elapsed * velocity - edge_length)
                <= x,
                x < 2 * edge_length - edge_length,
            )
        ],
        funclist=[
            lambda x: function_constrained_edge(
                x - velocity * time_elapsed + edge_length
            ),
            0,
        ],  # else: this function_value
    )

    return functionals.add_functions(
        shifted_function_constrained, carryover_upstream
    ), carryover_downstream_function


def shifted_function_vectorized(
    x_array, t_array, velocity, edge_length, carryover_upstream=None
):
    shifted_function_constrained_plus_carryover = np.apply_along_axis(
        func1d=lambda t: partial(
            shifted_function(
                function=f_1,
                velocity=velocity,
                edge_length=edge_length,
                carryover_upstream=carryover_upstream,
            )[0],
            x=x_array,
        )(time_elapsed=t),
        arr=t_array[:, np.newaxis],
        axis=1,
    )
    carryover_downstream_function = np.apply_along_axis(
        func1d=lambda t: partial(
            shifted_function(
                function=f_1,
                velocity=velocity,
                edge_length=edge_length,
                carryover_upstream=carryover_upstream,
            )[1],
            x=x_array,
        )(time_elapsed=t),
        arr=t_array[:, np.newaxis],
        axis=1,
    )

    return shifted_function_constrained_plus_carryover, carryover_downstream_function


# time_delta = 0.5
# hifted_function_vectorized = np.vectorize(
#    lambda x,func,edge_lengths: shifted_function(func, velocity=1,
#                               edge_length= edge_lengths,
#                               carryover_upstream= None)[0]( x = x, time_elapsed=time_delta))

# carryover_function_vectorized = np.vectorize(
#    lambda x,func,edge_lengths: shifted_function(func, velocity=1,
#                               edge_length= edge_lengths,
#                               carryover_upstream= None)[1]( x = x, time_elapsed=time_delta))


def shift_function_values_lax_wendroff(
    function_values,
    velocity,
    time_elapsed,
    edge_length,
    carryover_upstream,
    N_x_segments,
):

    if carryover_upstream is None:
        carryover_upstream = 0

    segment_length = edge_length / N_x_segments
    distance_travelled = segment_length * time_elapsed
    n_segments_moved = int(distance_travelled // segment_length)

    # shift edge values:
    LA1D = advection.LinearAdvection1D(
        c=velocity, x0=0, xN=edge_length, N=N_x_segments, deltaT=time_elapsed, T=None
    )
    shifted_function_values = LA1D.shift_step(function_values)

    # import pdb; pdb.set_trace()
    # function behaviour behind edge (carryover):
    carryover_downstream_values = shifted_function_values[0:n_segments_moved]

    # erase carryover on original edge
    shifted_function_values[0:n_segments_moved] = 0

    return shifted_function_values + carryover_upstream, carryover_downstream_values
